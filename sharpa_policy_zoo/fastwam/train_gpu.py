# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Explicit real GPU training entry; the offline CLI remains execution-free."""

import argparse
import fcntl
import hashlib
import json
import os
import time
from pathlib import Path

from omegaconf import OmegaConf

from .runtime_io import mmap_checkpoints, release_cpu_temporaries
from .training_runtime import (
    eager_vae_encoder,
    fused_adam_from_fresh_optimizer,
    loader_runtime_options,
    runtime_contract,
    runtime_settings,
)


class StopAfterCheckpoint(Exception):
    pass


def training_contract(config):
    """Fields that must not silently change when restoring optimizer/scheduler state."""
    keys = (
        "track",
        "model",
        "data",
        "learning_rate",
        "weight_decay",
        "seed",
        "max_steps",
        "num_epochs",
        "batch_size",
        "gradient_accumulation_steps",
        "mixed_precision",
        "lr_scheduler_type",
        "max_grad_norm",
    )
    contract = {
        key: OmegaConf.to_container(config[key], resolve=True) if OmegaConf.is_config(config[key]) else config[key]
        for key in keys
    }
    contract["runtime"] = runtime_contract(config)
    return contract


def publish_config(config, output, resume):
    """Validate resume provenance before publishing a run configuration."""
    previous = output / "config.yaml"
    if resume and not previous.exists():
        raise FileNotFoundError("Full-state resume requires the original run/output directory and saved config")
    if resume and previous.exists():
        if training_contract(OmegaConf.load(previous)) != training_contract(config):
            raise ValueError("Resume changed training/model/data/scheduler settings; use the original recipe")
    if not resume and any((output / "checkpoints/weights").glob("*.pt")):
        raise FileExistsError("Existing checkpoints require explicit --resume or a new output directory")
    OmegaConf.save(config, output / "config.yaml")


def validate_real_batch(sample, dim, cached):
    import torch

    visual_key = "input_latents" if cached else "video"
    visual_shape = (1, 48, 3, 24, 20) if cached else (1, 3, 9, 384, 320)
    if sample["action"].shape != (1, 32, dim) or tuple(sample[visual_key].shape) != visual_shape:
        raise ValueError("Real data batch has the wrong contract")
    for key in (visual_key, "action", "proprio", "context"):
        if not torch.isfinite(sample[key]).all():
            raise ValueError(f"Nonfinite real batch: {key}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--stop-after-step", type=int)
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args(argv)
    import torch

    from fastwam.trainer import Wan22Trainer
    from fastwam.utils.logging_config import setup_logging
    from fastwam.utils.pytorch_utils import set_global_seed
    from hydra.utils import instantiate

    config = OmegaConf.load(args.config)
    OmegaConf.resolve(config)
    options = runtime_settings(config)
    if (
        options["expected_world_size"] is not None
        and int(os.environ.get("WORLD_SIZE", "1")) != options["expected_world_size"]
    ):
        raise ValueError("Launcher world size does not match approved configuration")
    if (
        config.model.mot_checkpoint_mixed_attn
        or config.model.video_dit_config.use_gradient_checkpointing
        or config.model.action_dit_config.use_gradient_checkpointing
    ):
        raise ValueError("Pinned transformer does not support gradient checkpointing")
    if args.resume:
        config.resume = str(args.resume)
    if any(str(x).startswith("/REQUIRED/") for x in config.paths.values()):
        raise ValueError("Resolve all real run paths before GPU training")
    output = Path(config.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    torch.set_num_threads(2)
    set_global_seed(config.seed)
    setup_logging(is_main_process=rank == 0)
    if rank == 0:
        publish_config(config, output, args.resume)

    def event(kind, **fields):
        with (output / f"audit-rank{rank}.jsonl").open("a") as f:
            f.write(json.dumps({"event": kind, "time": time.time(), "rank": rank, **fields}) + "\n")

    with mmap_checkpoints():
        # Fail data preparation before allocating the neural model.
        if config.get("validation_mode") == "none":
            if config.data.val is not None or config.eval_every != 0:
                raise ValueError("Train-only requires real val=None and eval_every=0")
            train, val = instantiate(config.data.train), None
        else:
            from fastwam.runtime import build_datasets

            train, val = build_datasets(config.data)
        sample = next(iter(torch.utils.data.DataLoader(train, batch_size=1, num_workers=0)))
        dim = int(config.model.proprio_dim)
        validate_real_batch(sample, dim, train.latent_cache is not None)
        event(
            "real_batch",
            shapes={k: list(v.shape) for k, v in sample.items() if isinstance(v, torch.Tensor)},
            train_samples=len(train),
            val_samples=len(val) if val is not None else 0,
        )
        del sample
        # Bound peak CPU model loading independently on each assigned node.
        with Path(f"/tmp/fastwam-model-load-slot{local_rank % options['model_load_parallelism']}.lock").open(
            "w"
        ) as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            model = instantiate(config.model, model_dtype=torch.bfloat16, device=f"cuda:{local_rank}")
            release_cpu_temporaries()
        if options["vae_backend"] == "eager":
            model._encode_video_latents = eager_vae_encoder(model)
        if train.latent_cache is not None:
            from .cache_inputs import enable_cached_inputs

            enable_cached_inputs(model)
        event(
            "model_loaded",
            gpu_bytes=torch.cuda.memory_allocated(),
            parameters=sum(p.numel() for p in model.parameters()),
        )
        initial_hash = hashlib.sha256(
            model.action_expert.head.weight.detach().float().cpu().numpy().tobytes()
        ).hexdigest()
        original_loss = model.training_loss

        def loss(sample):
            value, metrics = original_loss(sample)
            if not torch.isfinite(value).all():
                raise FloatingPointError("Nonfinite training loss")
            if args.audit:
                event(
                    "loss",
                    loss=float(value.detach()),
                    metrics=metrics,
                    gpu_peak=torch.cuda.max_memory_allocated(),
                )
            return value, metrics

        model.training_loss = loss

        def gradient(g):
            if not torch.isfinite(g).all():
                raise FloatingPointError("Nonfinite action-head gradient")
            if args.audit:
                event("gradient", norm=float(g.float().norm()))
            return g

        model.action_expert.head.weight.register_hook(gradient)

        class Trainer(Wan22Trainer):
            _last_saved = None

            def _build_scheduler(self, *args, **kwargs):
                if options["fused_adam"]:
                    self.optimizer = fused_adam_from_fresh_optimizer(self.optimizer)
                return super()._build_scheduler(*args, **kwargs)

            def _build_loader(self, dataset, worker_init_fn=None):
                from fastwam.utils.samplers import ResumableEpochSampler

                from .sampling import compact_epoch_sampler_class

                self.train_sampler = compact_epoch_sampler_class(ResumableEpochSampler)(
                    dataset, self.seed, self.batch_size, self.accelerator.num_processes
                )
                return torch.utils.data.DataLoader(
                    dataset,
                    batch_size=self.batch_size,
                    sampler=self.train_sampler,
                    num_workers=self.num_workers,
                    pin_memory=True,
                    worker_init_fn=worker_init_fn,
                    **loader_runtime_options(self.num_workers, options),
                )

            def evaluate(self):
                result = super().evaluate()
                event("validation", step=self.global_step, metrics=result)
                return result

            def save_checkpoint(self):
                if self._last_saved and self._last_saved[0] == self.global_step:
                    return self._last_saved[1]
                info = super().save_checkpoint()
                from .run_loop import finalize_checkpoint

                if self.accelerator.is_main_process:
                    execution = config.get("execution") or {}
                    report = finalize_checkpoint(
                        output,
                        self.global_step,
                        self.accelerator.num_processes,
                        budget_gib=execution.get("storage_budget_gib"),
                        keep=execution.get("keep_checkpoints", 2),
                        pinned_steps=execution.get("pinned_steps", ()),
                    )
                    event("checkpoint_committed", **report)
                self.accelerator.wait_for_everyone()
                self._last_saved = (self.global_step, info)
                unwrapped = self.accelerator.unwrap_model(self.model)
                value = hashlib.sha256(
                    unwrapped.action_expert.head.weight.detach().float().cpu().numpy().tobytes()
                ).hexdigest()
                event(
                    "checkpoint",
                    step=self.global_step,
                    epoch=self.epoch,
                    batch_in_epoch=self.batch_in_epoch,
                    initial_action_head_sha256=initial_hash,
                    action_head_sha256=value,
                    action_head_changed=value != initial_hash,
                    gpu_peak=torch.cuda.max_memory_allocated(),
                    state_path=str(Path(self.state_dir) / f"step_{self.global_step:06d}"),
                )
                if (
                    config.get("validation_mode") != "none"
                    and args.stop_after_step
                    and self.global_step >= args.stop_after_step
                ):
                    raise StopAfterCheckpoint()
                return info

        trainer = Trainer(model, train, val, cfg=config)
        restored_model = trainer.accelerator.unwrap_model(trainer.model)
        initial_hash = hashlib.sha256(
            restored_model.action_expert.head.weight.detach().float().cpu().numpy().tobytes()
        ).hexdigest()
        event(
            "trainer_ready",
            resumed_step=trainer.global_step,
            world_size=trainer.accelerator.num_processes,
            distributed_type=str(trainer.accelerator.distributed_type),
            action_head_sha256=initial_hash,
            epoch=trainer.epoch,
            batch_in_epoch=trainer.batch_in_epoch,
            scheduler_last_epoch=trainer.scheduler.state_dict().get("last_epoch"),
            learning_rate=float(trainer.optimizer.param_groups[0]["lr"]),
        )
        try:
            if config.get("validation_mode") == "none":
                from .run_loop import train_loop

                train_loop(trainer, stop_after_step=args.stop_after_step, event=event)
            else:
                # Preserve the accepted native held-out evaluation/resume entry.
                trainer.train()
            event("complete", step=trainer.global_step)
        except StopAfterCheckpoint:
            event("intentional_checkpoint_stop", step=trainer.global_step)
        finally:
            train.close()
            if val is not None and val is not train:
                val.close()
            trainer.accelerator.end_training()


if __name__ == "__main__":
    main()
