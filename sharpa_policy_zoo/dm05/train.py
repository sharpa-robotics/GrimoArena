# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Fine-tune DM0.5 on a dataset manifest; runs single-process or under torchrun.

Example (one node, 8 GPUs)::

    torchrun --nproc_per_node 8 -m sharpa_policy_zoo.dm05.train --run_config sharpa_policy_zoo/dm05/configs/core.json \
        --manifest manifest.json --run_dir runs/dm05_core --pretrained /path/to/DM05

Training uses OpenDM's trainer, a Hugging Face Trainer with FSDP across GPUs, and the released fp32 weights with
bfloat16 compute. Each checkpoint directory ``<run_dir>/checkpoint-<step>`` holds the model, the processor, the
norm stats and the optimizer state; ``--resume`` continues from the latest one.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import logging
import os
import torch
from pathlib import Path
from transformers import AutoProcessor, TrainerCallback

from opendm.data.collator import TrainingCollator
from opendm.exp.dm05_exp import DM05DataConfig, DM05Exp, DM05ModelConfig, DM05OptimizerConfig, DM05TrainerConfig
from opendm.trainer.trainer import DMTrainer

from sharpa_policy_protocol.dataset import DatasetManifest
from sharpa_policy_zoo.dm05.d01_policy import Dm05RunConfig, build_model, input_transforms, save_norm_stats
from sharpa_policy_zoo.dm05.data import Dm05Dataset, compute_norm_stats

logger = logging.getLogger(__name__)

# Command-line overrides of Dm05RunConfig fields, applied on top of --run_config.
_RUN_OVERRIDES = {
    "steps": "num_train_steps",
    "batch_size": "batch_size",
    "gradient_accumulation_steps": "gradient_accumulation_steps",
    "peak_lr": "peak_lr",
    "warmup_steps": "warmup_steps",
    "num_workers": "num_workers",
    "save_interval": "save_interval",
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run_config", type=Path, default=None, help="Dm05RunConfig JSON; defaults if unset")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data_root", type=Path, default=None, help="Relocate the manifest's session root")
    parser.add_argument("--run_dir", type=Path, required=True)
    parser.add_argument("--pretrained", type=Path, default=None, help="DM05 checkpoint directory (Dexmal/DM05)")
    parser.add_argument("--resume", action="store_true", help="Continue from the latest checkpoint of run_dir")
    parser.add_argument("--steps", type=int, default=None, help="Override num_train_steps")
    parser.add_argument("--batch_size", type=int, default=None, help="Override the global batch size")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=None)
    parser.add_argument("--peak_lr", type=float, default=None)
    parser.add_argument("--warmup_steps", type=int, default=None)
    parser.add_argument("--num_workers", type=int, default=None)
    parser.add_argument("--save_interval", type=int, default=None)
    return parser.parse_args(argv)


def run_config_from_args(args) -> Dm05RunConfig:
    """Return the run settings: the saved ones when resuming, otherwise ``--run_config``; overrides apply to both."""
    if args.resume:
        run = Dm05RunConfig.load(args.run_dir.resolve())
    elif args.run_config is not None:
        run = Dm05RunConfig.from_json(args.run_config)
    else:
        run = Dm05RunConfig()
    overrides = {field: getattr(args, arg) for arg, field in _RUN_OVERRIDES.items() if getattr(args, arg) is not None}
    return dataclasses.replace(run, **overrides)


def latest_checkpoint(run_dir: Path) -> Path | None:
    """Return the ``checkpoint-<step>`` directory with the highest step, or None."""
    checkpoints = [path for path in run_dir.glob("checkpoint-*") if path.name.split("-")[-1].isdigit()]
    return max(checkpoints, key=lambda path: int(path.name.split("-")[-1]), default=None)


class SaveAtEnd(TrainerCallback):
    """Save a checkpoint at the last step, whether or not it falls on the save interval."""

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step >= state.max_steps:
            control.should_save = True
        return control


class D01Trainer(DMTrainer):
    """OpenDM's trainer, with its FSDP setup skipped when training runs without FSDP, such as on one GPU.

    A run's ``optim`` other than OpenDM's ``adamw`` and ``muon_adamw`` names a Hugging Face optimizer, such as
    ``adamw_8bit``, which halves the optimizer memory when a run must fit on fewer GPUs.
    """

    def _link_exp_config(self):
        training_args = super()._link_exp_config()
        optim = self.exp_config.optimizer_config.optim
        if optim not in ("adamw", "muon_adamw"):
            training_args.optim = optim
        if training_args.gradient_accumulation_steps > 1:
            # The Trainer otherwise runs all but the last micro-batch of an optimizer step under FSDP.no_sync,
            # which keeps the full, unsharded gradients on every GPU until the step and does not fit an 80 GB
            # A800 next to the float32 weights. Reducing after every micro-batch adds up the same gradient.
            training_args.accelerator_config.gradient_accumulation_kwargs = {"sync_each_batch": True}
        return training_args

    def create_accelerator_and_postprocess(self) -> None:
        super().create_accelerator_and_postprocess()
        # The Trainer already divides each micro-batch loss by the accumulation steps. The backward() of
        # accelerate divides by its own accumulation setting as well, which made the accumulated gradient that
        # many times too small (grad_norm 0.31 with 4 steps against 1.25 without accumulation). The Trainer
        # does not use the accumulation of accelerate, so that setting is 1.
        self.accelerator.gradient_accumulation_steps = 1

    def _configure_fsdp_precision(self) -> None:
        if getattr(self.accelerator.state, "fsdp_plugin", None) is not None:
            super()._configure_fsdp_precision()

    def _configure_fsdp_auto_wrap(self) -> None:
        if getattr(self.accelerator.state, "fsdp_plugin", None) is not None:
            super()._configure_fsdp_auto_wrap()


@dataclasses.dataclass
class D01TrainerConfig(DM05TrainerConfig):
    """OpenDM's trainer settings plus the seed, which DMTrainer reads from the trainer config."""

    seed: int = 42


def make_experiment(run: Dm05RunConfig, run_dir: Path, pretrained: Path, world_size: int) -> DM05Exp:
    """Return the OpenDM experiment settings that DMTrainer reads: model, optimizer, trainer and norm stats."""
    per_device, accumulation = run.device_batch(world_size)
    return DM05Exp(
        model_config=DM05ModelConfig(
            model_name_or_path=str(pretrained),
            chunk_size=run.action_horizon,
            precision_policy=run.precision_policy,
            bf16=run.precision_policy == "bf16_mixed",
            llm_attn_implementation=run.llm_attn_implementation,
            vision_attn_implementation=run.vision_attn_implementation,
            action_attn_implementation=run.action_attn_implementation,
            liger_kernel=run.liger_kernel,
        ),
        optimizer_config=DM05OptimizerConfig(
            optim=run.optim, base_lr=run.peak_lr, warmup_steps=run.warmup_steps, weight_decay=run.weight_decay
        ),
        trainer_config=D01TrainerConfig(
            output_dir=str(run_dir),
            num_train_steps=run.num_train_steps,
            per_device_train_batch_size=per_device,
            gradient_accumulation_steps=accumulation,
            save_steps=run.save_interval,
            save_total_limit=run.save_total_limit,
            dataloader_num_workers=run.num_workers,
            dataloader_persistent_workers=run.num_workers > 0,
            dataloader_prefetch_factor=2 if run.num_workers > 0 else None,
            model_max_length=run.model_max_length,
            bf16=run.precision_policy == "bf16_mixed",
            tf32=False,
            seed=run.seed,
        ),
        # The norm stats are read from <run_dir>/assets/norm_stats.json.
        data_config=DM05DataConfig(norm_stats_root=str(run_dir / "assets")),
    )


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", force=True)
    args = parse_args(argv)
    # DMTrainer reads WORLD_SIZE; a single process runs without torchrun. LOCAL_RANK is left unset in that
    # case, as accelerate takes its presence as a request for distributed training.
    os.environ.setdefault("WORLD_SIZE", "1")
    world_size = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_main = int(os.environ.get("RANK", "0")) == 0
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)

    run_dir = args.run_dir.resolve()
    run = run_config_from_args(args)
    resume_from = latest_checkpoint(run_dir) if args.resume else None
    assert not args.resume or resume_from is not None, f"No checkpoint to resume in {run_dir}"
    if args.resume:
        pretrained = Path((run_dir / "pretrained.txt").read_text().strip())
    else:
        assert args.pretrained is not None, "--pretrained is required unless resuming"
        pretrained = args.pretrained.resolve()
    manifest = DatasetManifest.load(run_dir / "manifest.json" if args.resume else args.manifest, root=args.data_root)
    norm_stats_path = run_dir / "assets" / "norm_stats.json"
    if is_main and not args.resume:
        assert latest_checkpoint(run_dir) is None, f"{run_dir} already has checkpoints; use --resume"
        run_dir.mkdir(parents=True, exist_ok=True)
        run.save(run_dir)
        manifest.save(run_dir / "manifest.json")
        (run_dir / "pretrained.txt").write_text(str(pretrained) + "\n")
        raw_dataset = Dm05Dataset(
            manifest, manifest.train, run.track, run.action_horizon, run.full_chunks_only, run.delta_mask
        )
        state_stats, action_stats = compute_norm_stats(
            raw_dataset.readers, run.action_horizon, run.full_chunks_only, run.delta_mask
        )
        save_norm_stats(norm_stats_path, state_stats, action_stats)
    if world_size > 1:
        # Reading or writing a checkpoint on network storage can take well over NCCL's default 10 minutes
        # while the other ranks wait in a collective.
        torch.distributed.init_process_group("nccl", timeout=datetime.timedelta(hours=1), device_id=device)
        torch.distributed.barrier()
    assert norm_stats_path.is_file(), f"{norm_stats_path} was not written"

    exp = make_experiment(run, run_dir, pretrained, world_size)
    processor = AutoProcessor.from_pretrained(pretrained, trust_remote_code=True)
    transforms = input_transforms(processor, norm_stats_path, run, training=True)
    dataset = Dm05Dataset(
        manifest, manifest.train, run.track, run.action_horizon, run.full_chunks_only, run.delta_mask, transforms
    )
    if is_main:
        logger.info(
            "track %s: %d train samples from %d sessions, world size %d, %d steps of %d samples",
            run.track,
            len(dataset),
            len(manifest.train),
            world_size,
            run.num_train_steps,
            run.batch_size,
        )
    # Built directly on the GPU so that no float32 host copy is made; FSDP shards it from there.
    model = build_model(pretrained, run, device, trainable=True)
    exp.optimizer_config.prepare_model(model)
    trainer = D01Trainer(
        model=model,
        processing_class=processor,
        exp_config=exp,
        train_dataset=dataset,
        data_collator=TrainingCollator(processor.tokenizer.pad_token_id, run.model_max_length),
    )
    trainer.add_callback(SaveAtEnd())
    trainer.train(resume_from_checkpoint=str(resume_from) if resume_from is not None else None)
    trainer.save_state()
    if world_size > 1:
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
