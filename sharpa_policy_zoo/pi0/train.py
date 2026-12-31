# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0
#
# The optimization loop follows openpi's scripts/train_pytorch.py (Apache-2.0,
# https://github.com/Physical-Intelligence/openpi); the data comes from the shared EpisodeReader instead
# of LeRobot, and pretrained weights whose shapes differ from the D01 model are re-initialized.

"""Fine-tune PyTorch pi0 on a dataset manifest; runs single-process or under torchrun.

Example (one node, 8 GPUs)::

    torchrun --nproc_per_node 8 -m sharpa_policy_zoo.pi0.train --run_config run_config.json \
        --manifest manifest.json --run_dir runs/pi0_core --pretrained pi0_base_pytorch

Each checkpoint directory ``<run_dir>/checkpoints/<step>`` holds ``model.safetensors`` (the EMA weights,
served for inference), ``model_raw.safetensors`` (the optimized weights) and the norm stats. The latest
checkpoint also holds ``train_state.pt`` with the optimizer state, which ``--resume`` continues from.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import logging
import math
import numpy as np
import os
import shutil
import time
import torch
import torch.distributed as dist
from pathlib import Path

import jax
import safetensors.torch
from openpi.models import model as _model
from openpi.models_pytorch.pi0_pytorch import PI0Pytorch
from openpi.shared import normalize as _normalize
from openpi.training import data_loader as _data

from sharpa_policy_protocol.dataset import DatasetManifest
from sharpa_policy_zoo.pi0.d01_policy import Pi0RunConfig, build_model, make_train_config
from sharpa_policy_zoo.pi0.data import Pi0Dataset, compute_norm_stats

logger = logging.getLogger(__name__)

# Command-line overrides of Pi0RunConfig fields, applied on top of --run_config.
_RUN_OVERRIDES = {
    "steps": "num_train_steps",
    "batch_size": "batch_size",
    "peak_lr": "peak_lr",
    "warmup_steps": "warmup_steps",
    "num_workers": "num_workers",
    "save_interval": "save_interval",
    "log_interval": "log_interval",
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run_config", type=Path, default=None, help="Pi0RunConfig JSON; defaults if unset")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data_root", type=Path, default=None, help="Relocate the manifest's session root")
    parser.add_argument("--run_dir", type=Path, required=True)
    parser.add_argument("--pretrained", type=Path, default=None, help="Directory with a PyTorch model.safetensors")
    parser.add_argument("--resume", action="store_true", help="Continue from the latest checkpoint of run_dir")
    parser.add_argument("--steps", type=int, default=None, help="Override num_train_steps")
    parser.add_argument("--batch_size", type=int, default=None, help="Override the global batch size")
    parser.add_argument("--peak_lr", type=float, default=None)
    parser.add_argument("--warmup_steps", type=int, default=None)
    parser.add_argument("--num_workers", type=int, default=None)
    parser.add_argument("--save_interval", type=int, default=None)
    parser.add_argument("--log_interval", type=int, default=None)
    return parser.parse_args(argv)


def run_config_from_args(args) -> Pi0RunConfig:
    """Return the run settings: the saved ones when resuming, otherwise ``--run_config``; overrides apply to both."""
    if args.resume:
        run = Pi0RunConfig.load(args.run_dir.resolve())
    elif args.run_config is not None:
        run = Pi0RunConfig.from_json(args.run_config)
    else:
        run = Pi0RunConfig()
    overrides = {field: getattr(args, arg) for arg, field in _RUN_OVERRIDES.items() if getattr(args, arg) is not None}
    return dataclasses.replace(run, **overrides)


def load_pretrained(model: PI0Pytorch, path: Path, device: torch.device) -> None:
    """Load matching tensors from ``path/model.safetensors``; projections of another width stay re-initialized."""
    pretrained = safetensors.torch.load_file(str(path / "model.safetensors"), device=str(device))
    own = model.state_dict()
    matching = {key: value for key, value in pretrained.items() if key in own and own[key].shape == value.shape}
    skipped = sorted(set(pretrained) - set(matching))
    missing, unexpected = model.load_state_dict(matching, strict=False)
    assert not unexpected, f"Unexpected pretrained keys: {unexpected[:5]}"
    # Tied weights, such as the token embedding and the LM head, are saved once under one of their names.
    loaded_storage = {own[key].data_ptr() for key in matching}
    untied_missing = [key for key in missing if own[key].data_ptr() not in loaded_storage]
    # Only the state/action projections depend on the model widths.
    assert all("proj" in key for key in untied_missing), f"Pretrained weights miss keys: {untied_missing[:5]}"
    logger.info("Loaded %d pretrained tensors; re-initialized %s", len(matching), skipped)


def latest_checkpoint(run_dir: Path) -> Path | None:
    """Return the checkpoint directory with the highest step, or None."""
    checkpoints = run_dir / "checkpoints"
    steps = [int(path.name) for path in checkpoints.iterdir() if path.name.isdigit()] if checkpoints.is_dir() else []
    return checkpoints / str(max(steps)) if steps else None


class WeightAverage:
    """Float32 exponential moving average of a model's parameters."""

    def __init__(self, model: torch.nn.Module, decay: float):
        self.decay = decay
        self.params = [param for _, param in model.named_parameters()]
        self.shadow = [param.detach().float().clone() for param in self.params]
        # State-dict names of every parameter; tied parameters have several.
        self.state_names: dict[int, list[str]] = {}
        for name, value in model.state_dict(keep_vars=True).items():
            self.state_names.setdefault(id(value), []).append(name)

    @torch.no_grad()
    def update(self) -> None:
        # Per tensor, so that a bfloat16 parameter has only one float32 copy at a time.
        for param, shadow in zip(self.params, self.shadow):
            shadow.lerp_(param.detach().float(), 1 - self.decay)

    @torch.no_grad()
    def load(self, state: dict[str, torch.Tensor]) -> None:
        """Load averages saved by ``save``; a tied parameter may be stored under any of its names."""
        for param, shadow in zip(self.params, self.shadow):
            name = next(name for name in self.state_names[id(param)] if name in state)
            shadow.copy_(state[name])

    @torch.no_grad()
    def save(self, model: torch.nn.Module, path: Path) -> None:
        """Save ``model``'s state dict with the averages in place of the parameters, each tensor once.

        The model's parameters are not touched: replacing ``param.data`` with a tensor of another dtype
        would reset the gradient accumulators that DistributedDataParallel hooks into.
        """
        averages = {id(param): shadow for param, shadow in zip(self.params, self.shadow)}
        tensors = {}
        saved = set()
        for name, value in model.state_dict(keep_vars=True).items():
            if id(value) in saved:
                continue
            saved.add(id(value))
            tensors[name] = averages.get(id(value), value).detach().contiguous()
        safetensors.torch.save_file(tensors, str(path), metadata={"format": "pt"})


def _collate(items):
    return jax.tree.map(lambda *xs: np.stack([np.asarray(x) for x in xs], axis=0), *items)


def _worker_init(_worker_id: int) -> None:
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", force=True)
    args = parse_args(argv)
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    distributed = world_size > 1
    if distributed:
        # Saving a checkpoint to network storage can take minutes while the other ranks wait.
        dist.init_process_group("nccl", timeout=datetime.timedelta(hours=1))
    rank = dist.get_rank() if distributed else 0
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_main = rank == 0
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)

    run_dir = args.run_dir.resolve()
    run = run_config_from_args(args)
    assert run.batch_size % world_size == 0, "batch_size must divide evenly across GPUs"
    resume_from = latest_checkpoint(run_dir) if args.resume else None
    assert not args.resume or resume_from is not None, f"No checkpoint to resume in {run_dir}"
    torch.manual_seed(run.seed + rank)
    np.random.seed(run.seed + rank)
    config = make_train_config(run_dir, run)
    manifest = DatasetManifest.load(run_dir / "manifest.json" if args.resume else args.manifest, root=args.data_root)
    raw_dataset = Pi0Dataset(manifest, manifest.train, run.track, run.action_horizon, run.full_chunks_only)
    if is_main and not args.resume:
        assert not (run_dir / "checkpoints").exists(), f"{run_dir} already has checkpoints; use --resume"
        run_dir.mkdir(parents=True, exist_ok=True)
        run.save(run_dir)
        manifest.save(run_dir / "manifest.json")
        norm_stats = compute_norm_stats(raw_dataset.readers, run.action_horizon, run.full_chunks_only, run.delta_mask)
        _normalize.save(run_dir / "assets" / run.asset_id, norm_stats)
    if is_main:
        logger.info(
            "track %s: %d train samples from %d sessions, world size %d",
            run.track,
            len(raw_dataset),
            len(manifest.train),
            world_size,
        )
    if distributed:
        dist.barrier()
    data_config = config.data.create(config.assets_dirs, config.model)
    assert data_config.norm_stats is not None, "Norm stats were not written"
    dataset = _data.transform_dataset(raw_dataset, data_config)
    sampler = (
        torch.utils.data.DistributedSampler(dataset, world_size, rank, shuffle=True, seed=run.seed, drop_last=True)
        if distributed
        else None
    )
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=run.batch_size // world_size,
        sampler=sampler,
        shuffle=sampler is None,
        num_workers=run.num_workers,
        multiprocessing_context="spawn" if run.num_workers > 0 else None,
        persistent_workers=run.num_workers > 0,
        collate_fn=_collate,
        worker_init_fn=_worker_init,
        drop_last=True,
    )

    # Float32 weights and optimizer state with bfloat16 compute, as openpi's JAX training keeps them: AdamW
    # updates of bfloat16 weights at fine-tuning learning rates mostly round to no change.
    model_cfg = dataclasses.replace(config.model, dtype="float32")
    compute_dtype = getattr(torch, config.pytorch_training_precision)
    # Built directly on the GPU: a float32 copy on the host would take about 13 GB per process.
    model = build_model(model_cfg, run, device)
    model.gradient_checkpointing_enable()
    if resume_from is not None:
        safetensors.torch.load_model(model, str(resume_from / "model_raw.safetensors"), device=str(device))
        logger.info("Resuming from %s", resume_from)
    elif args.pretrained is not None:
        load_pretrained(model, args.pretrained, device)
    # Every rank holds identical weights, so only rank 0 keeps the average.
    average = WeightAverage(model, run.ema_decay) if is_main and run.ema_decay else None
    if average is not None and resume_from is not None:
        average.load(safetensors.torch.load_file(str(resume_from / "model.safetensors"), device=str(device)))
    if distributed:
        model = torch.nn.parallel.DistributedDataParallel(
            model,
            device_ids=[local_rank],
            find_unused_parameters=True,
            gradient_as_bucket_view=True,
            static_graph=world_size >= 8,
        )
    bare_model = model.module if distributed else model
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=run.peak_lr,
        betas=(config.optimizer.b1, config.optimizer.b2),
        eps=config.optimizer.eps,
        weight_decay=config.optimizer.weight_decay,
    )
    step = 0
    epoch = 0
    if resume_from is not None:
        train_state = torch.load(resume_from / "train_state.pt", map_location=device, weights_only=False)
        optimizer.load_state_dict(train_state["optimizer"])
        step = train_state["step"]
        epoch = train_state["epoch"]
    schedule = config.lr_schedule

    def learning_rate(step: int) -> float:
        if step < schedule.warmup_steps:
            initial = schedule.peak_lr / (schedule.warmup_steps + 1)
            return initial + (schedule.peak_lr - initial) * step / schedule.warmup_steps
        progress = min(1.0, (step - schedule.warmup_steps) / max(1, schedule.decay_steps - schedule.warmup_steps))
        return schedule.decay_lr + (schedule.peak_lr - schedule.decay_lr) * 0.5 * (1 + math.cos(math.pi * progress))

    def save(step: int) -> None:
        checkpoints = run_dir / "checkpoints"
        previous = latest_checkpoint(run_dir)
        checkpoint_dir = checkpoints / str(step)
        staging = checkpoints / f"tmp_{step}"
        shutil.rmtree(staging, ignore_errors=True)
        staging.mkdir(parents=True)
        safetensors.torch.save_model(bare_model, str(staging / "model_raw.safetensors"))
        if average is not None:
            average.save(bare_model, staging / "model.safetensors")
        else:
            shutil.copyfile(staging / "model_raw.safetensors", staging / "model.safetensors")
        torch.save({"optimizer": optimizer.state_dict(), "step": step, "epoch": epoch}, staging / "train_state.pt")
        # The served policy reads the norm stats from the checkpoint's own assets.
        _normalize.save(staging / "assets" / run.asset_id, data_config.norm_stats)
        shutil.rmtree(checkpoint_dir, ignore_errors=True)
        staging.rename(checkpoint_dir)
        # Only the latest checkpoint keeps the optimizer state.
        if previous is not None and previous != checkpoint_dir:
            (previous / "train_state.pt").unlink(missing_ok=True)
        logger.info("Saved %s", checkpoint_dir)

    model.train()
    started = time.monotonic()
    losses_since_log = []
    while step < run.num_train_steps:
        if sampler is not None:
            sampler.set_epoch(epoch)
        for batch in loader:
            batch = jax.tree.map(lambda x: torch.as_tensor(x).to(device, non_blocking=True), batch)  # noqa: PLW2901
            observation = _model.Observation.from_dict(batch)
            actions = batch["actions"].to(torch.float32)
            for group in optimizer.param_groups:
                group["lr"] = learning_rate(step)
            with torch.autocast("cuda", dtype=compute_dtype):
                loss = model(observation, actions).mean()
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=config.optimizer.clip_gradient_norm)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            if average is not None:
                average.update()
            step += 1
            if is_main:
                losses_since_log.append(loss.item())
                if step % run.log_interval == 0:
                    logger.info(
                        "step %d epoch %d loss %.4f grad_norm %.3f lr %.3e %.0fs",
                        step,
                        epoch,
                        float(np.mean(losses_since_log)),
                        float(grad_norm),
                        learning_rate(step),
                        time.monotonic() - started,
                    )
                    losses_since_log = []
                if step % run.save_interval == 0 or step == run.num_train_steps:
                    save(step)
            if distributed and (step % run.save_interval == 0 or step == run.num_train_steps):
                # Other ranks wait while rank 0 writes the checkpoint.
                dist.barrier()
            if step >= run.num_train_steps:
                break
        epoch += 1
    if distributed:
        dist.barrier()
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
