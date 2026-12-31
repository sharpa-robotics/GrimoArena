# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Train Diffusion Policy on a dataset manifest; runs single-process or under torchrun.

The defaults are the settings of the GrimoArena DP checkpoints. They follow XPolicyLab's DP recipe (batch 128, lr
1e-4 with 500 warmup steps and cosine decay, EMA power 0.75, fp32) with a longer horizon and a fixed number of steps
per task instead of 600 epochs.

Example (one node, 8 GPUs, core track)::

    torchrun --nproc_per_node 8 -m sharpa_policy_zoo.dp.train --manifest manifest.json --track core --out runs/dp
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import time
import torch
import torch.distributed as dist
from pathlib import Path
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler

from sharpa_policy_protocol.dataset import DatasetManifest
from sharpa_policy_protocol.spec import D01, TRACKS, interface_for_track
from sharpa_policy_zoo.dp.data import DPDataset, NormStats
from sharpa_policy_zoo.dp.model import DiffusionPolicy, DPConfig


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data_root", type=Path, default=None, help="Relocate the manifest's session root")
    parser.add_argument("--out", type=Path, required=True, help="Run directory for config, stats and checkpoints")
    parser.add_argument("--track", choices=sorted(TRACKS), default="core")
    parser.add_argument("--tactile_clip", type=float, default=5.0, help="Bound on normalized tactile values (std)")
    parser.add_argument(
        "--action_mode",
        choices=["absolute", "delta"],
        default="absolute",
        help=(
            "Joint targets as positions, or as offsets from the current joint state; "
            "base velocity commands stay absolute"
        ),
    )
    parser.add_argument("--full_chunks_only", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--n_obs_steps", type=int, default=3)
    parser.add_argument("--horizon", type=int, default=16)
    parser.add_argument("--n_action_steps", type=int, default=8)
    parser.add_argument("--image_height", type=int, default=240)
    parser.add_argument("--image_width", type=int, default=320)
    parser.add_argument("--steps", type=int, default=50_000)
    parser.add_argument("--batch_size", type=int, default=128, help="Global batch size, split across GPUs")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-6)
    parser.add_argument("--warmup_steps", type=int, default=500)
    parser.add_argument("--ema_power", type=float, default=0.75)
    parser.add_argument("--ema_max", type=float, default=0.9999)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--val_every", type=int, default=5000)
    parser.add_argument("--val_batches", type=int, default=50)
    parser.add_argument("--sample_val_batches", type=int, default=2, help="Batches denoised at each save")
    parser.add_argument("--save_every", type=int, default=20_000)
    parser.add_argument("--log_every", type=int, default=100, help="Optimizer steps between loss lines")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=False)
    return parser.parse_args(argv)


def _infinite(loader: DataLoader, sampler: DistributedSampler | None):
    epoch = 0
    while True:
        if sampler is not None:
            sampler.set_epoch(epoch)
        yield from loader
        epoch += 1


def _to_device(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    """Move a batch to ``device`` and convert its uint8 images to floats in [0, 1]."""
    batch = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
    batch["images"] = batch["images"].float().div_(255.0)
    return batch


@torch.no_grad()
def _update_ema(ema_model: torch.nn.Module, model: torch.nn.Module, decay: float) -> None:
    for ema_param, param in zip(ema_model.parameters(), model.parameters()):
        ema_param.mul_(decay).add_(param.detach(), alpha=1 - decay)


def main(argv=None) -> int:
    args = parse_args(argv)
    distributed = "WORLD_SIZE" in os.environ and int(os.environ["WORLD_SIZE"]) > 1
    if distributed:
        dist.init_process_group("nccl")
        rank, world_size = dist.get_rank(), dist.get_world_size()
        local_rank = int(os.environ["LOCAL_RANK"])
    else:
        rank, world_size, local_rank = 0, 1, 0
    is_main = rank == 0
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    torch.manual_seed(args.seed + rank)

    manifest = DatasetManifest.load(args.manifest, root=args.data_root)
    interface = interface_for_track(args.track)
    config = DPConfig(
        track=args.track,
        state_dim=interface.dim(D01) + interface.tactile_dim(D01),
        action_dim=interface.dim(D01),
        camera_names=interface.camera_keys,
        action_mode=args.action_mode,
        n_obs_steps=args.n_obs_steps,
        horizon=args.horizon,
        n_action_steps=args.n_action_steps,
        image_height=args.image_height,
        image_width=args.image_width,
        tactile_clip=args.tactile_clip,
        full_chunks_only=args.full_chunks_only,
    )
    assert args.batch_size % world_size == 0, "The global batch size must divide evenly across GPUs"
    train_set = DPDataset(manifest, manifest.train, config, stats=None)
    stats = NormStats.from_readers(train_set.readers, config)
    train_set.stats = stats
    val_set = DPDataset(manifest, manifest.val, config, stats) if manifest.val else None
    if is_main:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "checkpoints").mkdir(exist_ok=True)
        (args.out / "config.json").write_text(json.dumps(config.to_dict(), indent=2) + "\n")
        stats.save(args.out / "stats.json")
        (args.out / "train_args.json").write_text(json.dumps(vars(args), indent=2, default=str) + "\n")
        print(f"{len(train_set)} train samples from {len(manifest.train)} sessions, world size {world_size}")

    sampler = DistributedSampler(train_set, world_size, rank, shuffle=True, seed=args.seed) if distributed else None
    loader = DataLoader(
        train_set,
        batch_size=args.batch_size // world_size,
        sampler=sampler,
        shuffle=sampler is None,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=args.num_workers > 0,
    )
    model = DiffusionPolicy(config).to(device)
    # Only rank 0 saves checkpoints, so only it keeps the EMA weights used for inference.
    ema_model = copy.deepcopy(model).eval().requires_grad_(False) if is_main else None
    if is_main:
        print(f"{sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters", flush=True)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, betas=(0.95, 0.999), eps=1e-8, weight_decay=args.weight_decay
    )
    if distributed:
        model = DistributedDataParallel(model, device_ids=[local_rank])
    bare_model = model.module if distributed else model

    def validate() -> float:
        # Only rank 0 validates, so run the bare module: a DDP forward broadcasts buffers to the other ranks.
        bare_model.eval()
        val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=2)
        losses = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.bf16):
            for index, batch in enumerate(val_loader):
                if index >= args.val_batches:
                    break
                batch = _to_device(batch, device)
                losses.append(bare_model(batch["images"], batch["state"], batch["actions"]).item())
        bare_model.train()
        return sum(losses) / max(len(losses), 1)

    def sampled_error() -> float:
        """Mean absolute error of the EMA model's executed targets on the first validation batches.

        Joint errors are in rad; on the mobile tracks the base command errors (m/s, rad/s) enter the same mean.
        """
        loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=2)
        start = config.n_obs_steps - 1
        executed = slice(start, start + config.n_action_steps)
        half_range = torch.from_numpy(stats.action_half_range).to(device)
        errors = []
        generator = torch.Generator(device).manual_seed(0)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.bf16):
            for index, batch in enumerate(loader):
                if index >= args.sample_val_batches:
                    break
                batch = _to_device(batch, device)
                predicted = ema_model.sample(batch["images"], batch["state"], generator)
                difference = (predicted - batch["actions"])[:, executed] * half_range
                errors.append(difference.abs().mean().item())
        return sum(errors) / max(len(errors), 1)

    model.train()
    started = time.monotonic()
    for step, batch in enumerate(_infinite(loader, sampler), start=1):
        # Linear warmup, then cosine decay to zero.
        if step <= args.warmup_steps:
            scale = step / max(args.warmup_steps, 1)
        else:
            progress = (step - args.warmup_steps) / max(args.steps - args.warmup_steps, 1)
            scale = 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))
        for group in optimizer.param_groups:
            group["lr"] = args.lr * scale
        batch = _to_device(batch, device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.bf16):
            loss = model(batch["images"], batch["state"], batch["actions"])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if is_main:
            # EMA warmup from the original: decay = 1 - (1 + step)^-power, starting at 0.
            ema_step = step - 1
            decay = 0.0 if ema_step <= 0 else min(1 - (1 + ema_step) ** -args.ema_power, args.ema_max)
            _update_ema(ema_model, bare_model, decay)

        if is_main and step % args.log_every == 0:
            elapsed = time.monotonic() - started
            print(
                f"step {step} loss {loss.item():.4f} lr {optimizer.param_groups[0]['lr']:.2e} {elapsed:.0f}s",
                flush=True,
            )
        if is_main and val_set is not None and step % args.val_every == 0:
            print(f"step {step} val_loss {validate():.4f}", flush=True)
        if is_main and (step % args.save_every == 0 or step == args.steps):
            state = ema_model.state_dict()
            torch.save(state, args.out / "checkpoints" / f"step_{step}.pt")
            torch.save(state, args.out / "policy_last.pt")
            if val_set is not None and args.sample_val_batches > 0:
                print(f"step {step} val_sampled_l1_rad {sampled_error():.4f}", flush=True)
        if step >= args.steps:
            break
    if distributed:
        dist.barrier()
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
