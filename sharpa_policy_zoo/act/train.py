# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Train ACT on a dataset manifest; runs single-process or under torchrun across nodes.

The defaults follow XPolicyLab's ACT recipe: chunk 50, batch 16, 6000 epochs of one random row per episode,
constant learning rate 1e-5, KL weight 10, fp32.

Example (one node, 8 GPUs, mobile_tactile track)::

    torchrun --nproc_per_node 8 -m sharpa_policy_zoo.act.train --manifest manifest.json --track mobile_tactile \
        --out runs/act
"""

from __future__ import annotations

import argparse
import json
import os
import time
import torch
import torch.distributed as dist
from pathlib import Path
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler

from sharpa_policy_protocol.dataset import DatasetManifest
from sharpa_policy_protocol.spec import D01, TRACKS, interface_for_track
from sharpa_policy_zoo.act.data import ACTDataset, NormStats
from sharpa_policy_zoo.act.detr.act_model import ACTConfig, ACTModel


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data_root", type=Path, default=None, help="Relocate the manifest's session root")
    parser.add_argument("--out", type=Path, required=True, help="Run directory for config, stats and checkpoints")
    parser.add_argument("--track", choices=sorted(TRACKS), default="core")
    parser.add_argument("--tactile_clip", type=float, default=5.0, help="Bound on normalized tactile values (std)")
    parser.add_argument("--epochs", type=int, default=6000, help="Each epoch draws one row from every episode")
    parser.add_argument("--batch_size", type=int, default=16, help="Global batch size, split across GPUs")
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--lr_backbone", type=float, default=1e-5)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--chunk_size", type=int, default=50)
    parser.add_argument("--kl_weight", type=float, default=10.0)
    parser.add_argument("--hidden_dim", type=int, default=512)
    parser.add_argument("--dim_feedforward", type=int, default=3200)
    parser.add_argument("--image_height", type=int, default=480)
    parser.add_argument("--image_width", type=int, default=640)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--val_every", type=int, default=100, help="Epochs between validations")
    parser.add_argument("--save_every", type=int, default=1000, help="Epochs between checkpoints")
    parser.add_argument("--log_every", type=int, default=100, help="Optimizer steps between loss lines")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=False)
    return parser.parse_args(argv)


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
    config = ACTConfig(
        track=args.track,
        state_dim=interface.dim(D01) + interface.tactile_dim(D01),
        action_dim=interface.dim(D01),
        camera_names=interface.camera_keys,
        chunk_size=args.chunk_size,
        hidden_dim=args.hidden_dim,
        dim_feedforward=args.dim_feedforward,
        kl_weight=args.kl_weight,
        image_height=args.image_height,
        image_width=args.image_width,
        tactile_clip=args.tactile_clip,
    )
    assert args.batch_size % world_size == 0, "The global batch size must divide evenly across GPUs"
    train_set = ACTDataset(manifest, manifest.train, config, stats=None)
    stats = NormStats.from_readers(train_set.readers)
    train_set.stats = stats
    val_set = ACTDataset(manifest, manifest.val, config, stats) if manifest.val else None
    if is_main:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "checkpoints").mkdir(exist_ok=True)
        (args.out / "config.json").write_text(json.dumps(config.to_dict(), indent=2) + "\n")
        stats.save(args.out / "stats.json")
        (args.out / "train_args.json").write_text(json.dumps(vars(args), indent=2, default=str) + "\n")
        print(f"{len(manifest.train)} train sessions, world size {world_size}")

    sampler = DistributedSampler(train_set, world_size, rank, shuffle=True, seed=args.seed) if distributed else None
    loader = DataLoader(
        train_set,
        batch_size=args.batch_size // world_size,
        sampler=sampler,
        shuffle=sampler is None,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
    )
    model = ACTModel(config, pretrained_backbone=True).to(device)
    param_groups = [
        {"params": [p for n, p in model.named_parameters() if "backbone" not in n and p.requires_grad]},
        {
            "params": [p for n, p in model.named_parameters() if "backbone" in n and p.requires_grad],
            "lr": args.lr_backbone,
        },
    ]
    optimizer = torch.optim.AdamW(param_groups, lr=args.lr, weight_decay=args.weight_decay)
    if distributed:
        model = DistributedDataParallel(model, device_ids=[local_rank])

    bare_model = model.module if distributed else model

    def validate() -> float:
        """Return the mean L1 loss over one random row of every validation episode."""
        # Only rank 0 validates, so run the bare module: a DDP forward broadcasts buffers to the other ranks.
        bare_model.eval()
        val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=2)
        losses = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.bf16):
            for batch in val_loader:
                batch = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
                l1 = bare_model(batch["qpos"], batch["image"], batch["actions"], batch["is_pad"])["l1"]
                losses.append(l1.item())
        bare_model.train()
        return sum(losses) / max(len(losses), 1)

    model.train()
    started = time.monotonic()
    step = 0
    # The learning rate stays constant, as in the original.
    for epoch in range(1, args.epochs + 1):
        if sampler is not None:
            sampler.set_epoch(epoch)
        for batch in loader:
            step += 1
            batch = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.bf16):
                losses = model(batch["qpos"], batch["image"], batch["actions"], batch["is_pad"])
            optimizer.zero_grad(set_to_none=True)
            losses["loss"].backward()
            optimizer.step()
            if is_main and step % args.log_every == 0:
                elapsed = time.monotonic() - started
                print(
                    f"epoch {epoch} step {step} loss {losses['loss'].item():.4f} l1 {losses['l1'].item():.4f}"
                    f" kl {losses['kl'].item():.4f} {elapsed:.0f}s",
                    flush=True,
                )
        if is_main and val_set is not None and epoch % args.val_every == 0:
            print(f"epoch {epoch} step {step} val_l1 {validate():.4f}", flush=True)
        if is_main and (epoch % args.save_every == 0 or epoch == args.epochs):
            state = bare_model.state_dict()
            torch.save(state, args.out / "checkpoints" / f"epoch_{epoch}.pt")
            torch.save(state, args.out / "policy_last.pt")
    if distributed:
        dist.barrier()
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
