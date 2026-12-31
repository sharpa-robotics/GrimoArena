# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Fine-tune the native 66-joint OpenWAM on a completed D01 feature cache."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import numpy as np
import os
import random
import shutil
import time
import torch
import torch.distributed as dist
import uuid
from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path
from torch.utils.data import BatchSampler, DataLoader, DistributedSampler, Subset

from omegaconf import OmegaConf
from openwam.train.utils.optimizer_groups import build_trainable_parameters
from openwam.train.utils.runtime_tuning import apply_deepspeed_runtime_settings, bind_to_gpu_numa_node, maybe_freeze_gc
from openwam.train.utils.seeding import (
    dataloader_worker_init_fn,
    make_dataloader_generator,
    per_step_seed,
    seed_everything,
)
from openwam.train.utils.training_utils import build_cosine_scheduler

from sharpa_policy_zoo.openwam.cache.cached_dataset import CachedOpenWAMDataset
from sharpa_policy_zoo.openwam.cache.cached_inputs import prepare_cached_inputs
from sharpa_policy_zoo.openwam.checkpoint_io import configure_checkpoint_io
from sharpa_policy_zoo.openwam.d01_policy import build_d01_policy
from sharpa_policy_zoo.openwam.data import DEFAULT_CONFIG_PATH, DataConfig
from sharpa_policy_zoo.openwam.tactile import TACTILE_KINDS, attach_tactile, tactile_spec
from sharpa_policy_zoo.openwam.training_control import ClampedScheduler, OffsetBatchSampler

POLICY_DIR = Path(__file__).resolve().parent
DEFAULTS = dict(
    epochs=5,
    save_every_epochs=1,
    batch_size=16,
    grad_accum=1,
    learning_rate=1e-4,
    weight_decay=0.01,
    warmup_ratio=0.05,
    lr_min_ratio=0.01,
    adam_betas=[0.9, 0.95],
    max_grad_norm=1.0,
    num_workers=2,
    seed=42,
    gradient_checkpointing=True,
    lambda_video=1.0,
    lambda_action=1.0,
    offload_optimizer=False,
    train_only=False,
    continue_after_schedule=False,
    save_steps=0,
    online_video=False,
    save_first_steps=0,
    tactile_encoder="",
    lingbot_bundle="",
    lingbot_source="",
    lingbot_sha256="ddb8b435963348fff5b8a83bb48f995978dc8841d82f87be007c775bf5a88055",
)
METRICS = ("loss", "loss_video", "loss_action")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--weights-dir", type=Path)
    p.add_argument("--cache-dir", type=Path)
    p.add_argument("--stop-after-epoch", type=int, help="Stop at a completed epoch without changing the LR schedule")
    p.add_argument("--stop-after-optimizer-steps", type=int, help="Bounded runtime validation only")
    p.add_argument("--train-windows", type=int, help="Use a deterministic subset for smoke tests")
    p.add_argument("--val-windows", type=int, help="Use a deterministic subset for smoke tests")
    for name, value in DEFAULTS.items():
        flag = "--" + name.replace("_", "-")
        if isinstance(value, bool):
            p.add_argument(flag, action=argparse.BooleanOptionalAction, default=None)
        elif name == "adam_betas":
            p.add_argument(flag, nargs=2, type=float)
        else:
            p.add_argument(flag, type=type(value))
    return p.parse_args()


class TrainingModel(torch.nn.Module):
    """This forward passes through DeepSpeed so its gradient and accumulation hooks run."""

    def __init__(self, architecture, cfg):
        super().__init__()
        self.architecture = architecture
        self.lambda_video = cfg["lambda_video"]
        self.lambda_action = cfg["lambda_action"]
        self.track = cfg["track"]
        self.online_video = cfg.get("online_video", False)
        self.tactile = bool(cfg.get("tactile_encoder"))

    def forward(self, batch):
        inputs = (
            self.architecture.prepare_inputs(batch)
            if self.online_video
            else prepare_cached_inputs(self.architecture, batch, self.track)
        )
        if self.tactile:
            maps = torch.stack([torch.as_tensor(sample["tactile_deform3"]) for sample in batch])
            inputs["_tactile_deform3"] = maps.to(self.architecture.device, non_blocking=True)
        return self.architecture.compute_loss(
            **inputs, lambda_video=self.lambda_video, lambda_action=self.lambda_action
        )


def write_json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temp.replace(path)


def file_hash(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def run_settings(args, world):
    old = json.loads((args.run_dir / "train_config.json").read_text()) if args.resume else {}
    if args.resume:
        # Earlier runs checkpointed at every epoch.
        old.setdefault("save_every_epochs", 1)
        old.setdefault("train_only", False)
        old.setdefault("continue_after_schedule", False)
        old.setdefault("save_steps", 0)
        old.setdefault("online_video", False)
        old.setdefault("save_first_steps", 0)
        old.setdefault("tactile_encoder", "")
        old.setdefault("lingbot_bundle", "")
        old.setdefault("lingbot_source", "")
        old.setdefault("lingbot_sha256", "ddb8b435963348fff5b8a83bb48f995978dc8841d82f87be007c775bf5a88055")
        cfg = old.copy()
    else:
        settings = json.loads(args.config.read_text()).get("training", {})
        unknown = settings.keys() - DEFAULTS.keys()
        if unknown:
            raise ValueError(f"Unsupported training settings: {sorted(unknown)}")
        cfg = DEFAULTS.copy()
        cfg.update(settings)
        cfg.update(world_size=world, train_windows=None, val_windows=None)
    for key in (*DEFAULTS, "train_windows", "val_windows", "cache_dir", "weights_dir"):
        val = getattr(args, key)
        if val is not None:
            cfg[key] = str(val.resolve()) if isinstance(val, Path) else val
    if not cfg.get("cache_dir") or not cfg.get("weights_dir"):
        raise ValueError("A fresh run requires --cache-dir and --weights-dir")
    if cfg["epochs"] < 1 or min(cfg["batch_size"], cfg["grad_accum"]) < 1 or cfg["num_workers"] < 0:
        raise ValueError("Invalid epoch, worker, batch or accumulation count")
    if type(cfg["save_every_epochs"]) is not int or cfg["save_every_epochs"] < 0 or cfg["save_steps"] < 0:
        raise ValueError("Checkpoint frequencies must be nonnegative")
    if args.stop_after_epoch is not None and not 1 <= args.stop_after_epoch <= cfg["epochs"]:
        raise ValueError("--stop-after-epoch must be between 1 and epochs")
    for k in ("train_windows", "val_windows"):
        if cfg[k] is not None and cfg[k] < 1:
            raise ValueError(f"{k} must be positive")
    cfg["world_size"] = world
    cfg["local_world_size"] = int(os.environ.get("LOCAL_WORLD_SIZE", "1"))
    cfg["cache_contract_sha256"] = file_hash(Path(cfg["cache_dir"]) / "contract.json")
    cfg["normalization_sha256"] = file_hash(Path(cfg["cache_dir"]) / "normalization.json")
    cache_config = DataConfig.from_payload(
        json.loads((Path(cfg["cache_dir"]) / "contract.json").read_text())["data_config"]
    )
    cfg["track"] = cache_config.track
    cfg["action_mode"] = cache_config.action_mode
    if args.resume:
        old.setdefault("track", cache_config.track)
        old.setdefault("action_mode", cache_config.action_mode)
    if not args.resume and DataConfig.load(args.config) != cache_config:
        raise ValueError("Requested data config differs from the cached data config")
    if args.resume and cfg != old:
        raise ValueError(
            "Resume requires the saved settings and topology; differences: "
            f"{sorted(k for k in cfg if old.get(k) != cfg[k])}"
        )
    if cfg["tactile_encoder"] and not cfg["online_video"]:
        raise ValueError("Tactile training reads deform3 from the recordings and requires --online-video")
    if cfg["tactile_encoder"] not in ("", *TACTILE_KINDS):
        raise ValueError(f"tactile_encoder must be empty or one of {TACTILE_KINDS}")
    if cfg["tactile_encoder"] == "cnn_lingbot" and not (cfg["lingbot_source"] and cfg["lingbot_bundle"]):
        raise ValueError("cnn_lingbot needs lingbot_source (lingbot-touch checkout) and lingbot_bundle (Tiny weights)")
    if not (0 <= cfg["warmup_ratio"] < 1 and 0 <= cfg["lr_min_ratio"] <= 1):
        raise ValueError("warmup_ratio must be in [0,1); lr_min_ratio must be in [0,1]")
    if cfg["learning_rate"] <= 0 or cfg["weight_decay"] < 0 or cfg["max_grad_norm"] < 0:
        raise ValueError("Invalid optimizer settings")
    return cfg


def limited(ds, count):
    if count is None or count >= len(ds):
        return ds
    # Include different sessions in smoke runs rather than selecting adjacent windows.
    indices = np.linspace(0, len(ds) - 1, count, dtype=np.int64)
    return Subset(ds, indices.tolist())


def configure_engine(cfg, device, steps, checkpoint_lock=None):
    import deepspeed

    bind_to_gpu_numa_node()
    architecture, model_cfg, report = build_d01_policy(
        cfg["weights_dir"], device=device, seed=cfg["seed"], track=cfg["track"]
    )
    if cfg["tactile_encoder"]:
        attach_tactile(
            architecture,
            cfg["tactile_encoder"],
            seed=cfg["seed"],
            lingbot_source=cfg["lingbot_source"] or None,
            lingbot_bundle=cfg["lingbot_bundle"] or None,
            lingbot_sha256=cfg["lingbot_sha256"] or None,
        )
        report["tactile"] = dict(
            encoder=cfg["tactile_encoder"],
            trainable=sum(p.numel() for p in architecture.tactile_context.parameters() if p.requires_grad),
            frozen=sum(p.numel() for p in architecture.tactile_context.parameters() if not p.requires_grad),
        )
    architecture.set_training_runtime(
        use_gradient_checkpointing=cfg["gradient_checkpointing"],
        use_gradient_checkpointing_offload=False,
        text_encoder_offload=False,
    )
    model = TrainingModel(architecture, cfg)
    optimizer = torch.optim.AdamW(
        build_trainable_parameters(model),
        lr=cfg["learning_rate"],
        betas=cfg["adam_betas"],
        weight_decay=cfg["weight_decay"],
    )
    scheduler = build_cosine_scheduler(optimizer, total_opt_steps=steps, cfg=OmegaConf.create({"training": cfg}))
    if cfg.get("continue_after_schedule"):
        scheduler = ClampedScheduler(scheduler, optimizer, steps, cfg["learning_rate"] * cfg["lr_min_ratio"])
    zero = {"stage": 2, "contiguous_gradients": True}
    if cfg["offload_optimizer"]:
        zero["offload_optimizer"] = {"device": "cpu", "pin_memory": False}
    ds_config = dict(
        train_micro_batch_size_per_gpu=cfg["batch_size"],
        gradient_accumulation_steps=cfg["grad_accum"],
        bf16={"enabled": True},
        zero_optimization=zero,
        gradient_clipping=cfg["max_grad_norm"],
        checkpoint={"checkpoint_serialization": True},
        zero_force_ds_cpu_optimizer=False,
        zero_allow_untested_optimizer=True,
        steps_per_print=1000000,
    )
    apply_deepspeed_runtime_settings(ds_config)
    engine, _, _, _ = deepspeed.initialize(
        model=model, optimizer=optimizer, lr_scheduler=scheduler, config=ds_config, dist_init_required=False
    )
    configure_checkpoint_io(engine, checkpoint_lock)
    return engine, model_cfg, report


def update_metrics(totals, losses, n):
    vals = torch.stack([losses[k].detach().double() for k in METRICS])
    if not vals.isfinite().all():
        raise FloatingPointError(f"Nonfinite OpenWAM loss: {vals.tolist()}")
    totals[:3] += vals * n
    totals[3] += n


def summarize(totals):
    dist.all_reduce(totals)
    result = dict(zip(METRICS, (totals[:3] / totals[3]).tolist()))
    return dict(result, samples=int(totals[3].item()))


@torch.no_grad()
def validate(engine, dataset, cfg, rank, world, device):
    engine.eval()
    totals = torch.zeros(4, device=device, dtype=torch.float64)
    batch_size = cfg["batch_size"]
    # Assign complete global validation batches without DistributedSampler padding.
    batch_ids = range(rank, math.ceil(len(dataset) / batch_size), world)
    batches = (range(i * batch_size, min((i + 1) * batch_size, len(dataset))) for i in batch_ids)
    loader = DataLoader(dataset, batch_sampler=batches, num_workers=cfg["num_workers"], pin_memory=True)
    with torch.random.fork_rng(devices=[device.index]):
        for i, batch in zip(batch_ids, loader):
            torch.manual_seed(cfg["seed"] + i)
            # ZeRO-2 keeps parameters replicated. Uneven validation shards need no backward hooks.
            losses = engine.module(batch)
            update_metrics(totals, losses, len(batch["start_row"]))
    return summarize(totals)


def latest_checkpoint(run):
    checkpoints = [p for p in (run / "checkpoints").glob("step_*") if (p / "COMPLETE.json").is_file()]
    return max(checkpoints, key=lambda p: int(p.name[5:]), default=None)


def save_epoch(engine, run, epoch, step, rank, cfg, *, next_micro=0, epoch_totals=None):
    folder = run / "checkpoints"
    old = latest_checkpoint(run)
    token = [uuid.uuid4().hex if rank == 0 else None]
    dist.broadcast_object_list(token, src=0)
    stage = folder / (".writing-" + token[0])
    path = folder / f"step_{step}"
    state = dict(epoch=epoch, step=step, cache_contract_sha256=cfg["cache_contract_sha256"])
    if next_micro or epoch_totals is not None:
        state.update(next_micro=next_micro, epoch_totals=epoch_totals)
    if cfg.get("continue_after_schedule") and epoch == cfg["epochs"] and next_micro == 0:
        state["pinned_epoch5"] = True
    if path.exists() and (path / "COMPLETE.json").is_file():
        if json.loads((path / "COMPLETE.json").read_text()) != state:
            raise ValueError(f"Existing checkpoint progress differs: {path}")
        dist.barrier()
        return path
    stage.mkdir(parents=True, exist_ok=True)
    engine.save_checkpoint(str(stage), tag="engine", client_state=state, save_latest=False)
    torch.save(
        dict(
            cpu=torch.get_rng_state(),
            cuda=torch.cuda.get_rng_state(),
            python=random.getstate(),
            numpy=np.random.get_state(),
            epoch_totals=getattr(engine, "_openwam_epoch_totals", None),
        ),
        stage / f"rng_{rank}.pt",
    )
    dist.barrier()
    if rank == 0:
        write_json(stage / "COMPLETE.json", state)
        stage.rename(path)
        restored = getattr(engine, "_openwam_restore_checkpoint", None)
        pinned = old is not None and json.loads((old / "COMPLETE.json").read_text()).get("pinned_epoch5", False)
        if old is not None and old != path and old != restored and not pinned:
            try:
                shutil.rmtree(old)
            except OSError as exc:
                # A committed new checkpoint remains usable if shared storage
                # temporarily retains open files from a previous checkpoint.
                print(f"RETAIN {old}: cleanup deferred ({exc})", flush=True)
        print(f"SAVE epoch={epoch} optimizer_step={step} path={path}", flush=True)
    dist.barrier()
    return path


def restore(engine, run, rank, cfg):
    path = latest_checkpoint(run)
    if path is None:
        raise FileNotFoundError(f"No complete epoch checkpoint in {run}")
    marker = json.loads((path / "COMPLETE.json").read_text())
    # Mapped optimizer tensors may stay live until this engine exits. Shared
    # filesystems cannot remove their directory while those mappings are open.
    engine._openwam_restore_checkpoint = path
    loaded, state = engine.load_checkpoint(str(path), tag="engine")
    # DeepSpeed also returns its own ds_config, version and parameter metadata.
    # Compare the complete application marker without rejecting those engine fields.
    if (
        loaded is None
        or {key: state.get(key) for key in marker} != marker
        or state["cache_contract_sha256"] != cfg["cache_contract_sha256"]
    ):
        raise ValueError(f"Invalid checkpoint: {path}")
    rng = torch.load(path / f"rng_{rank}.pt", map_location="cpu", weights_only=False)
    torch.set_rng_state(rng["cpu"])
    torch.cuda.set_rng_state(rng["cuda"])
    random.setstate(rng["python"])
    np.random.set_state(rng["numpy"])
    if rng.get("epoch_totals") is not None:
        state["epoch_totals"] = rng["epoch_totals"].tolist()
    engine._openwam_resume_progress = state
    return state["epoch"], state["step"]


def train(args, rank, world, device):
    run = args.run_dir
    cfg = run_settings(args, world)
    cache = Path(cfg["cache_dir"])
    weights = Path(cfg["weights_dir"])
    main = rank == 0
    if main and not args.resume:
        if any(p.name != ".writer.lock" for p in run.iterdir()):
            raise ValueError(f"Use --resume or a new run directory: {run}")
        contract = json.loads((cache / "contract.json").read_text())
        expected_files = set(contract["weights"])
        checkpoints = {p.name for p in weights.glob("checkpoint_step_*.safetensors")}
        if checkpoints != {name for name in expected_files if name.endswith(".safetensors")}:
            raise ValueError("The training Foundation directory must match the cached checkpoint selection")
        for name, expected in contract["weights"].items():
            if file_hash(weights / name) != expected:
                raise ValueError(f"Cached encoder assets differ from {weights / name}")
        write_json(run / "train_config.json", cfg)
        shutil.copyfile(cache / "manifest.json", run / "manifest.json")
        shutil.copyfile(cache / "contract.json", run / "cache_contract.json")
    dist.barrier()
    collate = None
    if cfg["online_video"]:
        from openwam.dataloader.collate import openwam_collate

        from sharpa_policy_protocol.dataset import DatasetManifest
        from sharpa_policy_zoo.openwam.data import OpenWAMDataset

        manifest = DatasetManifest.load(cache / "manifest.json")
        data_config = DataConfig.from_payload(json.loads((cache / "contract.json").read_text())["data_config"])
        train_ds = limited(
            OpenWAMDataset(
                manifest,
                "train",
                statistics=cache / "normalization.json",
                augment=True,
                config=data_config,
                tactile=bool(cfg["tactile_encoder"]),
            ),
            cfg["train_windows"],
        )
        val_ds = (
            []
            if cfg["train_only"]
            else limited(
                OpenWAMDataset(
                    manifest,
                    "val",
                    statistics=cache / "normalization.json",
                    augment=False,
                    config=data_config,
                    tactile=bool(cfg["tactile_encoder"]),
                ),
                cfg["val_windows"],
            )
        )
        collate = openwam_collate
    else:
        train_ds = limited(CachedOpenWAMDataset(cache, "train"), cfg["train_windows"])
        val_ds = limited(CachedOpenWAMDataset(cache, "val"), cfg["val_windows"])
    sampler = DistributedSampler(train_ds, world, rank, seed=cfg["seed"])
    if len(val_ds) == 0 and not cfg["train_only"]:
        raise ValueError("Validation split is empty; use explicit --train-only to train without validation")
    batch_sampler = OffsetBatchSampler(BatchSampler(sampler, cfg["batch_size"], drop_last=False))
    loader = DataLoader(
        train_ds,
        batch_sampler=batch_sampler,
        num_workers=cfg["num_workers"],
        pin_memory=True,
        worker_init_fn=dataloader_worker_init_fn,
        generator=make_dataloader_generator(cfg["seed"], rank=rank),
        collate_fn=collate,
        persistent_workers=cfg["num_workers"] > 0,
        **({"prefetch_factor": 1} if cfg["num_workers"] > 0 else {}),
    )
    accum = cfg["grad_accum"]
    full_batches = len(loader)
    updates = math.ceil(full_batches / accum)
    horizon = cfg["epochs"] * updates
    seed_everything(cfg["seed"], rank=rank)
    engine, model_cfg, report = configure_engine(cfg, device, horizon, run / ".checkpoint-io.lock")
    if main and not args.resume:
        write_json(run / "load_report.json", report)
    seed_everything(cfg["seed"], rank=rank)
    epoch0, step = restore(engine, run, rank, cfg) if args.resume else (0, 0)
    progress = getattr(engine, "_openwam_resume_progress", {})
    offset = progress.get("next_micro", 0)
    if not 0 <= offset < full_batches or offset % accum:
        raise ValueError("Invalid resume batch boundary")
    if main:
        print(
            f"READY rank_count={world} global_batch={cfg['batch_size'] * accum * world} "
            f"updates_per_epoch={updates} schedule_steps={horizon} resume_epoch={epoch0} "
            f"resume_micro={offset} continue={cfg['continue_after_schedule']}",
            flush=True,
        )
    epoch = epoch0
    last_epoch = args.stop_after_epoch or cfg["epochs"]
    stop_requested = False
    while cfg["continue_after_schedule"] or epoch < last_epoch:
        epoch_start = time.monotonic()
        sampler.set_epoch(epoch)
        batch_sampler.offset = offset
        engine.train()
        totals = torch.tensor(progress.get("epoch_totals") or [0.0, 0.0, 0.0, 0.0], dtype=torch.float64, device=device)
        torch.cuda.reset_peak_memory_stats()
        update_started = time.monotonic()
        for micro, batch in enumerate(loader, start=offset):
            n = len(batch) if cfg["online_video"] else len(batch["start_row"])
            step_seed = per_step_seed(cfg["seed"], rank=rank, step=epoch * full_batches + micro)
            torch.manual_seed(step_seed)
            torch.cuda.manual_seed_all(step_seed)
            boundary = (micro + 1) % accum == 0 or micro + 1 == full_batches
            engine.set_gradient_accumulation_boundary(boundary)
            losses = engine(batch)
            update_metrics(totals, losses, n)
            group_start = (micro // accum) * accum * cfg["batch_size"]
            group_n = min(accum * cfg["batch_size"], len(sampler) - group_start)
            engine.backward(losses["loss"] * (accum * n / group_n))
            engine.step()
            if not boundary:
                continue
            step += 1
            maybe_freeze_gc(step)
            update_seconds = time.monotonic() - update_started
            if main:
                peak = torch.cuda.max_memory_allocated(device) / 2**30
                print(
                    f"TRAIN epoch={epoch + 1} optimizer_step={step} loss={losses['loss'].item():.6g} "
                    f"next_lr={engine.get_lr()[0]:.6g} peak_GiB={peak:.2f} "
                    f"step_seconds={update_seconds:.4f}",
                    flush=True,
                )
                write_json(
                    run / "progress.json",
                    dict(
                        epoch=epoch + 1,
                        optimizer_step=step,
                        schedule_optimizer_steps=horizon,
                        schedule_complete=step >= horizon,
                        updated_at=time.time(),
                        next_lr=engine.get_lr()[0],
                        step_seconds=update_seconds,
                        loss=losses["loss"].item(),
                        peak_GiB=peak,
                    ),
                )
            flag = torch.tensor(
                int(
                    main
                    and (
                        (run / "STOP_REQUEST.json").exists()
                        or (args.stop_after_optimizer_steps is not None and step >= args.stop_after_optimizer_steps)
                    )
                ),
                device=device,
                dtype=torch.int32,
            )
            dist.broadcast(flag, src=0)
            stop_requested = bool(flag.item())
            periodic = (cfg["save_steps"] > 0 and step % cfg["save_steps"] == 0) or (
                cfg["save_first_steps"] > 0 and step == cfg["save_first_steps"]
            )
            if (periodic or stop_requested) and micro + 1 < full_batches:
                # Each rank keeps its local unfinished-epoch loss sums in its RNG shard.
                engine._openwam_epoch_totals = totals.detach().cpu()
                save_epoch(engine, run, epoch, step, rank, cfg, next_micro=micro + 1)
            update_started = time.monotonic()
            if stop_requested:
                break
        completed_epoch = micro + 1 == full_batches
        if completed_epoch:
            metrics = summarize(totals)
            val = None if cfg["train_only"] else validate(engine, val_ds, cfg, rank, world, device)
            epoch += 1
            if main:
                elapsed = time.monotonic() - epoch_start
                (run / "metrics").mkdir(exist_ok=True)
                write_json(
                    run / "metrics" / f"epoch_{epoch:04d}.json",
                    dict(
                        epoch=epoch,
                        optimizer_step=step,
                        train=metrics,
                        val=val,
                        next_lr=engine.get_lr()[0],
                        train_val_seconds=elapsed,
                        train_val_gpu_hours=world * elapsed / 3600,
                    ),
                )
                print(f"EPOCH COMPLETE epoch={epoch} optimizer_step={step} train={metrics} val={val}", flush=True)
            checkpoint_due = (
                (cfg["save_every_epochs"] > 0 and epoch % cfg["save_every_epochs"] == 0)
                or epoch == cfg["epochs"]
                or stop_requested
                or periodic
            )
            if checkpoint_due:
                engine._openwam_epoch_totals = None
                save_epoch(engine, run, epoch, step, rank, cfg)
            if epoch == cfg["epochs"]:
                export_snapshot(engine, run / "epoch5", model_cfg, weights, cache, step, main)
        offset, progress = 0, {}
        if stop_requested:
            export_snapshot(engine, run / "exports" / f"step_{step}", model_cfg, weights, cache, step, main)
            if main:
                write_json(
                    run / "STOPPED.json",
                    dict(
                        optimizer_step=step,
                        completed_epochs=epoch,
                        next_micro=0 if completed_epoch else micro + 1,
                        saved_at=time.time(),
                    ),
                )
            break
        if args.stop_after_epoch and epoch >= args.stop_after_epoch:
            break
    if not cfg["continue_after_schedule"] and not args.stop_after_epoch:
        export_snapshot(engine, run / "exports" / f"step_{step}", model_cfg, weights, cache, step, main)
    dist.barrier()


def export_snapshot(engine, destination, model_cfg, weights, cache, step, main):
    if main:
        from sharpa_policy_zoo.openwam.export_checkpoint import export_final

        if destination.exists():
            if int((destination / "EXPORT_COMPLETE").read_text()) != step:
                raise ValueError(f"Existing export differs from step {step}: {destination}")
        else:
            architecture = engine.module.architecture
            export_final(
                destination,
                model_cfg,
                architecture.state_dict(),
                weights,
                cache,
                step,
                tactile=tactile_spec(architecture),
            )
        if destination.parent.name == "exports":
            write_json(destination.parent.parent / "latest_export.json", dict(step=step, path=str(destination)))
        print(f"EXPORT step={step} path={destination}", flush=True)
    dist.barrier()


def main():
    args = parse_args()
    import deepspeed

    local = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local)
    if "RANK" not in os.environ:
        raise SystemExit(
            "Launch with torchrun, e.g. torchrun --standalone --nproc-per-node=1 -m sharpa_policy_zoo.openwam.train ..."
        )
    dist.init_process_group("nccl", device_id=torch.device("cuda", local), timeout=timedelta(hours=1))
    deepspeed.init_distributed("nccl", dist_init_required=False)
    try:
        rank, world = dist.get_rank(), dist.get_world_size()
        args.run_dir = args.run_dir.resolve()
        args.run_dir.mkdir(parents=True, exist_ok=True)
        with (args.run_dir / ".writer.lock").open("a") if rank == 0 else nullcontext() as lock:
            if lock is not None:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            train(args, rank, world, torch.device("cuda", local))
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
