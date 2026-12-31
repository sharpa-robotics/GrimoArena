# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Multi-node Phoenix fine-tuning with epoch checkpoints and strict full-state resume.

Visual features come either from a frozen cache or from the frozen encoders on every step
(online), which also permits the official train-only RGB augmentation.
"""

import argparse
import json
import numpy as np
import os
import random
import signal
import time
import torch
from datetime import timedelta
from pathlib import Path
from torch import nn
from torch.utils.data import Dataset

from phoenix_d01.io import atomic_json, file_sha256
from phoenix_d01.training_state import (
    capture_rng,
    checkpoint_metadata,
    deep_speed_config,
    geometry,
    lr_multiplier,
    publish_checkpoint,
    restore_rng,
    sample_indices,
    validate_recipe,
    verify_checkpoint,
)


class CachedTrainingModule(nn.Module):
    def __init__(self, model):
        super().__init__()
        object.__setattr__(self, "_wam", model)
        self.mot, self.proprio_encoder = model.mot, model.proprio_encoder
        if model.action_proprio_encoder is not None:
            raise ValueError("Additional proprio encoder is not part of this contract")
        if {id(p) for p in self.parameters()} != {id(p) for p in model.parameters() if p.requires_grad}:
            raise ValueError("Training wrapper does not include exactly trainable parameters")

    def forward(self, sample):
        from wam.training.losses import frame_training_loss

        return frame_training_loss(self._wam, sample)


class OnlineWindowBatches(Dataset):
    """Item ``i`` is this rank's micro-batch at sampler cursor (start + i // accumulation, i % accumulation).

    Windows carry raw RGB video for on-step encoding plus frozen prompt features. Augmentation draws
    from a generator seeded by the cursor and batch slot, so a resumed run sees identical inputs.
    """

    def __init__(self, recipe, rank, start, limit, prepared, text_features):
        self.recipe, self.rank, self.start, self.prepared = recipe, rank, start, Path(prepared)
        self.length = (limit - start) * recipe["accumulation"]
        self.text = text_features
        self.windows = None

    def __len__(self):
        return self.length

    def __getitem__(self, item):
        from torch.utils.data import default_collate

        from phoenix_d01.augment import ROBOTWIN_AUGMENTATION, sample_augmentation, window_generator
        from phoenix_d01.indexed_data import IndexedPhoenixDataset

        if self.windows is None:
            self.windows = IndexedPhoenixDataset(self.prepared, "train")
        step, micro = divmod(item, self.recipe["accumulation"])
        step += self.start
        samples = []
        for slot, index in enumerate(sample_indices(self.recipe, step, micro, self.rank)):
            augmentation = None
            if self.recipe["augmentation"] == ROBOTWIN_AUGMENTATION:
                augmentation = sample_augmentation(window_generator(self.recipe["seed"], step, micro, self.rank, slot))
            sample = self.windows.window(index, augmentation)
            sample.update(self.text.sample_fields(sample["instruction"]))
            samples.append(sample)
        batch = default_collate(samples)
        batch["sampler_cursor"] = torch.tensor([step, micro])
        return batch


def apply_activation_checkpointing(model, enabled):
    """Set expert-block and mixed-attention recomputation at train time (numerically identical either way)."""
    experts = list(model.mot.mixtures.values())
    if not experts or any(not hasattr(expert, "use_gradient_checkpointing") for expert in experts):
        raise ValueError("Pinned Phoenix experts lack the gradient checkpointing switch")
    if not hasattr(model.mot, "mot_checkpoint_mixed_attn"):
        raise ValueError("Pinned Phoenix MoT lacks the mixed-attention checkpointing switch")
    for expert in experts:
        expert.use_gradient_checkpointing = enabled
    model.mot.mot_checkpoint_mixed_attn = enabled
    return len(experts)


def _loader_worker_init(_):
    torch.set_num_threads(1)


def online_batches(recipe, rank, start, limit, prepared, text_features):
    """Yield this rank's online micro-batches in sampler order from ``recipe["loader_workers"]`` processes."""
    from torch.utils.data import DataLoader

    workers = recipe["loader_workers"]
    loader = DataLoader(
        OnlineWindowBatches(recipe, rank, start, limit, prepared, text_features),
        batch_size=None,
        shuffle=False,
        num_workers=workers,
        prefetch_factor=2 if workers else None,
        persistent_workers=bool(workers),
        pin_memory=True,
        worker_init_fn=_loader_worker_init if workers else None,
    )
    return iter(loader)


def tensor_hashes(items):
    import hashlib

    result = {}
    for name, tensor in items:
        digest = hashlib.sha256(str((tuple(tensor.shape), str(tensor.dtype))).encode())
        for chunk in tensor.detach().reshape(-1).split(1024 * 1024):
            if not torch.isfinite(chunk).all():
                raise ValueError(f"Nonfinite state: {name}")
            digest.update(chunk.cpu().contiguous().view(torch.uint8).numpy().tobytes())
        result[name] = digest.hexdigest()
    return result


def optimizer_hashes(engine):
    values = [(f"master/{i}", p) for i, p in enumerate(engine.optimizer.single_partition_of_fp32_groups)]
    if any(p.dtype != torch.float32 for _, p in values):
        raise ValueError("ZeRO master parameters must remain FP32")
    for i, state in enumerate(engine.optimizer.optimizer.state.values()):
        for key, value in state.items():
            if torch.is_tensor(value):
                if key in ("exp_avg", "exp_avg_sq") and value.dtype != torch.float32:
                    raise ValueError("Adam moments must remain FP32")
                values.append((f"adam/{i}/{key}", value))
    if not values:
        raise ValueError("Optimizer state missing")
    return tensor_hashes(values)


def save(engine, recipe, root, step, rank):
    import torch.distributed as dist

    tag = f"step_{step:08d}.partial"
    partial = root / "checkpoints" / tag
    if rank == 0 and (partial.exists() or partial.with_name(tag.removesuffix(".partial")).exists()):
        raise FileExistsError("Checkpoint already exists; never replace a prior artifact")
    dist.barrier()
    rng = capture_rng(cuda=True)
    record = dict(
        rank=rank,
        rng=rng,
        metadata=checkpoint_metadata(recipe, step),
        model=tensor_hashes(engine.module.state_dict().items()) if rank == 0 else None,
        optimizer=optimizer_hashes(engine),
        scheduler=engine.lr_scheduler.state_dict(),
    )
    engine.save_checkpoint(str(root / "checkpoints"), tag=tag, client_state=record["metadata"], save_latest=False)
    torch.save(record, partial / f"rank_{rank}.pt")
    restore_rng(rng)
    dist.barrier()
    if rank == 0:
        publish_checkpoint(partial, recipe, step)
    dist.barrier()
    return root / "checkpoints" / tag.removesuffix(".partial")


def resume(engine, recipe, path, rank):
    import torch.distributed as dist

    if rank == 0:
        verify_checkpoint(path, recipe)
    dist.barrier()
    value = torch.load(path / f"rank_{rank}.pt", map_location="cpu", weights_only=False)
    loaded, client = engine.load_checkpoint(
        str(path.parent),
        tag=path.name,
        load_module_strict=True,
        load_optimizer_states=True,
        load_lr_scheduler_states=True,
    )
    meta = value["metadata"]
    if loaded:
        from phoenix_d01.checkpoint_io import training_client_metadata

        client = training_client_metadata(client, path)
    if not loaded or client != meta or meta != checkpoint_metadata(recipe, meta["step"]) or value["rank"] != rank:
        raise ValueError("Full resume identity mismatch")
    if optimizer_hashes(engine) != value["optimizer"] or engine.lr_scheduler.state_dict() != value["scheduler"]:
        raise ValueError("Optimizer/scheduler restore differs")
    if rank == 0 and tensor_hashes(engine.module.state_dict().items()) != value["model"]:
        raise ValueError("Model restore differs")
    engine.micro_steps = meta["micro_steps"]
    if (
        engine.global_steps != meta["step"]
        or engine.global_samples != meta["global_samples"]
        or engine.skipped_steps != 0
    ):
        raise ValueError("DeepSpeed optimizer/sample counters did not restore")
    restore_rng(value["rng"])
    return meta["step"]


def _validate_training_artifacts(args):
    """Check the runtime, topology and hash-bound input artifacts."""
    from phoenix_d01.pilot import verify_pilot

    recipe = validate_recipe(json.loads(args.recipe.read_text()))
    acceptance = recipe.get("purpose") == "bounded_gpu_acceptance"
    if args.acceptance_pilot_cache != acceptance:
        raise ValueError("Acceptance recipe and explicit pilot-cache flag must agree")
    import importlib.metadata

    runtime = dict(torch=torch.__version__, cuda=torch.version.cuda, deepspeed=importlib.metadata.version("deepspeed"))
    if recipe.get("runtime") != runtime or runtime["deepspeed"] != "0.18.9":
        raise ValueError("Regenerate the recipe in the pinned GPU runtime after cache/pilot validation")
    rank, world, local = (int(os.environ[k]) for k in ("RANK", "WORLD_SIZE", "LOCAL_RANK"))
    if world != recipe["world_size"]:
        raise ValueError("Recipe and torchrun topology differ")
    online = recipe.get("visual_features", "cached") == "online"
    features = (
        ("text_features_complete_sha256", args.text_features) if online else ("cache_complete_sha256", args.cache)
    )
    if features[1] is None or (args.text_features if not online else args.cache) is not None:
        raise ValueError("Online training takes --text-features; cached training takes --cache")
    for field, folder in [
        ("prepared_sha256", args.prepared),
        features,
        ("initialization_complete_sha256", args.initialization),
    ]:
        if recipe.get(field) != file_sha256(folder / "COMPLETE.json"):
            raise ValueError(f"Recipe artifact mismatch: {field}")
    for name, digest in recipe["code_sha256"].items():
        if file_sha256(Path(__file__).parent / name) != digest:
            raise ValueError(f"Source changed after recipe generation: {name}")
    cache_prevalidated = False
    if online:
        if args.cache_validation_proof or args.pilot_report or args.acceptance_pilot_cache:
            raise ValueError("Cache proofs and pilots apply only to cached visual training")
        return recipe, acceptance, rank, world, local, cache_prevalidated
    if args.pilot_report is None:
        raise ValueError("Cached visual training requires its real-GPU pilot report")
    if recipe.get("cache_validation_proof_sha256") or args.cache_validation_proof:
        if (
            acceptance
            or args.cache_validation_proof is None
            or recipe.get("cache_validation_proof_sha256") != file_sha256(args.cache_validation_proof)
        ):
            raise ValueError("Full-cache validation evidence and recipe must match")
        from phoenix_d01.cache_validation import verify_validation

        verify_validation(args.cache, args.cache_validation_proof)
        cache_prevalidated = True
    verify_pilot(args.cache, args.initialization, args.pilot_report)
    return recipe, acceptance, rank, world, local, cache_prevalidated


def _training_features(args, recipe, numeric, acceptance, *, deep):
    """Return prompt features (online recipes) or the validated frozen-feature dataset (cached recipes)."""
    if recipe.get("visual_features", "cached") == "online":
        from phoenix_d01.text_features import TextFeatures

        if len(numeric) != recipe["train_windows"]:
            raise ValueError("Recipe and dataset window counts differ")
        return TextFeatures(args.text_features, args.prepared)
    from phoenix_d01.cache import CachedDataset

    dataset = CachedDataset(args.cache, numeric, deep=deep)
    expected_scope = "pilot" if acceptance else "full"
    if dataset.contract["scope"] != expected_scope or dataset.marker.get("gpu_features") is not True:
        raise ValueError("Formal training requires complete real-GPU features; pilots/CPU fixtures are rejected")
    if len(dataset) != recipe["train_windows"]:
        raise ValueError("Recipe and dataset window counts differ")
    return dataset


def zero_param_groups(parameters, world):
    """Split parameters into optimizer groups whose ZeRO partition per rank stays below 2**31 elements.

    Fused AdamW in torch 2.7 corrupts the start of a tensor above 2**31 elements, and ZeRO gives each rank one flat
    FP32 partition per param group.

    Args:
        parameters: Model parameters in registration order.
        world: Number of data-parallel ranks.

    Returns:
        A list of ``dict(params=[...])`` groups; one group when the model is small enough.
    """
    group_limit = (2**31 - 1) * world // 2
    groups, current, current_numel = [], [], 0
    for parameter in parameters:
        if current and current_numel + parameter.numel() > group_limit:
            groups.append(dict(params=current))
            current, current_numel = [], 0
        current.append(parameter)
        current_numel += parameter.numel()
    groups.append(dict(params=current))
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("recipe", "prepared", "initialization", "upstream-root", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--cache", type=Path, help="Frozen visual cache (cached recipes)")
    parser.add_argument("--text-features", type=Path, help="Prompt features (online recipes)")
    parser.add_argument("--resume", type=Path)
    parser.add_argument(
        "--cache-validation-proof",
        type=Path,
        help="CPU full-cache validation evidence, bound into the recipe before GPU admission",
    )
    parser.add_argument("--pilot-report", type=Path, help="Real-GPU cache pilot (cached recipes)")
    parser.add_argument("--stop-after", type=int, help="Stop after an optimizer boundary without changing schedule")
    parser.add_argument("--export-every-save", action="store_true")
    parser.add_argument(
        "--acceptance-pilot-cache",
        action="store_true",
        help="Explicit bounded acceptance only; never enables formal pilot-cache training",
    )
    args = parser.parse_args()
    from phoenix_d01.gpu import require_gpu

    require_gpu()
    import torch.distributed as dist

    import deepspeed
    from phoenix_d01.checkpoint_io import install_mmap_checkpoint_reader

    install_mmap_checkpoint_reader()
    from torch.utils.data import default_collate

    from phoenix_d01.artifacts import export_checkpoint
    from phoenix_d01.checkpoint import load_initialization
    from phoenix_d01.d01_policy import build_d01_model, precision_report
    from phoenix_d01.indexed_data import IndexedPhoenixDataset
    from phoenix_d01.prepare import validate_sources

    recipe, acceptance, rank, world, local, cache_prevalidated = _validate_training_artifacts(args)
    torch.set_num_threads(2)
    torch.cuda.set_device(local)
    torch.use_deterministic_algorithms(recipe.get("deterministic_algorithms", True))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    dist.init_process_group("nccl", timeout=timedelta(minutes=30))
    random.seed(recipe["seed"] + rank)
    np.random.seed(recipe["seed"] + rank)
    torch.manual_seed(recipe["seed"] + rank)
    output_lock = None
    if rank == 0:
        from phoenix_d01.run_storage import prepare_output

        output_lock = prepare_output(args.output, recipe, args.resume)
    dist.barrier()
    online = recipe.get("visual_features", "cached") == "online"
    numeric = IndexedPhoenixDataset(args.prepared, "train")
    features = _training_features(args, recipe, numeric, acceptance, deep=rank == 0 and not cache_prevalidated)
    # Bound concurrent host-side model construction and mmap scans by host RAM;
    # every model still loads independently onto its own GPU.
    import fcntl

    from phoenix_d01.gpu import host_load_slots

    slots = host_load_slots()
    lock_root = Path("/tmp/phoenix-d01-model-load")
    lock_root.mkdir(exist_ok=True)
    with (lock_root / f"slot_{local % slots}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        print(json.dumps(dict(rank=rank, stage="loading_model", load_slot=local % slots, load_slots=slots)), flush=True)
        model = build_d01_model(args.prepared / "core.json", args.upstream_root, device=f"cuda:{local}")
        model.mot.flex_masked_batches = False
        model.mot.attention_backend = "sdpa"
        load_initialization(model, args.initialization)
        print(json.dumps(dict(rank=rank, stage="model_loaded")), flush=True)
    precision_report(model)
    if recipe.get("parameter_dtype", "float32") == "bfloat16":
        for module in (model.mot, model.proprio_encoder):
            module.to(dtype=torch.bfloat16)
        model.mot.attention_backend = "flex"
        model.mot.flex_masked_batches = True
        for name in ("flash", "mem_efficient", "cudnn"):
            getattr(torch.backends.cuda, "enable_" + name + "_sdp")(True)
    apply_activation_checkpointing(model, recipe["activation_checkpointing"])
    model.train()

    # Fail if training accidentally invokes a frozen encoder whose features are precomputed.
    def forbidden(*a, **kw):
        raise RuntimeError("Training attempted encoding of precomputed RGB/text features")

    if not online:
        model.joint_visual_encoder.encode = forbidden
    if model.text_encoder is not None:
        model.text_encoder.forward = forbidden
    wrapped = CachedTrainingModule(model)
    optimizer = torch.optim.AdamW(
        zero_param_groups(wrapped.parameters(), world),
        lr=recipe["lr"],
        betas=tuple(recipe["adam_betas"]),
        eps=recipe["adam_eps"],
        weight_decay=recipe["weight_decay"],
        fused=True,
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: lr_multiplier(step, recipe))
    engine, _, _, _ = deepspeed.initialize(
        model=wrapped,
        optimizer=optimizer,
        lr_scheduler=scheduler,
        config=deep_speed_config(recipe),
        dist_init_required=False,
    )
    expected_dtype = torch.bfloat16 if recipe.get("parameter_dtype", "float32") == "bfloat16" else torch.float32
    if any(p.dtype != expected_dtype for p in engine.module.parameters()):
        raise ValueError("Trainable model precision differs from recipe")
    if any(p.dtype != torch.float32 for p in engine.optimizer.single_partition_of_fp32_groups):
        raise ValueError("Optimizer master precision must stay FP32")
    start = resume(engine, recipe, args.resume, rank) if args.resume else 0
    spec = geometry(recipe)
    if rank == 0:
        atomic_json(
            args.output / "TRAINING_READY.json",
            dict(
                resumed_step=start,
                **spec,
                parameter_dtype=str(expected_dtype),
                attention_backend=recipe["attention_backend"],
                zero_stage=recipe["zero_stage"],
                adam_betas=recipe["adam_betas"],
                activation_checkpointing=recipe["activation_checkpointing"],
                world_size=world,
                ready_at=time.time(),
            ),
        )
    limit = min(spec["total_updates"], args.stop_after or spec["total_updates"])
    if limit <= start:
        raise ValueError("Stop boundary must exceed restored optimizer step")
    stopping = [False]
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stopping.__setitem__(0, True))
    log = (args.output / f"metrics_rank_{rank}.jsonl").open("a" if args.resume else "x")
    if online:
        batches = online_batches(recipe, rank, start, limit, args.prepared, features)
    else:
        batches = (
            default_collate([features[i] for i in sample_indices(recipe, step, micro, rank)])
            for step in range(start, limit)
            for micro in range(recipe["accumulation"])
        )
    try:
        for step in range(start, limit):
            began = time.monotonic()
            loss_sum, metric_sums, waited = None, {}, 0.0
            for micro in range(recipe["accumulation"]):
                fetch = time.monotonic()
                batch = next(batches)
                waited += time.monotonic() - fetch
                if online and batch.pop("sampler_cursor").tolist() != [step, micro]:
                    raise ValueError("Online loader order differs from the sampler cursor")
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss, metrics = engine(batch)
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite loss")
                detached = loss.detach().float()
                loss_sum = detached if loss_sum is None else loss_sum + detached
                for key, value in metrics.items():
                    value = value.detach().float()
                    metric_sums[key] = metric_sums[key] + value if key in metric_sums else value
                engine.backward(loss)
                engine.step()
            if engine.global_steps != step + 1 or engine.skipped_steps:
                raise ValueError("Optimizer step skipped or accumulation counter differs")
            row = dict(
                step=step + 1,
                epoch=(step + 1) / spec["updates_per_epoch"],
                loss=float(loss_sum / recipe["accumulation"]),
                loss_scope="rank_mean_over_accumulation",
                lr=engine.get_lr(),
                global_samples=(step + 1) * spec["global_batch"],
                metrics={k: float(v / recipe["accumulation"]) for k, v in metric_sums.items()},
                seconds=time.monotonic() - began,
                loader_wait_seconds=waited,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(local),
                global_grad_norm=float(engine.get_global_grad_norm()),
            )
            if not np.isfinite(row["global_grad_norm"]) or row["global_grad_norm"] <= 0:
                raise ValueError("Missing, zero or nonfinite optimizer gradient norm")
            log.write(json.dumps(row) + "\n")
            log.flush()
            stop = torch.tensor(int(stopping[0]), device=f"cuda:{local}")
            dist.all_reduce(stop, op=dist.ReduceOp.MAX)
            end_epoch = (step + 1) % spec["updates_per_epoch"] == 0
            scheduled_save = (end_epoch or (step + 1) % recipe["save_every"] == 0) and step + 1 >= recipe.get(
                "checkpoint_min_step", 1
            )
            if scheduled_save or step + 1 == limit or bool(stop):
                checkpoint = save(engine, recipe, args.output, step + 1, rank)
                if rank == 0 and args.export_every_save:
                    export_checkpoint(checkpoint, args.prepared, args.output / "exports" / checkpoint.name, recipe)
                if rank == 0:
                    from phoenix_d01.run_storage import retain_checkpoints, storage_within_budget

                    retain_checkpoints(args.output, recipe)
                    if not storage_within_budget(args.output, recipe):
                        stop.fill_(1)
                dist.all_reduce(stop, op=dist.ReduceOp.MAX)
                dist.barrier()
            if rank == 0:
                print(json.dumps(row), flush=True)
            if bool(stop):
                break
    finally:
        log.close()
        numeric.close()
        dist.destroy_process_group()
        if output_lock is not None:
            output_lock.close()
    validate_sources(args.prepared)


if __name__ == "__main__":
    main()
