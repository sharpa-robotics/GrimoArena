# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Overlap native window preparation with frozen VAE encoding and preserve existing shards."""

import argparse
import fcntl
import json
import math
import os
import shutil
import time
import torch
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from safetensors.torch import save_file

from .cache_inputs import LATENT_SHAPE
from .config import source_audit
from .torch_data import D01Dataset
from .vae_cache import (
    VAE_RELATIVE_PATH,
    NativeVAEEncoder,
    VAECache,
    WindowVideos,
    checked_shard,
    dataset_contract,
    file_hash,
    plan_shards,
    write_json,
)


def write_json_unique(path, value):
    """Replace a shared JSON document using a temporary name unique across hosts and processes."""
    temporary = path.with_name(f".{path.name}.{os.uname().nodename}.{os.getpid()}.{time.time_ns()}.pending")
    try:
        temporary.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def finalize_pipeline_cache(root, plan, contract_hash):
    """Publish the complete index from the CLI coordinator without depending on cross-host flock."""
    marker = root / "COMPLETE.json"
    if marker.exists():
        complete = json.loads(marker.read_text())
        if complete["contract_sha256"] != contract_hash or complete["index_sha256"] != file_hash(root / "index.json"):
            raise ValueError("Completed VAE cache binding changed")
        return True
    entries = []
    for entry in plan:
        path = (root / entry["path"]).with_suffix(".json")
        if not path.exists():
            return False
        saved = json.loads(path.read_text())
        if any(saved.get(key) != value for key, value in entry.items()) or saved["contract_sha256"] != contract_hash:
            raise ValueError("Incompatible VAE cache shard")
        entries.append(saved)
    write_json_unique(root / "index.json", {"windows": plan[-1]["stop"], "shards": entries})
    write_json_unique(
        marker, {"schema": 1, "contract_sha256": contract_hash, "index_sha256": file_hash(root / "index.json")}
    )
    return True


def prepared_batches(videos, entries, batch_size, *, pin_memory):
    """Prepare one following batch on a single thread while the caller encodes the current one."""
    tasks = [(entry, start) for entry in entries for start in range(entry["start"], entry["stop"], batch_size)]
    if not tasks:
        return

    def prepare(task):
        entry, start = task
        values = [videos[row]["video"] for row in range(start, min(start + batch_size, entry["stop"]))]
        batch = torch.stack(values)
        if pin_memory:
            batch = batch.to(dtype=torch.bfloat16).pin_memory()
        return entry, batch

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="fastwam-vae-input") as pool:
        pending = pool.submit(prepare, tasks[0])
        for index in range(len(tasks)):
            item = pending.result()
            if index + 1 < len(tasks):
                pending = pool.submit(prepare, tasks[index + 1])
            yield item


def publish_latents(root, entry, values, contract_hash, profile):
    """Commit one finite shard with the original cache contract and its execution provenance."""
    path = root / entry["path"]
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = path.with_suffix(".json")
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if metadata.exists():
            saved = json.loads(metadata.read_text())
            if (
                any(saved.get(key) != value for key, value in entry.items())
                or saved["contract_sha256"] != contract_hash
            ):
                raise ValueError("Incompatible VAE cache shard")
            checked_shard(path, saved)
            return saved
        if values.dtype != torch.bfloat16 or tuple(values.shape) != (entry["stop"] - entry["start"], *LATENT_SHAPE):
            raise ValueError("Invalid VAE latent shape or dtype")
        if not torch.isfinite(values).all():
            raise ValueError("Nonfinite VAE latents")
        temporary = path.with_suffix(".pending")
        save_file({"input_latents": values.contiguous()}, str(temporary))
        temporary.replace(path)
        saved = {
            **entry,
            "bytes": path.stat().st_size,
            "mtime_ns": path.stat().st_mtime_ns,
            "sha256": file_hash(path),
            "contract_sha256": contract_hash,
            "encoder_execution": profile,
        }
        write_json(metadata, saved)
        return saved


def build_cache_pipelined(
    manifest,
    stats,
    root,
    weights,
    *,
    track="mobile",
    batch_size=8,
    shard_size=128,
    rank=0,
    world_size=1,
    device="cuda:0",
    pin_memory=True,
    encoder=None,
    max_bytes=None,
    finalize=True,
):
    """Keep native pixels, weights and batch geometry while overlapping independent CPU and GPU work."""
    if min(batch_size, shard_size, world_size) < 1 or not 0 <= rank < world_size:
        raise ValueError("Invalid cache batch size, shard size or topology")
    if not all(check["ok"] for check in source_audit()):
        raise ValueError("Pinned FastWAM source audit failed")
    dataset = D01Dataset(manifest, "train", stats, track=track, text_mode="prompt")
    try:
        contract = {
            "dataset": dataset_contract(dataset.numeric, stats),
            "vae_sha256": file_hash(weights),
            "shard_size": shard_size,
            "encoder_batch_size": batch_size,
            "encoder_torch_version": torch.__version__,
            "encoder_cuda_version": torch.version.cuda,
        }
        root = Path(root).resolve()
        root.mkdir(parents=True, exist_ok=True)
        plan = plan_shards(len(dataset), shard_size)
        estimate = len(dataset) * math.prod(LATENT_SHAPE) * 2 + len(plan) * 4096
        if max_bytes is not None and estimate > max_bytes:
            raise ValueError("VAE cache exceeds the requested storage budget")
        with (root / ".prepare.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            path = root / "contract.json"
            if path.exists():
                if json.loads(path.read_text()) != contract:
                    raise ValueError("VAE cache inputs or encoder batch geometry changed")
            else:
                if any(path.name != ".prepare.lock" for path in root.iterdir()):
                    raise ValueError("Refusing to mix VAE cache with existing files")
                write_json_unique(path, contract)
        contract_hash = file_hash(root / "contract.json")
        if (root / "COMPLETE.json").is_file():
            cache = VAECache(root, dataset.numeric, stats)
            for entry in cache.entries[rank::world_size]:
                checked_shard(root / entry["path"], entry)
            return {"complete": True, "windows": len(dataset), "binding": cache.binding}
        pending = []
        reused = 0
        for entry in plan[rank::world_size]:
            path = root / entry["path"]
            if path.with_suffix(".json").exists():
                saved = json.loads(path.with_suffix(".json").read_text())
                if (
                    any(saved.get(key) != value for key, value in entry.items())
                    or saved["contract_sha256"] != contract_hash
                ):
                    raise ValueError("Incompatible completed VAE shard")
                checked_shard(path, saved)
                reused += entry["stop"] - entry["start"]
            else:
                pending.append(entry)
        remaining = sum(entry["stop"] - entry["start"] for entry in pending) * math.prod(LATENT_SHAPE) * 2
        if shutil.disk_usage(root).free < remaining:
            raise ValueError("Insufficient space for assigned cache shards")
        native = None if encoder is not None or not pending else NativeVAEEncoder(weights, device)
        profile = {
            "pipeline_sha256": file_hash(__file__),
            "batch_size": batch_size,
            "prefetch_batches": 1,
            "pinned_bfloat16_input": pin_memory,
            "native_encoder": encoder is None,
            "device_input_buffer_reused": True,
            "native_reference_first_batch_exact": None,
        }
        encoded_count = 0
        started = time.time()
        chunks = []
        device_inputs = {}
        with torch.inference_mode():
            for entry, batch in prepared_batches(
                WindowVideos(dataset.numeric), pending, batch_size, pin_memory=pin_memory
            ):
                if encoder is None:
                    shape = tuple(batch.shape)
                    if shape not in device_inputs:
                        device_inputs[shape] = torch.empty(shape, device=device, dtype=torch.bfloat16)
                    pixels = device_inputs[shape]
                    pixels.copy_(batch, non_blocking=pin_memory)
                    encoded = native.encode(pixels, native.vae.scale).clone()
                    if profile["native_reference_first_batch_exact"] is None:
                        expected = native.vae.model.encode(pixels, native.vae.scale)
                        torch.testing.assert_close(encoded, expected, atol=0, rtol=0)
                        profile["native_reference_first_batch_exact"] = True
                else:
                    encoded = encoder(batch)
                encoded = encoded.detach().to(device="cpu").contiguous()
                if encoded.dtype != torch.bfloat16 or tuple(encoded.shape) != (len(batch), *LATENT_SHAPE):
                    raise ValueError("Encoder returned the wrong latent shape or dtype")
                if not torch.isfinite(encoded).all():
                    raise ValueError("Encoder returned nonfinite latents")
                chunks.append(encoded)
                if sum(len(chunk) for chunk in chunks) == entry["stop"] - entry["start"]:
                    publish_latents(root, entry, torch.cat(chunks), contract_hash, profile)
                    encoded_count += entry["stop"] - entry["start"]
                    chunks = []
                    progress = dict(
                        rank=rank,
                        reused_windows=reused,
                        encoded_windows=encoded_count,
                        elapsed_seconds=time.time() - started,
                        updated_at=time.time(),
                        **profile,
                    )
                    write_json(root / f"progress-rank{rank}.json", progress)
                    print(json.dumps(progress), flush=True)
        if chunks:
            raise ValueError("Incomplete final VAE shard")
        if contract["dataset"] != dataset_contract(dataset.numeric, stats):
            raise ValueError("Source dataset changed during encoding")
        complete = finalize_pipeline_cache(root, plan, contract_hash) if finalize else False
        return dict(complete=complete, windows=len(dataset), reused_windows=reused, encoded_windows=encoded_count)
    finally:
        dataset.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--weights-root", type=Path, required=True)
    parser.add_argument("--track", choices=("core", "mobile"), default="mobile")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--shard-size", type=int, default=128)
    parser.add_argument("--max-gib", type=float)
    parser.add_argument("--wait-seconds", type=float, default=43200)
    args = parser.parse_args(argv)
    if args.max_gib is not None and (not math.isfinite(args.max_gib) or args.max_gib <= 0):
        parser.error("max-gib must be positive and finite")
    rank, world = int(os.environ.get("RANK", "0")), int(os.environ.get("WORLD_SIZE", "1"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local)
    torch.set_num_threads(2)
    report = build_cache_pipelined(
        args.prepared / "manifest.json",
        args.prepared / "norm_stats.json",
        args.cache_dir,
        args.weights_root / VAE_RELATIVE_PATH,
        track=args.track,
        batch_size=args.batch_size,
        shard_size=args.shard_size,
        rank=rank,
        world_size=world,
        device=f"cuda:{local}",
        max_bytes=args.max_gib * 1024**3 if args.max_gib is not None else None,
        finalize=False,
    )
    deadline = time.monotonic() + args.wait_seconds
    while not (args.cache_dir / "COMPLETE.json").is_file():
        if rank == 0:
            finalize_pipeline_cache(
                args.cache_dir,
                plan_shards(report["windows"], args.shard_size),
                file_hash(args.cache_dir / "contract.json"),
            )
        if time.monotonic() > deadline:
            raise TimeoutError("Waiting for remaining VAE cache ranks; completed shards are reusable")
        time.sleep(2)
    report["complete"] = True
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
