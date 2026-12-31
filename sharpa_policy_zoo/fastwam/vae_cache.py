# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Build and read immutable, resumable whole-window Wan VAE latent shards."""

import argparse
import bisect
import fcntl
import hashlib
import json
import math
import os
import shutil
import time
import torch
from collections import OrderedDict
from pathlib import Path

from safetensors.torch import load_file, save_file

from .cache_inputs import LATENT_SHAPE
from .config import ROOT, source_audit, upstream_root

VAE_RELATIVE_PATH = Path("Wan-AI/Wan2.2-TI2V-5B/Wan2.2_VAE.pth")


def file_hash(path):
    checksum = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".pending")
    temporary.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n")
    temporary.replace(path)


def dataset_contract(numeric, stats_path):
    """Bind row order, H5 identity, native pixel processing and normalization to the cache."""
    if numeric.horizon != 32 or numeric.video_stride != 4:
        raise ValueError("The pinned D01 VAE cache requires horizon32 and video_stride4")
    sources = []
    for record, episode in zip(numeric.records, numeric.episodes):
        stat = episode.path.stat()
        sources.append({"record": record, "size": stat.st_size, "mtime_ns": stat.st_mtime_ns})
    paths = [ROOT / name for name in ("torch_data.py", "data.py", "spec.py", "recordings.py", "vae_cache.py")]
    paths += [
        upstream_root() / "src/fastwam/models/wan22" / name
        for name in ("fastwam.py", "wan_video_vae.py", "helpers/loader.py")
    ]
    return {
        "schema": 1,
        "manifest_sha256": numeric.manifest["content_sha256"],
        "track": numeric.track,
        "split": "train",
        "sources": sources,
        "normalization_sha256": file_hash(stats_path),
        "windows": len(numeric),
        "horizon": 32,
        "video_stride": 4,
        "full_chunks_only": numeric.full_chunks_only,
        "pixel_shape": [3, 9, 384, 320],
        "latent_shape": list(LATENT_SHAPE),
        "dtype": "bfloat16",
        "encoding": "whole-window-untiled-native-scale",
        "augmentation": "none",
        "processing_sha256": {
            str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path.relative_to(upstream_root())): file_hash(
                path
            )
            for path in paths
        },
    }


def checked_shard(path, entry, *, full=True):
    if (
        not path.is_file()
        or path.stat().st_size != entry["bytes"]
        or path.stat().st_mtime_ns != entry["mtime_ns"]
        or (full and file_hash(path) != entry["sha256"])
    ):
        raise ValueError(f"Missing or changed VAE cache shard: {path}")
    tensors = load_file(path, device="cpu")
    values = tensors.get("input_latents")
    if (
        set(tensors) != {"input_latents"}
        or values is None
        or values.dtype != torch.bfloat16
        or tuple(values.shape) != (entry["stop"] - entry["start"], *LATENT_SHAPE)
        or (full and not torch.isfinite(values).all())
    ):
        raise ValueError(f"Invalid VAE cache tensors: {path}")
    return values


class VAECache:
    """Read matching completed shards with bounded per-worker memory and integrity checks."""

    def __init__(self, root, numeric, stats_path, binding=None):
        self.root = Path(root).resolve()
        complete = self.root / "COMPLETE.json"
        if not complete.is_file():
            raise ValueError(f"Incomplete VAE cache: {self.root}")
        self.binding = file_hash(complete)
        if binding is not None and binding != self.binding:
            raise ValueError("VAE cache differs from the saved training binding")
        marker = json.loads(complete.read_text())
        for name in ("contract", "index"):
            if file_hash(self.root / f"{name}.json") != marker[f"{name}_sha256"]:
                raise ValueError(f"Changed VAE cache {name}")
        self.contract = json.loads((self.root / "contract.json").read_text())
        if self.contract["dataset"] != dataset_contract(numeric, stats_path):
            raise ValueError("VAE cache data, geometry or processing differs from training")
        index = json.loads((self.root / "index.json").read_text())
        self.entries = index["shards"]
        offset = 0
        for entry in self.entries:
            path = self.root / entry["path"]
            if (
                entry["start"] != offset
                or entry["stop"] <= offset
                or not path.resolve().is_relative_to(self.root)
                or not path.is_file()
                or path.stat().st_size != entry["bytes"]
                or path.stat().st_mtime_ns != entry["mtime_ns"]
            ):
                raise ValueError("Incomplete or invalid VAE cache index")
            offset = entry["stop"]
        if offset != len(numeric) or index["windows"] != offset:
            raise ValueError("VAE cache window count differs from training")
        self.ends = [entry["stop"] for entry in self.entries]
        self._loaded = OrderedDict()
        self._pid = os.getpid()

    def __getitem__(self, index):
        if not 0 <= index < self.ends[-1]:
            raise IndexError(index)
        if os.getpid() != self._pid:
            self._loaded.clear()
            self._pid = os.getpid()
        shard = bisect.bisect_right(self.ends, index)
        entry = self.entries[shard]
        if shard not in self._loaded:
            # Map the shard and touch only the selected row. Full SHA/finite verification
            # belongs to preparation rather than every randomly selected training sample.
            self._loaded[shard] = checked_shard(self.root / entry["path"], entry, full=False)
            while len(self._loaded) > 2:
                self._loaded.popitem(last=False)
        self._loaded.move_to_end(shard)
        value = self._loaded[shard][index - entry["start"]].clone()
        if not torch.isfinite(value).all():
            raise ValueError("Nonfinite VAE cache row")
        return value

    def __getstate__(self):
        return {**self.__dict__, "_loaded": OrderedDict()}


class NativeVAEEncoder:
    """Load only the pinned frozen Wan VAE and encode the same normalized clips as online training."""

    def __init__(self, weights, device):
        from fastwam.models.wan22.helpers.loader import _load_registered_model

        self.device = torch.device(device)
        if self.device.type == "cuda":
            torch.cuda.set_device(self.device)
        self.vae = _load_registered_model(str(weights), "wan_video_vae", torch.bfloat16, str(device))
        self.vae.eval().requires_grad_(False)
        self.encode = torch.compile(self.vae.model.encode, backend="cudagraphs", fullgraph=True)

    @torch.inference_mode()
    def __call__(self, videos):
        return self.encode(videos.to(device=self.device, dtype=torch.bfloat16), self.vae.scale).clone()


def plan_shards(windows, shard_size):
    return [
        {"path": f"latents/shard_{i:07d}.safetensors", "start": start, "stop": min(start + shard_size, windows)}
        for i, start in enumerate(range(0, windows, shard_size))
    ]


class WindowVideos:
    """Reuse independently packed RGB frames while preserving window-local causal VAE encoding."""

    def __init__(self, numeric):
        self.numeric = numeric
        self.frames = OrderedDict()

    def __getitem__(self, index):
        from .spec import CAMERAS
        from .torch_data import pack_rgb_native

        item = self.numeric.window(index)
        episode = self.numeric.episodes[item["episode_index"]]
        frames = []
        for row in item["image_rows"]:
            key = (item["episode_index"], int(row))
            if key not in self.frames:
                images = {camera["key"]: episode.image(camera["key"], int(row))[None] for camera in CAMERAS}
                self.frames[key] = pack_rgb_native(images)
                while len(self.frames) > 64:
                    self.frames.popitem(last=False)
            self.frames.move_to_end(key)
            frames.append(self.frames[key])
        return {"video": torch.cat(frames, dim=1)}


def publish_shard(root, entry, dataset, encoder, batch_size, contract_hash):
    path = root / entry["path"]
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = path.with_suffix(".json")
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if metadata.exists():
            saved = json.loads(metadata.read_text())
            if any(saved.get(k) != v for k, v in entry.items()) or saved["contract_sha256"] != contract_hash:
                raise ValueError("VAE shard belongs to a different cache contract")
            checked_shard(path, saved)
            return saved
        chunks = []
        for start in range(entry["start"], entry["stop"], batch_size):
            video = torch.stack([dataset[row]["video"] for row in range(start, min(start + batch_size, entry["stop"]))])
            encoded = encoder(video).detach().to(device="cpu").contiguous()
            if encoded.dtype != torch.bfloat16 or tuple(encoded.shape) != (len(video), *LATENT_SHAPE):
                raise ValueError("Encoder returned the wrong VAE latent shape/dtype")
            if not torch.isfinite(encoded).all():
                raise ValueError("Encoder returned nonfinite VAE latents")
            chunks.append(encoded)
        temporary = path.with_suffix(".pending")
        save_file({"input_latents": torch.cat(chunks)}, temporary)
        temporary.replace(path)
        saved = {
            **entry,
            "bytes": path.stat().st_size,
            "mtime_ns": path.stat().st_mtime_ns,
            "sha256": file_hash(path),
            "contract_sha256": contract_hash,
        }
        write_json(metadata, saved)
        return saved


def finalize_cache(root, plan, contract_hash):
    with (root / ".finalize.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        entries = []
        for entry in plan:
            sidecar = (root / entry["path"]).with_suffix(".json")
            if not sidecar.is_file():
                return False
            saved = json.loads(sidecar.read_text())
            if any(saved.get(k) != v for k, v in entry.items()) or saved["contract_sha256"] != contract_hash:
                raise ValueError("VAE cache has incompatible shards")
            entries.append(saved)
        write_json(root / "index.json", {"windows": plan[-1]["stop"], "shards": entries})
        write_json(
            root / "COMPLETE.json",
            {"schema": 1, "contract_sha256": contract_hash, "index_sha256": file_hash(root / "index.json")},
        )
        return True


def build_cache(
    manifest,
    stats,
    root,
    weights,
    *,
    track="mobile",
    batch_size=1,
    shard_size=128,
    rank=0,
    world_size=1,
    encoder=None,
    device="cuda:0",
    max_bytes=None,
    plan_only=False,
):
    """Cache each complete training window once, partitioning shards across independently resumable ranks."""
    from .torch_data import D01Dataset

    if min(batch_size, shard_size, world_size) < 1 or not 0 <= rank < world_size:
        raise ValueError("Invalid VAE cache batch/shard size or rank topology")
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
        plan = plan_shards(len(dataset), shard_size)
        estimated_bytes = len(dataset) * math.prod(LATENT_SHAPE) * 2 + len(plan) * 4096
        report = {
            "windows": len(dataset),
            "shards": len(plan),
            "estimated_bytes": estimated_bytes,
            "estimated_gib": estimated_bytes / 1024**3,
            "contract_id": digest(contract),
        }
        if plan_only:
            return report
        if max_bytes is not None and estimated_bytes > max_bytes:
            raise ValueError(f"VAE cache exceeds the requested storage budget: {report}")
        root = Path(root).resolve()
        root.mkdir(parents=True, exist_ok=True)
        with (root / ".prepare.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            path = root / "contract.json"
            if path.exists():
                if json.loads(path.read_text()) != contract:
                    raise ValueError("VAE cache inputs changed; select a new cache directory")
            else:
                if any(p.name != ".prepare.lock" for p in root.iterdir()):
                    raise ValueError("Refusing to mix VAE cache with existing files")
                write_json(path, contract)
        contract_hash = file_hash(root / "contract.json")
        if (root / "COMPLETE.json").exists():
            cache = VAECache(root, dataset.numeric, stats)
            for entry in cache.entries[rank::world_size]:
                checked_shard(root / entry["path"], entry)
            return {**report, "complete": True, "binding": cache.binding}
        assigned = plan[rank::world_size]
        remaining = sum(
            (e["stop"] - e["start"]) * math.prod(LATENT_SHAPE) * 2 for e in assigned if not (root / e["path"]).is_file()
        )
        if shutil.disk_usage(root).free < remaining:
            raise ValueError("Insufficient free space for assigned VAE cache shards")
        videos = WindowVideos(dataset.numeric)
        for entry in assigned:
            if encoder is None and not (root / entry["path"]).with_suffix(".json").exists():
                encoder = NativeVAEEncoder(weights, device)
            saved = publish_shard(root, entry, videos, encoder, batch_size, contract_hash)
            print(json.dumps({"rank": rank, "cached_through": saved["stop"], "windows": len(dataset)}), flush=True)
        if contract["dataset"] != dataset_contract(dataset.numeric, stats):
            raise ValueError("Dataset changed during VAE cache preparation")
        complete = finalize_cache(root, plan, contract_hash)
        return {**report, "complete": complete}
    finally:
        dataset.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--weights-root", type=Path, required=True)
    parser.add_argument("--track", choices=("core", "mobile"), default="mobile")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--shard-size", type=int, default=128)
    parser.add_argument("--max-gib", type=float)
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--wait-seconds", type=float, default=14400)
    args = parser.parse_args(argv)
    if args.max_gib is not None and (not math.isfinite(args.max_gib) or args.max_gib <= 0):
        parser.error("max-gib must be positive and finite")
    rank, world = int(os.environ.get("RANK", "0")), int(os.environ.get("WORLD_SIZE", "1"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    torch.set_num_threads(2)
    report = build_cache(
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
        max_bytes=args.max_gib * 1024**3 if args.max_gib else None,
        plan_only=args.plan_only,
    )
    if not args.plan_only:
        deadline = time.monotonic() + args.wait_seconds
        while not (args.cache_dir / "COMPLETE.json").is_file():
            if time.monotonic() >= deadline:
                raise TimeoutError("Waiting for remaining VAE cache ranks; completed shards are reusable")
            time.sleep(2)
        report["complete"] = True
    print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
