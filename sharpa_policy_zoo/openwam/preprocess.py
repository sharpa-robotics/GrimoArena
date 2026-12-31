# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Build a reusable D01 OpenWAM feature cache from an Arena manifest."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import numpy as np
import os
import subprocess
import time
import torch
import torch.multiprocessing as mp
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

import openwam
from safetensors import safe_open
from safetensors.torch import save_file

from sharpa_policy_protocol import dataset as protocol_dataset
from sharpa_policy_protocol.dataset import DatasetManifest
from sharpa_policy_protocol.spec import D01
from sharpa_policy_zoo.openwam.cache import same_contract
from sharpa_policy_zoo.openwam.cache.cache_data import WindowClips, prepare_dataset
from sharpa_policy_zoo.openwam.contract import UPSTREAM_COMMIT
from sharpa_policy_zoo.openwam.data import DEFAULT_CONFIG_PATH, DataConfig

SCHEMA = 1


def write_json(path, value):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def save_tensors(path, tensors):
    if any(value.is_floating_point() and not torch.isfinite(value).all() for value in tensors.values()):
        raise ValueError(f"Non-finite encoder features: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f".{os.getpid()}.tmp")
    save_file({k: v.contiguous() for k, v in tensors.items()}, str(temporary))
    temporary.replace(path)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def input_contract(args, manifest, config):
    files = list(args.weights_dir.glob("checkpoint_step_*.safetensors"))
    if len(files) != 1:
        raise ValueError(f"Expected one Foundation checkpoint under {args.weights_dir}")
    files.append(args.weights_dir / "config.yaml")
    files.extend(p for p in (args.weights_dir / "tokenizer").rglob("*") if p.is_file())
    sources = {}
    for session in manifest.train + manifest.val:
        path = manifest.episode_path(session)
        st = path.stat()
        sources[session] = dict(
            path=str(path.resolve()),
            bytes=st.st_size,
            mtime_ns=st.st_mtime_ns,
            prompt=manifest.instruction_for(session),
        )
    module_dir = Path(__file__).resolve().parent
    upstream_commit = subprocess.check_output(
        ["git", "-C", str(Path(openwam.__file__).resolve().parents[1]), "rev-parse", "HEAD"], text=True
    ).strip()
    if upstream_commit != UPSTREAM_COMMIT:
        raise ValueError(f"Expected pinned OpenWAM {UPSTREAM_COMMIT}, found {upstream_commit}")
    return dict(
        schema=SCHEMA,
        data_config=asdict(config),
        seed=args.seed,
        smoke=args.smoke,
        mode="online-video-text-cache-only" if getattr(args, "online_video", False) else "frozen-features",
        shard_size=args.shard_size,
        batch_size=args.batch_size,
        video_prefetch=getattr(args, "prefetch_video", False),
        manifest_sha256=sha256(args.manifest),
        weights={str(p.relative_to(args.weights_dir)): sha256(p) for p in sorted(files)},
        code={
            n: sha256((module_dir / "cache" if n in ("cache_data.py", "cache_encoder.py") else module_dir) / n)
            for n in ("preprocess.py", "cache_data.py", "cache_encoder.py", "data.py", "contract.py")
        },
        upstream_commit=upstream_commit,
        uv_lock_sha256=sha256(module_dir / "uv.lock"),
        episode_reader_sha256=sha256(Path(protocol_dataset.__file__)),
        protocol_spec_sha256=sha256(Path(protocol_dataset.__file__).with_name("spec.py")),
        sources=sources,
    )


def make_index(sessions, config, args):
    index = {}
    for split in ("train", "val"):
        selected = [(s, item) for s, item in sessions.items() if item["split"] == split]
        if args.smoke:
            selected = selected[:1]
        for session, item in selected:
            n = item["num_windows"]
            if n < 1:
                raise ValueError(f"No action target in {session}")
            rows = sorted({0, n - 1}) if args.smoke else range(n)
            shards = []
            for i in range(0, len(rows), args.shard_size):
                path = f"vision/{split}/{session}/{i:07d}.safetensors"
                shards.append(dict(path=path, start_rows=list(rows[i : i + args.shard_size])))
            text_hash = hashlib.sha256(item["prompt"].encode()).hexdigest()
            index[session] = dict(item, text=f"text/{text_hash}.safetensors", shards=shards)
    return dict(schema=SCHEMA, sessions=index, seed=args.seed, data_config=asdict(config), smoke=args.smoke)


def check_vision(path, count, config):
    with safe_open(str(path), framework="pt", device="cpu") as f:
        shapes = {k: list(f.get_slice(k).get_shape()) for k in f.keys()}
    dims = config.interface.dim(D01)
    if shapes["action_mask"] != [count, config.action_horizon, dims] or shapes["video_mask"] != [
        count,
        config.action_horizon // config.video_stride + 1,
    ]:
        raise ValueError(f"Invalid masks in {path}")
    for k in ("input_latents", "first_frame_latents"):
        temporal = 1 + config.action_horizon // config.video_stride // 4 if k == "input_latents" else 1
        expected = [count, 48, temporal, config.image_height // 16, config.image_width // 16]
        if shapes[k] != expected:
            raise ValueError(f"Invalid {k} shape in {path}")


def prepared_video_batches(clips, rows, batch_size, *, pin_memory):
    """Prepare native uint8 clips ahead of VAE execution without changing their pixels."""
    starts = list(range(0, len(rows), batch_size))
    if not starts:
        return

    def prepare(start):
        result = []
        for row in rows[start : start + batch_size]:
            pixels = torch.from_numpy(np.stack([np.asarray(frame) for frame in clips(row)]))
            result.append(pixels.pin_memory() if pin_memory else pixels)
        return result

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="openwam-vae-input") as pool:
        pending = pool.submit(prepare, starts[0])
        for index in range(len(starts)):
            batch = pending.result()
            if index + 1 < len(starts):
                pending = pool.submit(prepare, starts[index + 1])
            yield batch


def encode_shard(encoder, clips, item, rows, config, batch_size, path, *, prefetch=False):
    visual = {"input_latents": [], "first_frame_latents": []}
    batches = (
        prepared_video_batches(clips, rows, batch_size, pin_memory=True)
        if prefetch
        else ([clips(row) for row in rows[start : start + batch_size]] for start in range(0, len(rows), batch_size))
    )
    for batch in batches:
        features = encoder.encode_video(batch)
        for key in visual:
            visual[key].append(features[key])
    tensors = {key: torch.cat(values) for key, values in visual.items()}
    r = torch.tensor(rows)[:, None]
    steps = torch.arange(1, config.action_horizon + 1)
    offsets = torch.arange(0, config.action_horizon + 1, config.video_stride)
    valid = r + steps < item["num_rows"]
    tensors["action_mask"] = valid[:, :, None].expand(-1, -1, config.interface.dim(D01))
    tensors["video_mask"] = r + offsets < item["num_rows"]
    save_tensors(path, tensors)
    check_vision(path, len(rows), config)


def vision_worker(rank, devices, assignments, index, manifest, args):
    from sharpa_policy_zoo.openwam.cache.cache_encoder import FoundationCacheEncoder

    device = devices[rank]
    torch.cuda.set_device(device)
    torch.set_num_threads(2)
    config = DataConfig.from_payload(index["data_config"])
    encoder = None
    completed = 0
    for session in assignments[rank]:
        item = index["sessions"][session]
        reader = manifest.reader(session, interface=config.interface)
        try:
            clips = WindowClips(reader, session, item["split"], args.seed, config)
            for shard in item["shards"]:
                path = args.cache_dir / shard["path"]
                rows = shard["start_rows"]
                if path.exists():
                    check_vision(path, len(rows), config)
                    continue
                if encoder is None:
                    encoder = FoundationCacheEncoder(args.weights_dir, f"cuda:{device}", load_text=False)
                encode_shard(
                    encoder,
                    clips,
                    item,
                    rows,
                    config,
                    args.batch_size,
                    path,
                    prefetch=getattr(args, "prefetch_video", False),
                )
                completed += len(rows)
                write_json(
                    args.cache_dir / f"progress-node{args.node_rank}-gpu{rank}.json",
                    dict(windows=completed, updated_at=time.time(), session=session),
                )
                print(f"GPU {device} wrote {shard['path']} ({len(rows)} windows)", flush=True)
        finally:
            reader.close()


def build(args, devices):
    from sharpa_policy_zoo.openwam.cache.cache_encoder import FoundationCacheEncoder

    config = DataConfig.load(args.config)
    manifest = DatasetManifest.load(args.manifest, root=getattr(args, "data_root", None))
    output = args.cache_dir
    print("Checking manifest, encoder weights and cache configuration", flush=True)
    contract = input_contract(args, manifest, config)
    contract_path = output / "contract.json"
    if contract_path.exists():
        if not same_contract(json.loads(contract_path.read_text()), contract):
            raise ValueError(f"Cache inputs changed. Choose a new --cache-dir: {output}")
        if (output / "COMPLETE.json").exists():
            print(f"Cache already complete: {output}")
            return
    else:
        if any(p.name != ".writer.lock" for p in output.iterdir()):
            raise ValueError(f"Refusing to mix cache with existing files in {output}")
        write_json(contract_path, contract)
    manifest.save(output / "manifest.json")
    index = make_index(prepare_dataset(manifest, output, config), config, args)
    prompts = {v["text"]: v["prompt"] for v in index["sessions"].values()}
    torch.cuda.set_device(devices[0])
    encoder = FoundationCacheEncoder(args.weights_dir, f"cuda:{devices[0]}", load_video=False)
    for path, prompt in prompts.items():
        save_tensors(output / path, encoder.encode_text([prompt]))
    del encoder
    torch.cuda.empty_cache()

    if args.online_video:
        # Native training resamples RGB augmentation every epoch; cache only text and numeric metadata.
        write_json(output / "index.json", index)
        totals = {
            split: sum(item["num_windows"] for item in index["sessions"].values() if item["split"] == split)
            for split in ("train", "val")
        }
        write_json(
            output / "COMPLETE.json",
            dict(
                schema=SCHEMA,
                mode="online-video-text-cache-only",
                windows=totals,
                contract_sha256=sha256(contract_path),
                normalization_sha256=sha256(output / "normalization.json"),
                index_sha256=sha256(output / "index.json"),
            ),
        )
        return
    devices = devices[: len(index["sessions"])]
    assignments = [[] for _ in devices]
    loads = [0] * len(devices)
    for session, item in sorted(index["sessions"].items(), key=lambda kv: -kv[1]["num_windows"]):
        rank = loads.index(min(loads))
        assignments[rank].append(session)
        loads[rank] += sum(len(s["start_rows"]) for s in item["shards"])
    if len(devices) == 1:
        vision_worker(0, devices, assignments, index, manifest, args)
    else:
        mp.spawn(vision_worker, args=(devices, assignments, index, manifest, args), nprocs=len(devices))
    write_json(output / "index.json", index)
    totals = {
        split: sum(
            len(s["start_rows"])
            for item in index["sessions"].values()
            if item["split"] == split
            for s in item["shards"]
        )
        for split in ("train", "val")
    }
    write_json(
        output / "COMPLETE.json",
        dict(
            schema=SCHEMA,
            windows=totals,
            contract_sha256=sha256(contract_path),
            normalization_sha256=sha256(output / "normalization.json"),
            index_sha256=sha256(output / "index.json"),
        ),
    )
    print(f"Complete: {output} {totals}", flush=True)


def distributed_build(args, devices):
    """Coordinate one immutable index and 32 disjoint VAE workers over shared storage."""
    output = args.cache_dir
    prepared = output / "PREPARED.json"
    if args.node_rank == 0:
        config = DataConfig.load(args.config)
        manifest = DatasetManifest.load(args.manifest, root=getattr(args, "data_root", None))
        contract = input_contract(args, manifest, config)
        contract_path = output / "contract.json"
        if contract_path.exists():
            if not same_contract(json.loads(contract_path.read_text()), contract):
                raise ValueError("Cache inputs changed; use a new directory")
        else:
            write_json(contract_path, contract)
        if (output / "COMPLETE.json").exists():
            return
        manifest.save(output / "manifest.json")
        index = make_index(prepare_dataset(manifest, output, config), config, args)
        from sharpa_policy_zoo.openwam.cache.cache_encoder import FoundationCacheEncoder

        torch.cuda.set_device(devices[0])
        encoder = FoundationCacheEncoder(args.weights_dir, f"cuda:{devices[0]}", load_video=False)
        for path, prompt in {v["text"]: v["prompt"] for v in index["sessions"].values()}.items():
            save_tensors(output / path, encoder.encode_text([prompt]))
        del encoder
        torch.cuda.empty_cache()
        write_json(output / "index.json", index)
        write_json(
            prepared,
            dict(contract_sha256=sha256(contract_path), num_nodes=args.num_nodes, workers_per_node=len(devices)),
        )
    started = time.monotonic()
    while not prepared.exists():
        if time.monotonic() - started > 3600:
            raise TimeoutError("Waiting for shared cache preparation")
        time.sleep(2)
    shared = json.loads(prepared.read_text())
    if shared["num_nodes"] != args.num_nodes or shared["workers_per_node"] != len(devices):
        raise ValueError("Cache worker topology differs")
    if shared["contract_sha256"] != sha256(output / "contract.json"):
        raise ValueError("Prepared contract changed")
    index = json.loads((output / "index.json").read_text())
    manifest = DatasetManifest.load(output / "manifest.json")
    all_assignments = [[] for _ in range(args.num_nodes * len(devices))]
    loads = [0] * len(all_assignments)
    for session, item in sorted(index["sessions"].items(), key=lambda kv: -kv[1]["num_windows"]):
        worker = loads.index(min(loads))
        all_assignments[worker].append(session)
        loads[worker] += sum(len(shard["start_rows"]) for shard in item["shards"])
    assignments = all_assignments[args.node_rank * len(devices) : (args.node_rank + 1) * len(devices)]
    if len(devices) == 1:
        vision_worker(0, devices, assignments, index, manifest, args)
    else:
        mp.spawn(vision_worker, args=(devices, assignments, index, manifest, args), nprocs=len(devices))
    write_json(output / f"NODE_{args.node_rank}_COMPLETE.json", shared)
    if args.node_rank != 0:
        return
    while not all((output / f"NODE_{node}_COMPLETE.json").exists() for node in range(args.num_nodes)):
        if time.monotonic() - started > 21600:
            raise TimeoutError("Waiting for other cache nodes")
        time.sleep(2)
    config = DataConfig.from_payload(index["data_config"])
    for item in index["sessions"].values():
        for shard in item["shards"]:
            check_vision(output / shard["path"], len(shard["start_rows"]), config)
    totals = {
        split: sum(
            len(shard["start_rows"])
            for item in index["sessions"].values()
            if item["split"] == split
            for shard in item["shards"]
        )
        for split in ("train", "val")
    }
    write_json(
        output / "COMPLETE.json",
        dict(
            schema=SCHEMA,
            windows=totals,
            contract_sha256=sha256(output / "contract.json"),
            normalization_sha256=sha256(output / "normalization.json"),
            index_sha256=sha256(output / "index.json"),
        ),
    )
    print(f"CACHE COMPLETE {totals}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", "--data_root", type=Path)
    parser.add_argument("--online-video", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--weights-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--prefetch-video", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--shard-size", type=int, default=128)
    parser.add_argument("--devices", default="0", help="Comma-separated local CUDA device indices")
    parser.add_argument("--node-rank", type=int, default=0)
    parser.add_argument("--num-nodes", type=int, default=1)
    parser.add_argument("--smoke", action="store_true", help="Encode first and last windows of one session per split")
    args = parser.parse_args()
    if args.online_video and (args.num_nodes != 1 or args.smoke):
        parser.error("Online-video metadata preparation runs once on one node without --smoke")
    if not args.online_video and DataConfig.load(args.config).color_jitter:
        parser.error("Frozen feature caches require color_jitter=0; use online video for augmentation")
    devices = [int(x) for x in args.devices.split(",")]
    if len(set(devices)) != len(devices) or any(not 0 <= d < torch.cuda.device_count() for d in devices):
        parser.error("Choose distinct, visible CUDA devices")
    if min(args.batch_size, args.shard_size) < 1:
        parser.error("Batch and shard sizes must be positive")
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    if not 0 <= args.node_rank < args.num_nodes:
        parser.error("Invalid cache node rank")
    lock_name = ".writer.lock" if args.num_nodes == 1 else f".writer-node-{args.node_rank}.lock"
    with (args.cache_dir / lock_name).open("a") as writer:
        fcntl.flock(writer, fcntl.LOCK_EX | fcntl.LOCK_NB)
        (distributed_build if args.num_nodes > 1 else build)(args, devices)


if __name__ == "__main__":
    main()
