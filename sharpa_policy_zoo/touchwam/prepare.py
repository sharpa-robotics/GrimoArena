# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Prepare a run directory for TouchWAM D01 training: frozen joint data, statistics and the UMT5 text cache.

    python -m sharpa_policy_zoo.touchwam.prepare --manifest manifest.json --data_root <dataset dir> \
        --run_dir <run dir> --pretrained /path/to/TouchWAM-Pretrain [--track mobile_tactile]

Writes, skipping each part that is already complete:

- ``prepared/states.npy``, ``prepared/actions.npy`` (float32, sessions concatenated) and ``prepared/index.json``
  (CPU). States and targets are read with ``sharpa_policy_protocol.EpisodeReader`` on the mobile
  track (69-D: L arm 7, L hand 22, R arm 7, R hand 22, torso 8, base velocity 3), so they are exactly what every
  other D01 policy trains on. Per session it also checks what the TouchWAM reader relies on:
  ``end_row`` (manifest, post-success trim) is within the recording; the touch map
  ``simulation/.../{initial_physics,physics}/tactile/image`` covers every recording row with the same
  ``source_step`` as the head camera (row 0 = initial_physics, row r = physics[r - 1]); the recorded tactile
  sites are left thumb..pinky, then right thumb..pinky.
- ``prepared/normalization_stats.json`` (CPU), see ``data.write_stats``.
- ``text_cache/``: the UMT5 encodings of the split's instructions (one GPU), built with TouchWAM's
  ``scripts/precompute/build_text_cache.py`` from the TouchWAM-Pretrain text encoder.

The task of each session comes from the dataset's ``resim_summary.json`` (next to its ``manifest.json``).
"""

from __future__ import annotations

import argparse
import h5py
import hashlib
import json
import numpy as np
import os
import sys
from multiprocessing import Pool
from pathlib import Path

from sharpa_policy_zoo.touchwam.upstream import compose, dataloader_overrides, load_script, run_paths, set_runtime_env

SCHEMA = "d01_grimo_prepared_v1"
SIM_SITES = [
    f"{side}_{finger}_elastomer"
    for side in ("left", "right")
    for finger in ("thumb", "index", "middle", "ring", "pinky")
]


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def read_session(args):
    session, root, end_row = args
    from sharpa_policy_protocol.dataset import EpisodeReader, episode_file
    from sharpa_policy_protocol.spec import D01, MOBILE

    path = episode_file(Path(root) / session)
    reader = EpisodeReader(path, D01, MOBILE)
    n = reader.num_rows
    if end_row is None:  # the manifest does not trim this session
        end_row = n
    if not 2 <= end_row <= n:
        raise ValueError(f"{session}: end_row {end_row} outside 2..{n}")
    with h5py.File(path, "r") as h:
        cam = h["observation/cameras/binocular/source_step"][:].astype(np.int64)
        g = h["simulation/trajectory/demo_0"]
        ss = np.r_[g["initial_physics/source_step"][:, 0], g["physics/source_step"][:, 0]].astype(np.int64)
        img0, img = g["initial_physics/tactile/image"], g["physics/tactile/image"]
        if len(cam) != n or len(ss) != n or not np.array_equal(cam, ss):
            raise ValueError(f"{session}: tactile rows do not match camera source_step")
        if img0.shape[1:] != (10, 60, 60) or img.shape != (n - 1, 10, 60, 60) or img.dtype != np.uint8:
            raise ValueError(f"{session}: tactile image shape {img0.shape} {img.shape} {img.dtype}")
        snap = h["simulation/snapshot_json"][()]
        snap = json.loads(snap.decode() if isinstance(snap, bytes) else snap)
        sites = [d["frame_id"] for d in _find(snap, "tactile_descriptors")]
        if sites != SIM_SITES:
            raise ValueError(f"{session}: tactile site order {sites}")
    st = os.stat(path)
    return (
        session,
        str(path),
        reader.states.astype(np.float32),
        reader.actions.astype(np.float32),
        n,
        st.st_size,
        st.st_mtime_ns,
        end_row,
    )


def _find(obj, key):
    if isinstance(obj, dict):
        if key in obj:
            return obj[key]
        for v in obj.values():
            r = _find(v, key)
            if r is not None:
                return r
    elif isinstance(obj, list):
        for v in obj:
            r = _find(v, key)
            if r is not None:
                return r
    return None


def freeze(
    manifest_path: Path, out: Path, data_root: Path | None = None, summary_path: Path | None = None, workers: int = 48
) -> dict:
    """Read every session of the manifest with EpisodeReader and write ``states.npy``, ``actions.npy``, ``index.json``."""
    from sharpa_policy_protocol.spec import D01, MOBILE

    manifest_path = Path(manifest_path).resolve()
    m = json.loads(manifest_path.read_text())
    root = str(data_root) if data_root else str(manifest_path.parent / m["root"])
    if not Path(root).is_dir():  # recorded on another machine; use the manifest's own directory
        root = str(manifest_path.parent)
    summary_path = Path(summary_path) if summary_path else Path(root) / "resim_summary.json"
    if not summary_path.is_file():
        summary_path = manifest_path.with_name("resim_summary.json")
    if summary_path.is_file():
        summary = json.loads(summary_path.read_text())
    else:  # released data has no resim_summary.json; each session's meta.json records its task id
        from sharpa_policy_protocol.dataset import session_task

        summary = {s: {"task": session_task(Path(root) / s)} for split in ("train", "val") for s in m[split]}
        missing = [s for s, value in summary.items() if value["task"] is None]
        assert not missing, f"meta.json without a task id: {missing[:5]}"
    end_rows, instructions = m.get("end_rows", {}), m.get("instructions", {})
    jobs = [(s, root, end_rows.get(s)) for split in ("train", "val") for s in m[split]]
    split_of = {s: split for split in ("train", "val") for s in m[split]}
    with Pool(workers) as pool:
        results = pool.map(read_session, jobs, chunksize=4)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    states = np.concatenate([r[2] for r in results])
    actions = np.concatenate([r[3] for r in results])
    episodes, offset = [], 0
    for session, path, _, _, n, size, mtime, end_row in results:
        episodes.append({
            "session": session,
            "path": path,
            "split": split_of[session],
            "task": summary[session]["task"],
            "instruction": instructions.get(session, m["instruction"]),
            "offset": offset,
            "num_rows": n,
            "end_row": end_row,
            "h5_bytes": size,
            "h5_mtime_ns": mtime,
        })
        offset += n
    joint_names = [name for key in MOBILE.part_keys for name in D01.part(key).joint_names]
    np.save(out / "states.npy", states)
    np.save(out / "actions.npy", actions)
    index = {
        "schema": SCHEMA,
        "source_manifest": str(manifest_path),
        "source_manifest_sha256": _sha256(manifest_path),
        "data_root": root,
        "track": MOBILE.track,
        "joint_names": joint_names,
        "action_mode": "absolute_joint_targets",
        "reader": "sharpa_policy_protocol.dataset.EpisodeReader",
        "rows": int(len(states)),
        "states_sha256": _sha256(out / "states.npy"),
        "actions_sha256": _sha256(out / "actions.npy"),
        "episodes": episodes,
    }
    # index.json last: its presence marks a complete freeze.
    (out / "index.json").write_text(json.dumps(index, indent=1))
    tasks = sorted({e["task"] for e in episodes})
    report = {
        "episodes": len(episodes),
        "rows": int(len(states)),
        "tasks": len(tasks),
        "kept_rows": int(sum(e["end_row"] for e in episodes)),
        "splits": {k: sum(e["split"] == k for e in episodes) for k in ("train", "val")},
    }
    print(json.dumps(report), flush=True)
    return report


def frozen(out: Path, manifest_path: Path) -> bool:
    """True when ``out`` holds a complete freeze of this manifest."""
    index = Path(out) / "index.json"
    if not index.is_file():
        return False
    meta = json.loads(index.read_text())
    return meta.get("schema") == SCHEMA and meta.get("source_manifest_sha256") == _sha256(Path(manifest_path))


def build_text_cache(run_dir: Path, track: str) -> None:
    """Encode, finalize and verify the UMT5 cache of the split's prompts with TouchWAM's own builder (one GPU)."""
    out = run_paths(run_dir)["text_cache_dir"]
    builder = load_script("scripts/precompute/build_text_cache.py")
    # The builder composes from TouchWAM's configs/ only; give it the D01 config on top of them.
    builder.compose_cfg = lambda name, overrides: compose(name, list(overrides))
    overrides = ["--", *[o for o in dataloader_overrides(run_dir) if not o.startswith("dataloader.text_cache_dir=")]]
    argv = sys.argv
    try:
        try:
            sys.argv = [builder.__file__, "verify", "--out", str(out)]
            builder.main()
            print(f"text cache {out} already verified", flush=True)
            return
        except (SystemExit, Exception) as error:  # noqa: BLE001 - a missing or partial cache is rebuilt below
            if isinstance(error, SystemExit) and error.code in (0, None):
                return
        for command in (["encode", "--shard", "0"], ["finalize"]):
            sys.argv = [
                builder.__file__,
                command[0],
                "--out",
                str(out),
                *command[1:],
                "--num-shards",
                "1",
                "--config-name",
                track,
                *overrides,
            ]
            builder.main()
        sys.argv = [builder.__file__, "verify", "--out", str(out)]
        builder.main()
    finally:
        sys.argv = argv


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data_root", type=Path, default=None, help="Relocate the manifest's session root")
    parser.add_argument("--run_dir", type=Path, required=True)
    parser.add_argument("--pretrained", type=Path, required=True, help="TouchWAM-Pretrain directory")
    parser.add_argument("--track", default="mobile_tactile")
    parser.add_argument(
        "--summary",
        type=Path,
        default=None,
        help="resim_summary.json with each session's task id (default: in the dataset directory)",
    )
    parser.add_argument("--workers", type=int, default=48)
    parser.add_argument("--max_windows", type=int, default=400_000, help="windows sampled for the relative statistics")
    parser.add_argument("--skip_text_cache", action="store_true", help="CPU-only parts (no GPU on this machine)")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    set_runtime_env(args.pretrained)
    from sharpa_policy_zoo.touchwam.data import PreparedStore, write_stats  # registers the dataset with TouchWAM

    paths = run_paths(args.run_dir)
    if frozen(paths["prepared_dir"], args.manifest):
        print(f"{paths['prepared_dir']} already holds this manifest's sessions", flush=True)
    else:
        freeze(args.manifest, paths["prepared_dir"], args.data_root, args.summary, args.workers)
    digest = PreparedStore(paths["prepared_dir"]).digest
    stats = paths["stats_path"]
    if stats.is_file() and json.loads(stats.read_text())["fit"]["prepared_index_sha256"] == digest:
        print(f"{stats} already fitted", flush=True)
    else:
        fit = write_stats(paths["prepared_dir"], stats, max_windows=args.max_windows)["fit"]
        print(json.dumps(fit, indent=1), flush=True)
    if not args.skip_text_cache:
        build_text_cache(args.run_dir, args.track)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
