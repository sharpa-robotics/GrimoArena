# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Convert the D01 recordings of a manifest split into FTP-1 zarr shards (FTP-1's data_processing "zarr contract").

    PYTHONPATH=. sharpa_policy_zoo/ftp1/.venv/bin/python -m sharpa_policy_zoo.ftp1.convert_dataset \
        --manifest manifest.json --data_root <dataset dir> --out <zarr dir> [--workers 48]

States and targets are read with ``sharpa_policy_protocol.EpisodeReader`` on the mobile track
(69-D: L arm 7, L hand 22, R arm 7, R hand 22, torso 5 + neck 3, base velocity 3), cut at the manifest's
``end_rows``, so FTP-1 trains on the rows every other D01 policy uses. Images and touch come from each session's H5.

One zarr per (task, shard) under ``--out``; the FTP-1 loader reads every ``*.zarr`` of a dataset directory as one
domain. ``--out`` also gets ``conversion.json`` (sources and settings) and ``dataset_config.json`` (the
``--dataset_config_path`` of training). Per episode row r:

- ``camera_ego_rgb`` head left eye (480x360), ``left/right_wrist_camera_rgb`` (480x480), each openpi resize_with_pad
  to 224x224 (the model resizes every view to 224 anyway, so storing 224 only saves disk and loader time) and
  Jpeg2k level 50. FTP-1 augments the head view (crop/rotate) and not the wrists.
- ``<side>_arm_joints`` (7) and ``<side>_hand_joints`` (22, native D01 = Sharpa Wave order) with
  ``<side>_hand_joints_idx`` = the FTP-1 paper's Table 7 FAAS slots; ``supplementary_joints`` = torso 5, neck 3,
  base velocity 3. These are the measured states s[r].
- ``<side>_arm_joints_action``, ``<side>_hand_joints_action``, ``supplementary_joints_action``: the commanded targets
  shifted by one row, ``target[r] = a[r + 1]`` (the last row repeats). With the D01 convention (state row i is
  measured after action row i) the chunk read from row t is a[t+1 .. t+32], the pairing of every other baseline.
  FTP-1 natively regresses future states; the D01 patch of ``dataset_zarr.py`` (setup_env.sh) reads these keys as
  action targets. With ``action_joint_rep=mix`` the arm and hand targets become a - s[t] and the supplementary
  block stays absolute.
- ``<side>_tactile_data_fingers`` [5, 224, 224] uint8, areas 0..4 = thumb..little fingertip (the loader adds 24 for
  the left hand), sensor ``SharpaWave``, type ``image``: the TacMap grayscale depth image
  (``simulation/trajectory/demo_0/{initial_physics,physics}/tactile/image``, 60x60, row-aligned by source_step)
  through ``tacmap_to_sharpa_gray.to_unit_map`` (x1.2, floor 0, exact 240 back-projection, INTER_AREA to 224).
  Fingertip force is not used (SharpaWave was pretrained on images only).
- ``sub_task_instruction`` = the session's instruction; ``timestamps`` = r / 30.
"""

from __future__ import annotations

import argparse
import h5py
import hashlib
import io
import json
import numpy as np
import shutil
import time
from multiprocessing import Pool
from pathlib import Path

from PIL import Image

from sharpa_policy_protocol.dataset import DatasetManifest, session_task
from sharpa_policy_protocol.spec import D01, MOBILE

DOMAIN = "d01_grimo24_kd20"
FPS = 30
SIZE = 224
# FTP-1 paper Table 7: native Sharpa Wave joint order -> FAAS slot (the D01 hand order is the same native order).
HAND_IDX = [1, 2, 3, 26, 4, 7, 6, 8, 9, 12, 11, 13, 14, 17, 16, 18, 19, 25, 22, 21, 23, 24]
D01_HAND = [
    "thumb_CMC_FE",
    "thumb_CMC_AA",
    "thumb_MCP_FE",
    "thumb_MCP_AA",
    "thumb_IP",
    "index_MCP_FE",
    "index_MCP_AA",
    "index_PIP",
    "index_DIP",
    "middle_MCP_FE",
    "middle_MCP_AA",
    "middle_PIP",
    "middle_DIP",
    "ring_MCP_FE",
    "ring_MCP_AA",
    "ring_PIP",
    "ring_DIP",
    "pinky_CMC",
    "pinky_MCP_FE",
    "pinky_MCP_AA",
    "pinky_PIP",
    "pinky_DIP",
]
SLICES = {
    "left_arm": slice(0, 7),
    "left_hand": slice(7, 29),
    "right_arm": slice(29, 36),
    "right_hand": slice(36, 58),
    "supp": slice(58, 69),
}
CAMERAS = {
    "camera_ego_rgb": ("binocular", 0, (480, 360)),
    "left_wrist_camera_rgb": ("wrist_left", None, (480, 480)),
    "right_wrist_camera_rgb": ("wrist_right", None, (480, 480)),
}
TACTILE_GAIN = 1.2


def check_joint_names() -> None:
    """The 69-D mobile order must be the one sliced above (fails loudly if the spec changes)."""
    names = [name for key in MOBILE.part_keys for name in D01.part(key).joint_names]
    for side in ("left", "right"):
        if names[SLICES[f"{side}_hand"]] != [f"{side}_{j}" for j in D01_HAND]:
            raise ValueError(f"{side} hand joint order {names[SLICES[f'{side}_hand']]}")
        if names[SLICES[f"{side}_arm"]] != [f"{side}_arm_joint_{i}" for i in range(1, 8)]:
            raise ValueError(f"{side} arm joint order")
    if names[SLICES["supp"]][-3:] != ["base_vx", "base_vy", "base_wz"]:
        raise ValueError("supplementary block must end with the base velocity")


def resize_with_pad(img: Image.Image, size: int = SIZE) -> np.ndarray:
    """openpi resize_with_pad (keep aspect, black pad, centred) on a PIL RGB image -> [size, size, 3] uint8."""
    w, h = img.size
    ratio = max(w / size, h / size)
    rw, rh = int(w / ratio), int(h / ratio)
    small = np.asarray(img.resize((rw, rh), Image.Resampling.BILINEAR))
    out = np.zeros((size, size, 3), np.uint8)
    top, left = (size - rh) // 2, (size - rw) // 2
    out[top : top + rh, left : left + rw] = small
    return out


def decode_camera(h: h5py.File, stream: str, half: int | None, native: tuple[int, int], row: int) -> Image.Image:
    """One camera frame, decoded as ``sharpa_policy_protocol.EpisodeReader`` does."""
    ends = h[f"observation/cameras/{stream}/len"]
    start = 0 if row == 0 else int(ends[row - 1])
    data = h[f"observation/cameras/{stream}/data"][start : int(ends[row])]
    img = Image.open(io.BytesIO(data.tobytes())).convert("RGB")
    if half is not None:
        w = img.width // 2
        img = img.crop((half * w, 0, (half + 1) * w, img.height))
    if stream == "binocular" and img.size == (640, 480):
        img = img.resize(native, Image.Resampling.BILINEAR)
    if img.size != native:
        raise ValueError(f"{stream} decoded to {img.size}")
    return img


def tactile_block(h: h5py.File, n: int) -> np.ndarray:
    """Recording rows 0 .. n-1 of the gray maps [n, 10, 60, 60] (row 0 = initial_physics)."""
    g = h["simulation/trajectory/demo_0"]
    out = np.concatenate([g["initial_physics/tactile/image"][0:1], g["physics/tactile/image"][0 : n - 1]])
    if out.shape != (n, 10, 60, 60) or out.dtype != np.uint8:
        raise ValueError(f"tactile block {out.shape} {out.dtype}")
    return out


def tactile_maps(tac: np.ndarray) -> np.ndarray:
    from sharpa_policy_zoo.ftp1.tacmap_to_sharpa_gray import to_unit_map

    return np.round(to_unit_map(tac, SIZE, gain=TACTILE_GAIN) * 255).astype(np.uint8)


def episode_arrays(ep: dict, manifest: DatasetManifest) -> dict[str, np.ndarray]:
    reader = manifest.reader(ep["session"], MOBILE)
    end = reader.num_rows  # the manifest's end_row
    s = np.asarray(reader.states, np.float32)
    a = np.asarray(reader.actions, np.float32)[np.minimum(np.arange(end) + 1, end - 1)]  # target[r] = a[r + 1]
    out = {"timestamps": np.arange(end, dtype=np.float64) / FPS}
    with h5py.File(reader.path, "r") as h:
        cam_ss = h["observation/cameras/binocular/source_step"][:end].astype(np.int64)
        g = h["simulation/trajectory/demo_0"]
        tac_ss = np.r_[g["initial_physics/source_step"][:, 0], g["physics/source_step"][: end - 1, 0]].astype(np.int64)
        if not np.array_equal(cam_ss, tac_ss[:end]):
            raise ValueError(f"{ep['session']}: tactile rows do not match camera source_step")
        for key, (stream, half, native) in CAMERAS.items():
            out[key] = np.stack([resize_with_pad(decode_camera(h, stream, half, native, r)) for r in range(end)])
        tac = tactile_block(h, end)  # [end, 10, 60, 60]: left thumb..pinky, right thumb..pinky
    maps = tactile_maps(tac)  # [end, 10, 224, 224] uint8
    for side, sl in (("left", slice(0, 5)), ("right", slice(5, 10))):
        out[f"{side}_arm_joints"] = s[:, SLICES[f"{side}_arm"]]
        out[f"{side}_hand_joints"] = s[:, SLICES[f"{side}_hand"]]
        out[f"{side}_hand_joints_idx"] = np.tile(np.asarray(HAND_IDX, np.int32), (end, 1))
        out[f"{side}_arm_joints_action"] = a[:, SLICES[f"{side}_arm"]]
        out[f"{side}_hand_joints_action"] = a[:, SLICES[f"{side}_hand"]]
        out[f"{side}_tactile_data_fingers"] = maps[:, sl]
        out[f"{side}_tactile_area_fingers"] = np.tile(np.arange(5, dtype=np.int64), (end, 1))
        out[f"{side}_tactile_sensor_fingers"] = np.array(["SharpaWave"] * end)
        out[f"{side}_tactile_type_fingers"] = np.array(["image"] * end)
    out["supplementary_joints"] = s[:, SLICES["supp"]]
    out["supplementary_joints_action"] = a[:, SLICES["supp"]]
    out["sub_task_instruction"] = np.array([ep["instruction"]] * end)
    return out


def compressors(codec: str):
    if codec == "disk":
        return "disk", None
    from openpi.imagecodecs_numcodecs import Jpeg2k, register_codecs

    register_codecs(verbose=False)
    img = Jpeg2k(level=50)
    chunks = {k: (1, SIZE, SIZE, 3) for k in CAMERAS}
    for side in ("left", "right"):
        chunks[f"{side}_tactile_data_fingers"] = (1, 5, SIZE, SIZE)
    return {k: img for k in CAMERAS}, chunks


def write_shard(job) -> tuple[str, int, float]:
    name, eps, manifest_path, data_root, out_dir, codec = job
    from openpi.replay_buffer import ReplayBuffer

    path = Path(out_dir) / f"{name}.zarr"
    done = path.with_suffix(".done")
    if done.exists():
        return name, 0, 0.0
    if path.exists():
        shutil.rmtree(path)
    manifest = DatasetManifest.load(manifest_path, root=data_root)
    cameras, chunks = compressors(codec)
    rb = ReplayBuffer.create_from_path(str(path), mode="a")
    t0, rows = time.time(), 0
    for ep in eps:
        data = episode_arrays(ep, manifest)
        if cameras == "disk":
            rb.add_episode(data, compressors="disk")
        else:
            rb.add_episode(data, chunks=chunks, compressors={k: cameras.get(k, "disk") for k in data})
        rows += len(data["timestamps"])
    done.write_text(json.dumps({"episodes": [e["session"] for e in eps], "rows": rows}))
    return name, rows, time.time() - t0


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data_root", type=Path, help="session directories (default: the manifest's root)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split", default="train", choices=["train", "val"])
    parser.add_argument("--domain", default=DOMAIN, help="FTP-1 dataset (normalization domain) name")
    parser.add_argument("--tasks", nargs="*", help="only these task ids, e.g. for a smoke test")
    parser.add_argument("--max_episodes_per_task", type=int)
    parser.add_argument("--episodes_per_shard", type=int, default=20)
    parser.add_argument(
        "--codec",
        choices=["jpeg2k", "disk"],
        default="jpeg2k",
        help="cameras: Jpeg2k level 50 (FTP-1's default) or lossless blosc ('disk')",
    )
    parser.add_argument("--workers", type=int, default=48)
    args = parser.parse_args(argv)

    check_joint_names()
    manifest = DatasetManifest.load(args.manifest, root=args.data_root)
    by_task: dict[str, list[dict]] = {}
    for session in getattr(manifest, args.split):
        task = session_task(manifest.root / session)
        if task is None:
            raise ValueError(f"{session}: meta.json has no task id")
        if args.tasks and task not in args.tasks:
            continue
        by_task.setdefault(task, []).append({"session": session, "instruction": manifest.instruction_for(session)})
    jobs = []
    for task, eps in sorted(by_task.items()):
        eps = eps[: args.max_episodes_per_task] if args.max_episodes_per_task else eps
        by_task[task] = eps
        for i in range(0, len(eps), args.episodes_per_shard):
            jobs.append((
                f"{task}_part{i // args.episodes_per_shard:02d}",
                eps[i : i + args.episodes_per_shard],
                str(args.manifest),
                str(manifest.root),
                str(args.out),
                args.codec,
            ))
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    info = {
        "schema": "d01_ftp1_zarr_v1",
        "manifest": str(args.manifest.resolve()),
        "manifest_sha256": sha256(args.manifest),
        "data_root": str(manifest.root),
        "split": args.split,
        "track": MOBILE.track,
        "codec": args.codec,
        "reader": "sharpa_policy_protocol.dataset.EpisodeReader",
        "tactile": {
            "source": "simulation/trajectory/demo_0/*/tactile/image",
            "gain": TACTILE_GAIN,
            "floor": 0,
            "resize": "exact 240 back-projection + INTER_AREA 224",
            "sensor": "SharpaWave",
            "areas": [0, 1, 2, 3, 4],
        },
        "hand_joints_idx": HAND_IDX,
        "action_keys": "target[r] = a[r+1]",
        "fps": FPS,
        "shards": {job[0]: [e["session"] for e in job[1]] for job in jobs},
    }
    (out / "conversion.json").write_text(json.dumps(info, indent=1))
    dataset_config = {
        "datasets": [{"name": args.domain, "path": str(out), "use_trajectory_ratio": 1.0, "enabled": True}],
        "default_use_trajectory_ratio": 1.0,
        "description": f"D01 {args.manifest.name} {args.split} split, end_rows trimmed",
    }
    (out / "dataset_config.json").write_text(json.dumps(dataset_config, indent=1))
    print(f"{sum(len(v) for v in by_task.values())} episodes, {len(jobs)} shards -> {out}", flush=True)
    total = 0
    with Pool(max(1, min(args.workers, len(jobs)))) as pool:
        for name, rows, dt in pool.imap_unordered(write_shard, jobs):
            total += rows
            print(f"{name}: {rows} rows in {dt:.0f} s (total {total})", flush=True)
    rows = sum(json.loads((out / f"{job[0]}.done").read_text())["rows"] for job in jobs)
    info["rows"] = rows
    (out / "conversion.json").write_text(json.dumps(info, indent=1))
    print(f"CONVERT_DONE {rows} rows", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
