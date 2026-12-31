# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Write the training sessions of a D01 manifest as a GR00T LeRobot v2.1 dataset and compute its statistics.

Frame ``t`` holds the observation of H5 row ``t`` and, as its action, the joint target of row ``t + 1``, so the
GR00T action chunk at ``t`` covers the same targets as the pi0 chunk. On mobile tracks the measured base velocity
follows the joints in the state and the commanded base velocity follows them in the action. The last row has no
following action and is dropped. Images are padded and resized to ``IMAGE_SIZE`` and re-encoded as H.264 videos
at the control rate. On tactile tracks, tactile values are clipped with the raw statistics in ``meta/tactile_norm.json``, which
also replace the tactile mean and std in ``meta/stats.json``; the policy server clips with the same file. On
mobile tracks, the base velocity quantile ranges in ``meta/stats.json`` are widened to the recorded extremes.
"""

from __future__ import annotations

import argparse
import json
import numpy as np
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from sharpa_policy_protocol.dataset import DatasetManifest, EpisodeReader
from sharpa_policy_protocol.spec import D01, TRACKS, interface_for_track
from sharpa_policy_zoo.gr00t_n17.modality import (
    IMAGE_SIZE,
    TACTILE_KEY,
    TACTILE_NORM_FILE,
    action_layout,
    camera_image,
    clip_tactile,
    modality_json,
    state_layout,
    tactile_norm,
    velocity_keys,
    video_key,
)

CHUNKS_SIZE = 1000
DATA_PATH = "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
VIDEO_PATH = "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"


def model_state(reader: EpisodeReader, rows: np.ndarray, norm: dict | None) -> np.ndarray:
    """Return the part state at ``rows``, followed by the tactile vector clipped with ``norm`` if recorded."""
    if reader.tactile is None:
        return reader.states[rows]
    return np.concatenate([reader.states[rows], clip_tactile(reader.tactile[rows], norm)], axis=-1)


def encode_video(frames: list[np.ndarray], path: Path, fps: float, crf: int) -> None:
    """Encode RGB frames of equal size as an H.264 yuv420p MP4 with one keyframe per second."""
    height, width, _ = frames[0].shape
    path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "ffmpeg", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(crf), "-g", str(round(fps)), str(path),
    ]  # fmt: skip
    subprocess.run(command, input=b"".join(frame.tobytes() for frame in frames), check=True)


def write_episode(
    out: Path,
    episode_index: int,
    first_index: int,
    h5_path: Path,
    track: str,
    task_index: int,
    norm: dict | None,
    crf: int,
    end_row: int | None = None,
) -> int:
    """Write one episode's parquet file and camera videos, cut at ``end_row``; return its number of frames."""
    reader = EpisodeReader(h5_path, interface=interface_for_track(track), end_row=end_row)
    fps = D01.control_hz
    rows = np.arange(reader.num_samples)
    num_frames = len(rows)
    chunk = episode_index // CHUNKS_SIZE
    frame = pd.DataFrame({
        "observation.state": list(model_state(reader, rows, norm).astype(np.float32)),
        "action": list(reader.actions[rows + 1].astype(np.float32)),
        "timestamp": (rows / fps).astype(np.float32),
        "frame_index": rows.astype(np.int64),
        "episode_index": np.full(num_frames, episode_index, np.int64),
        "index": (first_index + rows).astype(np.int64),
        "task_index": np.full(num_frames, task_index, np.int64),
    })
    data_path = out / DATA_PATH.format(episode_chunk=chunk, episode_index=episode_index)
    data_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(data_path, index=False)
    for camera_key in reader.interface.camera_keys:
        frames = [camera_image(reader.image(camera_key, int(row))) for row in rows]
        path = out / VIDEO_PATH.format(
            episode_chunk=chunk, video_key=video_key(camera_key), episode_index=episode_index
        )
        encode_video(frames, path, fps, crf)
    reader.close()
    return num_frames


def info_json(track: str, lengths: list[int], num_tasks: int, crf: int) -> dict:
    """Return the LeRobot v2.1 ``meta/info.json`` of the converted dataset."""
    interface = interface_for_track(track)
    state_names = []
    for key in interface.part_keys:
        state_names += list(D01.part(key).joint_names)
    action_names = list(state_names)
    if interface.tactile_keys:
        for key in interface.tactile_keys:
            state_names += [f"{key}_{channel}" for channel in D01.tactile_sensor(key).channels]
    assert len(state_names) == max(end for _, end in state_layout(interface).values())
    assert len(action_names) == max(end for _, end in action_layout(interface).values())
    fps = D01.control_hz
    features = {
        "observation.state": {"dtype": "float32", "shape": [len(state_names)], "names": state_names},
        "action": {"dtype": "float32", "shape": [len(action_names)], "names": action_names},
    }
    height, width = IMAGE_SIZE
    for camera_key in interface.camera_keys:
        features[video_key(camera_key)] = {
            "dtype": "video",
            "shape": [height, width, 3],
            "names": ["height", "width", "channels"],
            "info": {
                "video.height": height,
                "video.width": width,
                "video.codec": "h264",
                "video.pix_fmt": "yuv420p",
                "video.is_depth_map": False,
                "video.fps": fps,
                "video.channels": 3,
                "video.crf": crf,
                "has_audio": False,
            },
        }
    for name, dtype in (("timestamp", "float32"), ("frame_index", "int64"), ("episode_index", "int64"),
                        ("index", "int64"), ("task_index", "int64")):  # fmt: skip
        features[name] = {"dtype": dtype, "shape": [1], "names": None}
    num_episodes = len(lengths)
    return {
        "codebase_version": "v2.1",
        "robot_type": D01.name,
        "total_episodes": num_episodes,
        "total_frames": sum(lengths),
        "total_tasks": num_tasks,
        "total_videos": num_episodes * len(interface.camera_keys),
        "total_chunks": (num_episodes - 1) // CHUNKS_SIZE + 1,
        "chunks_size": CHUNKS_SIZE,
        "fps": fps,
        "splits": {"train": f"0:{num_episodes}"},
        "data_path": DATA_PATH,
        "video_path": VIDEO_PATH,
        "features": features,
    }


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def convert(manifest: DatasetManifest, track: str, out: Path, crf: int, workers: int) -> None:
    """Convert the manifest's training sessions in order; episode ``i`` is ``manifest.train[i]``."""
    sessions = manifest.train
    instructions = [manifest.instruction_for(session) for session in sessions]
    tasks = sorted(set(instructions))
    num_rows = []
    tactile = []
    for session in sessions:
        reader = manifest.reader(session, interface_for_track(track))
        num_rows.append(reader.num_samples)
        if reader.tactile is not None:
            tactile.append(reader.tactile[: reader.num_samples])
    norm = tactile_norm(np.concatenate(tactile)) if tactile else None
    first_indices = np.concatenate([[0], np.cumsum(num_rows)[:-1]]).tolist()
    with ProcessPoolExecutor(workers) as pool:
        futures = [
            pool.submit(
                write_episode,
                out,
                i,
                first_indices[i],
                manifest.episode_path(session),
                track,
                tasks.index(instructions[i]),
                norm,
                crf,
                manifest.end_rows.get(session),
            )  # fmt: skip
            for i, session in enumerate(sessions)
        ]
        lengths = [future.result() for future in futures]
    assert lengths == num_rows, "Episode lengths changed during conversion"
    meta = out / "meta"
    meta.mkdir(parents=True, exist_ok=True)
    (meta / "info.json").write_text(json.dumps(info_json(track, lengths, len(tasks), crf), indent=2) + "\n")
    write_jsonl(meta / "tasks.jsonl", [{"task_index": i, "task": task} for i, task in enumerate(tasks)])
    write_jsonl(
        meta / "episodes.jsonl",
        [{"episode_index": i, "tasks": [instructions[i]], "length": length} for i, length in enumerate(lengths)],
    )
    (meta / "modality.json").write_text(json.dumps(modality_json(interface_for_track(track)), indent=2) + "\n")
    if norm is not None:
        (meta / TACTILE_NORM_FILE).write_text(json.dumps(norm) + "\n")
    source = {"manifest_root": str(manifest.root), "track": track, "sessions": sessions}
    (meta / "sharpa_source.json").write_text(json.dumps(source, indent=2) + "\n")
    print(f"Wrote {len(sessions)} episodes, {sum(lengths)} frames to {out}", flush=True)


def compute_stats(out: Path, track: str, gr00t_src: Path) -> None:
    """Run GR00T's statistics script, which writes ``meta/stats.json`` and ``meta/relative_stats.json``."""
    config = Path(__file__).with_name("configs") / f"d01_{track}.py"
    command = [
        sys.executable, str(gr00t_src / "gr00t/data/stats.py"), "--dataset-path", str(out.resolve()),
        "--embodiment-tag", "NEW_EMBODIMENT", "--modality-config-path", str(config),
    ]  # fmt: skip
    subprocess.run(command, check=True, cwd=gr00t_src)
    assert (out / "meta/stats.json").is_file() and (out / "meta/relative_stats.json").is_file()


def set_tactile_stats(out: Path, track: str) -> None:
    """Replace the tactile mean and std in ``meta/stats.json`` with the raw training statistics.

    GR00T computes them from the clipped values, whose spread is far smaller than the raw spread. Its cache
    fingerprints cover only the feature schema, so the replaced values are kept.
    """
    start, end = state_layout(interface_for_track(track))[TACTILE_KEY]
    norm = json.loads((out / "meta" / TACTILE_NORM_FILE).read_text())
    stats_path = out / "meta/stats.json"
    stats = json.loads(stats_path.read_text())
    for name in ("mean", "std"):
        stats["observation.state"][name][start:end] = norm[name]
    stats_path.write_text(json.dumps(stats, indent=4) + "\n")


def widen_velocity_stats(out: Path, track: str) -> None:
    """Widen the quantile range of each velocity dimension in ``meta/stats.json`` to its recorded minimum and maximum.

    Base commands are zero in most rows. GR00T clips quantile-normalized values to [-1, 1], so a direction used in
    fewer than 1% of the rows would be clipped away, and a base that rarely moves gets equal 1st and 99th
    percentiles, which GR00T maps to zero. Other dimensions keep their quantiles, as for pi0 and DM0.5.
    """
    interface = interface_for_track(track)
    stats_path = out / "meta/stats.json"
    stats = json.loads(stats_path.read_text())
    for feature, layout in (("observation.state", state_layout(interface)), ("action", action_layout(interface))):
        feature_stats = stats[feature]
        for key in velocity_keys(interface):
            start, end = layout[key]
            q01 = np.asarray(feature_stats["q01"][start:end])
            q99 = np.asarray(feature_stats["q99"][start:end])
            feature_stats["q01"][start:end] = np.minimum(q01, feature_stats["min"][start:end]).tolist()
            feature_stats["q99"][start:end] = np.maximum(q99, feature_stats["max"][start:end]).tolist()
    stats_path.write_text(json.dumps(stats, indent=4) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Convert D01 training sessions to a GR00T LeRobot dataset.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument(
        "--data_root", type=Path, default=None, help="Relocated session root; the manifest's by default"
    )
    parser.add_argument("--track", choices=tuple(TRACKS), required=True)
    parser.add_argument("--out", type=Path, required=True, help="New dataset directory")
    parser.add_argument("--gr00t_src", type=Path, required=True, help="Isaac-GR00T checkout used for statistics")
    parser.add_argument("--crf", type=int, default=18, help="H.264 quality; lower is closer to the recorded JPEGs")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args(argv)
    assert not args.out.exists(), f"{args.out} already exists"
    manifest = DatasetManifest.load(args.manifest, args.data_root)
    convert(manifest, args.track, args.out, args.crf, args.workers)
    compute_stats(args.out, args.track, args.gr00t_src.resolve())
    if interface_for_track(args.track).tactile_keys:
        set_tactile_stats(args.out, args.track)
    if velocity_keys(interface_for_track(args.track)):
        widen_velocity_stats(args.out, args.track)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
