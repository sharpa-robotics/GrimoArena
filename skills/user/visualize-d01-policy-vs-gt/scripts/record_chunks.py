# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Replay one recorded D01 episode through a running PolicyServer and save the executed chunks with the GT targets.

Rows are fed as the environment would: ``update_obs`` every row and ``get_action`` whenever the previous chunk is
used up, so the chunk length is the server's executed horizon. Observations come from the recording, not from the
policy's own actions. The output .npz is the input of build_rrd.py.
"""

from __future__ import annotations

import argparse
import h5py
import json
import numpy as np
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))

from sharpa_policy_protocol.client import PolicyClient  # noqa: E402
from sharpa_policy_protocol.dataset import DatasetManifest, EpisodeReader, episode_file, session_meta  # noqa: E402
from sharpa_policy_protocol.frames import action_matrix_from_frames  # noqa: E402
from sharpa_policy_protocol.spec import D01, interface_for_track  # noqa: E402


def find_session(manifest: DatasetManifest, task: str, pick: int) -> tuple[str, str]:
    """Return the ``pick``-th session of ``task`` in the manifest (train first, then val) and its split."""
    seen = 0
    for split in ("train", "val"):
        for session in getattr(manifest, split):
            if (session_meta(manifest.root / session).get("task") or {}).get("id") == task:
                if seen == pick:
                    return session, split
                seen += 1
    raise SystemExit(f"{task} has only {seen} sessions in the manifest")


def recorded_motion(session_dir: Path, num_rows: int) -> dict:
    """Full recorded joint positions and root poses per row; empty when the session holds no simulation trajectory.

    A collected session keeps them in trace.hdf5, an exported one in its recording.hdf5.
    """
    if (session_dir / "trace.hdf5").is_file():
        path, snapshot, demo = session_dir / "trace.hdf5", "capture/snapshot_json", "data/demo_0"
    elif (session_dir / "recording.hdf5").is_file():
        path, snapshot, demo = (
            session_dir / "recording.hdf5",
            "simulation/snapshot_json",
            "simulation/trajectory/demo_0",
        )
    else:
        return {}
    with h5py.File(path, "r") as f:
        if demo not in f:
            return {}
        names = json.loads(f[snapshot][()])["joint_names"]
        robot = demo + "/{}/articulation/robot/{}"
        q = np.concatenate(
            [f[robot.format("initial_state", "joint_position")][:], f[robot.format("states", "joint_position")][:]]
        )
        root = np.concatenate(
            [f[robot.format("initial_state", "root_pose")][:], f[robot.format("states", "root_pose")][:]]
        )
    assert len(q) >= num_rows, f"{path} has {len(q)} rows, the episode {num_rows}"
    return {
        "trace_joint_names": np.array(names),
        "trace_q": q[:num_rows].astype(np.float32),
        "trace_root": root[:num_rows].astype(np.float64),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--run_dir",
        type=Path,
        default=None,
        help="Run directory (runs/<policy>/<run_id>); gives the default manifest and the track",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Dataset manifest; default <run_dir>/train/manifest.json, else <run_dir>/manifest.json",
    )
    parser.add_argument("--data_root", type=Path, default=None, help="Override the manifest's session root")
    parser.add_argument("--task", default=None, help="Pick a session of this task, e.g. T04")
    parser.add_argument("--pick", type=int, default=0, help="Index among the task's sessions")
    parser.add_argument("--session", default=None, help="Session name in the manifest")
    parser.add_argument("--episode_dir", type=Path, default=None, help="Any recorded session directory instead")
    parser.add_argument("--instruction", default=None, help="Instruction for --episode_dir sessions")
    parser.add_argument("--track", default=None, help="Interface track; default from <run_dir>/run.json")
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    run = json.loads((args.run_dir / "run.json").read_text()) if args.run_dir else {}
    track = args.track or run.get("track")
    assert track, "Give --track or --run_dir"
    interface = interface_for_track(track)
    split = "dir"
    if args.episode_dir:
        session_dir = args.episode_dir.resolve()
        session = session_dir.name
        reader = EpisodeReader(episode_file(session_dir), interface=interface)
        assert args.instruction, "--episode_dir needs --instruction"
        instruction = args.instruction
    else:
        manifest_path = args.manifest
        if manifest_path is None:
            assert args.run_dir, "Give --manifest or --run_dir"
            manifest_path = args.run_dir / "train" / "manifest.json"
            if not manifest_path.is_file():
                # sharpa_bench.launch keeps a copy for the policies that save none of their own.
                manifest_path = args.run_dir / "manifest.json"
        manifest = DatasetManifest.load(manifest_path, root=args.data_root)
        if args.session:
            session = args.session
            split = "train" if session in manifest.train else "val" if session in manifest.val else "unlisted"
        else:
            assert args.task, "Give --session, --task or --episode_dir"
            session, split = find_session(manifest, args.task, args.pick)
        session_dir = manifest.root / session
        reader = manifest.reader(session, interface)
        instruction = manifest.instruction_for(session)
    task = (session_meta(session_dir).get("task") or {}).get("id", "")
    print(f"{task} {session} ({split}): {reader.num_rows} rows", flush=True)

    client = PolicyClient(args.host, args.port)
    info = client.hello(D01.name, interface.track, num_envs=1, control_hz=D01.control_hz)
    tactile_inputs = tuple(info.get("tactile_inputs", ("force",)))
    client.reset([0])
    executed, starts, heads, queue = [], [], [], []
    started = time.monotonic()
    for row in range(reader.num_samples):
        client.update_obs([reader.obs_frame(row, instruction, tactile_inputs=tactile_inputs)])
        if not queue:
            queue = list(client.get_action([0])[0])
            starts.append(row)
            heads.append(reader.image(interface.camera_keys[0], row)[::2, ::2])
            if len(starts) % 10 == 1:
                print(f"chunk {len(starts)} at row {row}, {time.monotonic() - started:.0f} s", flush=True)
        executed.append(action_matrix_from_frames([queue.pop(0)], interface, D01)[0])
    client.close()

    parts = interface.split(np.arange(interface.dim(D01)), D01)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        task=task,
        session=session,
        split=split,
        instruction=instruction,
        track=track,
        policy=info["policy_name"],
        policy_version=info["policy_version"],
        starts=np.array(starts),
        executed=np.stack(executed).astype(np.float32),
        actions=reader.actions.astype(np.float32),
        states=reader.states.astype(np.float32),
        heads=np.stack(heads),
        part_names=np.array(list(parts)),
        part_starts=np.array([int(v[0]) for v in parts.values()]),
        part_lens=np.array([len(v) for v in parts.values()]),
        **recorded_motion(session_dir, reader.num_rows),
    )
    error = np.abs(np.stack(executed) - reader.actions[1:]).mean()
    print(f"saved {args.out}: {len(starts)} chunks, MAE {error:.4f} over {len(executed)} rows", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
