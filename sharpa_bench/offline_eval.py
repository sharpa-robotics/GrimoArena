# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Offline evaluation of any PolicyServer: replay recorded ObsFrames and compare the executed targets.

Each validation episode is fed row by row exactly as the environment would: ``update_obs`` every step,
``get_action`` when the previous chunk is used up. The target executed after row ``t`` is compared with
the recorded target of row ``t + 1``. Because observations come from the recording rather than from the
policy's own actions, this measures imitation error without compounding drift.

It also reports ``inference_latency_s``, the time from sending one environment's observation to receiving its action
chunk, which projects/grimo/evaluation/inference_latency.yaml records for the closed-loop evaluation.
"""

from __future__ import annotations

import argparse
import json
import numpy as np
import time
from collections import deque
from pathlib import Path

from sharpa_policy_protocol.client import PolicyClient
from sharpa_policy_protocol.dataset import DatasetManifest, EpisodeReader
from sharpa_policy_protocol.frames import action_matrix_from_frames
from sharpa_policy_protocol.spec import EMBODIMENTS, interface_for_track

WARMUP_CALLS = 2
"""First chunk requests left out of the latency; they include compilation and cache allocation."""


def latency_summary(seconds: list[float]) -> dict | None:
    """Return the median, 90th percentile and count of the chunk request times after the warm-up calls."""
    timed = seconds[WARMUP_CALLS:]
    if not timed:
        return None
    return {"median": float(np.median(timed)), "p90": float(np.percentile(timed, 90)), "calls": len(timed)}


def evaluate_episode(
    client: PolicyClient,
    reader: EpisodeReader,
    instruction: str,
    max_rows: int | None,
    tactile_inputs: tuple[str, ...] = ("force",),
    request_seconds: list[float] | None = None,
) -> np.ndarray:
    """Return the absolute error of every executed target of one episode, shape ``(rows, dim)``.

    ``tactile_inputs`` are the fingertip inputs the policy declared in its hello reply. ``request_seconds`` receives
    the time of every chunk request, including sending the observation it is inferred from.
    """
    interface = reader.interface
    client.reset([0])
    queue: deque = deque()
    errors = []
    num_rows = reader.num_samples if max_rows is None else min(reader.num_samples, max_rows)
    for row in range(num_rows):
        frame = reader.obs_frame(row, instruction, tactile_inputs=tactile_inputs)
        start = time.perf_counter()
        client.update_obs([frame])
        if not queue:
            queue.extend(client.get_action([0])[0])
            if request_seconds is not None:
                request_seconds.append(time.perf_counter() - start)
        executed = action_matrix_from_frames([queue.popleft()], interface, reader.embodiment)[0]
        errors.append(np.abs(executed - reader.actions[row + 1]))
    return np.stack(errors)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data_root", type=Path, default=None)
    parser.add_argument("--split", choices=("train", "val"), default="val")
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--track", default="core")
    parser.add_argument("--max_episodes", type=int, default=None)
    parser.add_argument("--max_rows", type=int, default=None, help="Rows evaluated per episode")
    parser.add_argument("--out", type=Path, default=None, help="Write the metrics as JSON")
    parser.add_argument("--embodiment", choices=sorted(EMBODIMENTS), required=True)
    args = parser.parse_args(argv)
    embodiment = EMBODIMENTS[args.embodiment]

    manifest = DatasetManifest.load(args.manifest, root=args.data_root)
    interface = interface_for_track(args.track)
    sessions = getattr(manifest, args.split)[: args.max_episodes]
    assert sessions, f"The manifest has no {args.split} sessions"
    client = PolicyClient(args.host, args.port)
    info = client.hello(embodiment.name, interface.track, num_envs=1, control_hz=embodiment.control_hz)
    tactile_inputs = tuple(info.get("tactile_inputs", ("force",)))
    per_episode = {}
    all_errors = []
    request_seconds: list[float] = []
    for session in sessions:
        reader = manifest.reader(session, interface, embodiment)
        errors = evaluate_episode(
            client, reader, manifest.instruction_for(session), args.max_rows, tactile_inputs, request_seconds
        )
        per_episode[session] = float(errors.mean())
        all_errors.append(errors)
        print(f"{session}: MAE {errors.mean():.4f} rad over {len(errors)} rows", flush=True)
    client.close()

    errors = np.concatenate(all_errors)
    parts = interface.split(errors, embodiment)
    metrics = {
        "policy": info["policy_name"],
        "policy_version": info["policy_version"],
        "split": args.split,
        "num_episodes": len(sessions),
        "num_rows": len(errors),
        "inference_latency_s": latency_summary(request_seconds),
        "mae_rad": float(errors.mean()),
        "mae_rad_by_part": {key: float(value.mean()) for key, value in parts.items()},
        "mae_rad_by_episode": per_episode,
    }
    print(json.dumps({key: value for key, value in metrics.items() if key != "mae_rad_by_episode"}, indent=2))
    if args.out is not None:
        args.out.write_text(json.dumps(metrics, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
