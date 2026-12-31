# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Fit InternW0-delta z-score statistics on the training sessions of a D01 source identity."""

from __future__ import annotations

import argparse
import json
import numpy as np
import os
from pathlib import Path

from sharpa_policy_protocol.spec import D01
from sharpa_policy_zoo.internw0_delta.contract import CONTRACT_VERSION, GEOMETRY, encode_actions, policy_interface
from sharpa_policy_zoo.internw0_delta.source import load_source_identity

QUANTILE_SAMPLE = 1_000_000
"""Vectors per field kept for the 1st/99th percentiles; z-score itself uses exact mean and std."""


class _Moments:
    def __init__(self, dim: int, seed: int, expected: int):
        self.keep_probability = min(1.0, QUANTILE_SAMPLE / max(1, expected))
        self.count = 0
        self.total = np.zeros(dim, np.float64)
        self.squares = np.zeros(dim, np.float64)
        self.minimum = np.full(dim, np.inf)
        self.maximum = np.full(dim, -np.inf)
        self.sample = []
        self.rng = np.random.default_rng(seed)

    def add(self, values: np.ndarray) -> None:
        values = np.asarray(values, np.float64)
        if not len(values):
            return
        self.count += len(values)
        self.total += values.sum(0)
        self.squares += np.square(values).sum(0)
        self.minimum = np.minimum(self.minimum, values.min(0))
        self.maximum = np.maximum(self.maximum, values.max(0))
        # Seeded Bernoulli thinning with one rate for all sessions keeps an unbiased subset for the quantiles.
        keep = self.rng.random(len(values)) < self.keep_probability
        self.sample.append(values[keep].astype(np.float32))

    def result(self) -> dict:
        assert self.count, "No values"
        mean = self.total / self.count
        std = np.sqrt(np.maximum(self.squares / self.count - np.square(mean), 0.0))
        sample = np.concatenate(self.sample)
        return {
            "global_mean": mean.tolist(),
            "global_std": std.tolist(),
            "global_min": self.minimum.tolist(),
            "global_max": self.maximum.tolist(),
            "global_q01": np.quantile(sample, 0.01, axis=0).tolist(),
            "global_q99": np.quantile(sample, 0.99, axis=0).tolist(),
        }


def fit_statistics(source_dir: Path, horizon: int = GEOMETRY.action_horizon, seed: int = 0) -> dict:
    """Return upstream-format statistics over every training window, plus D01 provenance under ``d01``.

    State statistics cover each observation row that has a future action. Action statistics cover every
    non-padded target in each window, encoded with that window's own measured-state anchor.
    """
    info, manifest, records = load_source_identity(Path(source_dir))
    track, mode = info["track"], info["action_mode"]
    interface = policy_interface(track)
    sessions = [r["session"] for r in records if r["split"] == "train"]
    assert sessions, "No training sessions"
    dim = interface.dim(D01)
    rows = sum(r["num_rows"] - 1 for r in records if r["split"] == "train")
    states, actions = _Moments(dim, seed, rows), _Moments(dim, seed + 1, rows * horizon)
    windows = 0
    for session in sessions:
        reader = manifest.reader(session, interface=interface)
        rows = np.arange(reader.num_samples)
        states.add(reader.states[rows])
        targets = rows[:, None] + 1 + np.arange(horizon)[None]
        valid = targets < reader.num_rows
        chunk = reader.actions[np.minimum(targets, reader.num_rows - 1)]
        encoded = encode_actions(chunk, reader.states[rows][:, None], track, mode)
        actions.add(encoded[valid])
        windows += len(rows)
        reader.close()
    state_stats, action_stats = states.result(), actions.result()
    std = np.asarray(action_stats["global_std"])
    return {
        "state": {"default": state_stats},
        "action": {"default": action_stats},
        "num_episodes": len(sessions),
        "num_transition": windows,
        "d01": {
            "version": CONTRACT_VERSION,
            "split": "train",
            "track": track,
            "action_mode": mode,
            "manifest_signature": info["manifest_signature"],
            "train_sessions": len(sessions),
            "windows": windows,
            "action_targets": actions.count,
            "horizon": horizon,
            "near_constant_action_dims": np.flatnonzero(std < 1e-6).tolist(),
            "near_constant_state_dims": np.flatnonzero(np.asarray(state_stats["global_std"]) < 1e-6).tolist(),
        },
    }


def write_statistics(source_dir: Path, out: Path) -> dict:
    stats = fit_statistics(source_dir)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(stats, indent=1) + "\n")
    os.replace(tmp, out)
    return stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Source identity directory from prepare")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    stats = write_statistics(args.source, args.out)
    print(json.dumps(stats["d01"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
