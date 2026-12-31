# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Numeric D01 windows and train-only normalization, independent of Torch."""

from __future__ import annotations

import json
import numpy as np
from bisect import bisect_right
from pathlib import Path

from .manifest import load_manifest
from .recordings import Episode
from .spec import DEFAULT_PROMPT, DIM, action_mode, dim_for_track, encode_actions


class Moments:
    def __init__(self, dim=DIM):
        self.dim = dim
        self.count = 0
        self.mean = np.zeros(dim, np.float64)
        self.m2 = np.zeros(dim, np.float64)

    def update(self, data):
        data = np.asarray(data, np.float64).reshape(-1, self.dim)
        if not len(data) or not np.isfinite(data).all():
            raise ValueError("Statistics require nonempty finite values")
        count = len(data)
        mean = data.mean(0)
        m2 = ((data - mean) ** 2).sum(0)
        delta = mean - self.mean
        total = self.count + count
        self.m2 += m2 + delta * delta * self.count * count / total
        self.mean += delta * count / total
        self.count = total

    def payload(self):
        if not self.count:
            raise ValueError("No training samples for statistics")
        return {
            "count": self.count,
            "mean": self.mean.tolist(),
            "std": np.sqrt(self.m2 / self.count).tolist(),
        }


def compute_stats(manifest_path, *, horizon=32, full_chunks_only=False, data_root=None, track="core"):
    manifest = load_manifest(manifest_path, data_root)
    dim = dim_for_track(track)
    states, actions = Moments(dim), Moments(dim)
    for record in manifest["train"]:
        with Episode(Path(manifest["root"]) / record["path"], track=track, end_row=record.get("end_row")) as episode:
            for row in episode.sample_rows(horizon, full_chunks_only):
                target, is_pad = episode.action_chunk(row, horizon)
                states.update(episode.states[row])
                actions.update(encode_actions(target, episode.states[row], track)[~is_pad])
    return {
        "version": 1,
        "track": track,
        "manifest_sha256": manifest["content_sha256"],
        "train_original_ids": sorted({r["recording_id"] for r in manifest["train"]}),
        "horizon": horizon,
        "full_chunks_only": full_chunks_only,
        "action_mode": action_mode(track),
        "std_reg": 1e-8,
        "state": states.payload(),
        "action": actions.payload(),
    }


class Normalization:
    def __init__(self, payload):
        self.payload = payload
        self.track = payload.get("track", "core")
        self.dim = dim_for_track(self.track)
        self.mean, self.scale = {}, {}
        if payload.get("action_mode") != action_mode(self.track) or payload.get("std_reg") != 1e-8:
            raise ValueError("Unknown action/normalization semantics")
        for key in ("action", "state"):
            self.mean[key] = np.asarray(payload[key]["mean"], np.float64)
            std = np.asarray(payload[key]["std"], np.float64)
            if self.mean[key].shape != (self.dim,) or std.shape != (self.dim,) or (std < 0).any():
                raise ValueError("Invalid normalization dimensions")
            if not np.isfinite(self.mean[key]).all() or not np.isfinite(std).all():
                raise ValueError("Non-finite normalization statistics")
            self.scale[key] = std + payload["std_reg"]

    def forward(self, key, values):
        return ((np.asarray(values) - self.mean[key]) / self.scale[key]).astype(np.float32)

    def backward(self, key, values):
        return (np.asarray(values) * self.scale[key] + self.mean[key]).astype(np.float32)


class NumericDataset:
    def __init__(
        self,
        manifest_path,
        split,
        stats_path=None,
        *,
        data_root=None,
        horizon=32,
        video_stride=4,
        full_chunks_only=False,
        track="core",
    ):
        if split not in ("train", "val"):
            raise ValueError("split must be train or val")
        if horizon <= 0 or video_stride <= 0 or horizon % video_stride or (horizon // video_stride) % 4:
            raise ValueError("Video cadence must satisfy (T-1) % 4 == 0")
        self.manifest = load_manifest(manifest_path, data_root)
        self.track = track
        self.dim = dim_for_track(track)
        self.records = self.manifest[split]
        self.horizon = horizon
        self.video_stride = video_stride
        self.full_chunks_only = full_chunks_only
        self.episodes = []
        self._ends = []
        try:
            for record in self.records:
                episode = Episode(
                    Path(self.manifest["root"]) / record["path"], track=track, end_row=record.get("end_row")
                )
                self.episodes.append(episode)
                count = len(episode.sample_rows(horizon, full_chunks_only))
                self._ends.append((self._ends[-1] if self._ends else 0) + count)
            if not self._ends or not self._ends[-1]:
                raise ValueError(f"No usable windows in {split}")
        except Exception:
            self.close()
            raise
        self.normalization = None
        if stats_path is not None:
            payload = json.loads(Path(stats_path).read_text())
            if payload.get("manifest_sha256") != self.manifest["content_sha256"]:
                raise ValueError("Statistics were fitted to another manifest")
            expected = sorted({r["recording_id"] for r in self.manifest["train"]})
            if payload.get("train_original_ids") != expected:
                raise ValueError("Statistics training IDs do not match the manifest")
            if payload.get("horizon") != horizon or payload.get("full_chunks_only") != full_chunks_only:
                raise ValueError("Statistics were fitted with another window policy")
            self.normalization = Normalization(payload)
            if self.normalization.track != track:
                raise ValueError("Statistics track differs from dataset track")

    def __len__(self):
        return self._ends[-1]

    def close(self):
        for episode in self.episodes:
            episode.close()

    def window(self, index):
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        episode_index = bisect_right(self._ends, index)
        row = index - (self._ends[episode_index - 1] if episode_index else 0)
        episode = self.episodes[episode_index]
        record = self.records[episode_index]
        absolute, is_pad = episode.action_chunk(row, self.horizon)
        anchor = episode.states[row].copy()
        action = encode_actions(absolute, anchor, self.track)
        proprio = np.repeat(anchor[None], self.horizon, axis=0)
        if self.normalization is not None:
            action = self.normalization.forward("action", action)
            proprio = self.normalization.forward("state", proprio)
        requested_images = row + np.arange(0, self.horizon + 1, self.video_stride)
        return {
            "action": action,
            "proprio": proprio,
            "prompt": DEFAULT_PROMPT.format(task=record["instruction"]),
            "action_is_pad": is_pad,
            "image_is_pad": requested_images >= episode.num_rows,
            "proprio_is_pad": np.zeros(self.horizon, bool),
            "image_rows": np.minimum(requested_images, episode.num_rows - 1),
            "anchor": anchor,
            "episode_index": episode_index,
            "row": row,
        }

    def prompts(self):
        return sorted({DEFAULT_PROMPT.format(task=r["instruction"]) for r in self.records})
