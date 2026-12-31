# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Read normalized D01 training windows and frozen OpenWAM features from a completed cache."""

from __future__ import annotations

import hashlib
import json
import numpy as np
import torch
from bisect import bisect_right
from collections import OrderedDict
from pathlib import Path

from safetensors import safe_open

from sharpa_policy_protocol.dataset import DatasetManifest
from sharpa_policy_protocol.spec import D01
from sharpa_policy_zoo.openwam.contract import encode_actions
from sharpa_policy_zoo.openwam.data import DataConfig, joint_tensor, load_joint_ranges


class CachedOpenWAMDataset(torch.utils.data.Dataset):
    """Samples have no batch axis. PyTorch's default collate stacks them, including scalar seq_lens.

    Visual/text features stay in their cached dtype. Proprio and action are float32 in [-1, 1];
    masks are True at valid steps. session/start_row identify the source window.
    """

    def __init__(self, cache_dir: str | Path, split: str):
        if split not in ("train", "val"):
            raise ValueError(f"Unknown OpenWAM split: {split}")
        self.root = Path(cache_dir).resolve()
        marker = self.root / "COMPLETE.json"
        if not marker.is_file():
            raise ValueError(f"Incomplete OpenWAM cache: {self.root}")
        complete = json.loads(marker.read_text())
        contract_bytes = (self.root / "contract.json").read_bytes()
        if hashlib.sha256(contract_bytes).hexdigest() != complete["contract_sha256"]:
            raise ValueError(f"Cache contract hash mismatch: {self.root}")
        contract = json.loads(contract_bytes)
        if contract["data_config"]["track"] == "mobile":
            for name in ("normalization", "index"):
                if hashlib.sha256((self.root / f"{name}.json").read_bytes()).hexdigest() != complete.get(
                    f"{name}_sha256"
                ):
                    raise ValueError(f"Cache {name} hash mismatch: {self.root}")
        index = json.loads((self.root / "index.json").read_text())
        if not (complete["schema"] == contract["schema"] == index["schema"] == 1):
            raise ValueError(f"Unsupported OpenWAM cache schema in {self.root}")
        if any(contract[k] != index[k] for k in ("data_config", "seed", "smoke")):
            raise ValueError("OpenWAM index and contract disagree")
        self.config = DataConfig.from_payload(index["data_config"])
        manifest = DatasetManifest.load(self.root / "manifest.json")
        all_sessions = manifest.train + manifest.val
        if len(set(all_sessions)) != len(all_sessions):
            raise ValueError("Duplicate sessions or overlapping train/val splits")
        indexed_sessions = manifest.train[:1] + manifest.val[:1] if index["smoke"] else all_sessions
        if set(index["sessions"]) != set(indexed_sessions):
            raise ValueError("Indexed sessions differ from the cached manifest")
        self.ranges = load_joint_ranges(self.root / "normalization.json", manifest, self.config.track)
        if self.ranges["action_mode"] != self.config.action_mode:
            raise ValueError("Cache normalization action representation differs from data config")
        self.sessions = getattr(manifest, split)
        if index["smoke"]:
            self.sessions = self.sessions[:1]
        self.entries = {}
        self.shards = []
        self.ends = []
        count = 0
        for session in self.sessions:
            entry = index["sessions"][session].copy()
            n = entry["num_rows"] - 1
            if entry["split"] != split or entry["num_windows"] != n or n < 1:
                raise ValueError(f"Invalid cached {split} session: {session}")
            if entry["prompt"] != contract["sources"][session]["prompt"]:
                raise ValueError(f"Cached instruction differs from contract for {session}")
            expected = sorted({0, n - 1}) if index["smoke"] else range(n)
            offset = 0
            for shard in entry.pop("shards"):
                rows = shard["start_rows"]
                selected = expected[offset : offset + len(rows)]
                if not rows or list(selected) != rows:
                    raise ValueError(f"Invalid start rows in {shard['path']}")
                self.shards.append((session, self.root / shard["path"], selected))
                offset += len(rows)
                count += len(rows)
                self.ends.append(count)
            if offset != len(expected):
                raise ValueError(f"Missing cached windows in {session}")
            self.entries[session] = entry
        if count != complete["windows"][split]:
            raise ValueError(f"Window count differs from COMPLETE.json for {split}")
        self._joints = OrderedDict()

    def __len__(self):
        return self.ends[-1] if self.ends else 0

    def __getstate__(self):
        # Spawned workers load their own recent sessions without serializing parent arrays.
        return dict(self.__dict__, _joints=OrderedDict())

    def _session_joints(self, session, entry):
        # NPZ members load as entire arrays. Keep recently used sessions per worker.
        if session not in self._joints:
            with np.load(self.root / entry["joints"], allow_pickle=False) as f:
                state, action = f["state"], f["action"]
            if state.shape != (entry["num_rows"], self.config.interface.dim(D01)) or action.shape != state.shape:
                raise ValueError(f"Invalid joint arrays in {entry['joints']}")
            if not np.isfinite(state).all() or not np.isfinite(action).all():
                raise ValueError(f"Non-finite vectors in {entry['joints']}")
            self._joints[session] = (state, action)
            if len(self._joints) > 16:
                self._joints.popitem(last=False)
        self._joints.move_to_end(session)
        return self._joints[session]

    def __getitem__(self, index: int) -> dict:
        if not 0 <= index < len(self):
            raise IndexError(index)
        shard_idx = bisect_right(self.ends, index)
        session, path, rows = self.shards[shard_idx]
        local = index - (self.ends[shard_idx - 1] if shard_idx else 0)
        row = rows[local]
        entry = self.entries[session]
        with safe_open(str(path), framework="pt", device="cpu") as f:
            sample = {
                key: f.get_slice(key)[local]
                for key in ("input_latents", "first_frame_latents", "action_mask", "video_mask")
            }
        dims = self.config.interface.dim(D01)
        if (
            sample["action_mask"].shape != (self.config.action_horizon, dims)
            or sample["video_mask"].shape != (1 + self.config.action_horizon // self.config.video_stride,)
            or sample["action_mask"].dtype != torch.bool
            or sample["video_mask"].dtype != torch.bool
        ):
            raise ValueError(f"Cached masks differ from the {self.config.track} contract: {path}")
        for key in ("input_latents", "first_frame_latents"):
            if not torch.isfinite(sample[key]).all():
                raise ValueError(f"Non-finite cached {key}: {path}")
        with safe_open(str(self.root / entry["text"]), framework="pt", device="cpu") as f:
            sample["context"] = f.get_tensor("context")[0]
            sample["seq_lens"] = f.get_tensor("seq_lens")[0]
        state, action = self._session_joints(session, entry)
        future = np.minimum(row + 1 + np.arange(self.config.action_horizon), len(action) - 1)
        proprio = joint_tensor(state[row : row + 1], self.ranges["state"], self.config.track, self.ranges["version"])
        sample.update(
            proprio=proprio,
            proprio_mask=torch.ones_like(proprio, dtype=torch.bool),
            action=joint_tensor(
                encode_actions(action[future], state[row], self.config.track, self.config.action_mode),
                self.ranges["action"],
                self.config.track,
                self.ranges["version"],
            ),
            prompt=entry["prompt"],
            session=session,
            start_row=row,
        )
        return sample
