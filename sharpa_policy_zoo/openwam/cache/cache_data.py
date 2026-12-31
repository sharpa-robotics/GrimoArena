# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Session-level joints, training ranges and deterministic OpenWAM clips for offline encoding."""

from __future__ import annotations

import hashlib
import json
import numpy as np
import random
from collections import OrderedDict
from pathlib import Path

from openwam.dataloader.transforms.video import VideoColorJitter
from PIL import Image

from sharpa_policy_protocol.dataset import DatasetManifest, EpisodeReader, is_complete_session
from sharpa_policy_protocol.spec import D01
from sharpa_policy_zoo.openwam.contract import encode_actions, normalization_contract
from sharpa_policy_zoo.openwam.data import (
    CAMERAS,
    CORE_CONFIG,
    DataConfig,
    camera_canvas,
    checked_episode,
    manifest_signature,
)


def prepare_dataset(manifest: DatasetManifest, output: Path, config=CORE_CONFIG) -> dict:
    """Write raw joint arrays once per episode, fit train-only ranges, and return the session index."""
    sessions = manifest.train + manifest.val
    if not manifest.train or len(set(sessions)) != len(sessions):
        raise ValueError("Expected a nonempty train split and unique, disjoint sessions")
    if len({manifest.episode_path(s).resolve() for s in sessions}) != len(sessions):
        raise ValueError("Aliased recordings overlap")
    joints = output / "joints"
    joints.mkdir(parents=True, exist_ok=True)
    index = {}
    dim = config.interface.dim(D01)
    minima = {key: np.full(dim, np.inf, np.float32) for key in ("state", "action")}
    maxima = {key: np.full(dim, -np.inf, np.float32) for key in minima}
    counts = dict.fromkeys(minima, 0)
    for split in ("train", "val"):
        for session in getattr(manifest, split):
            path = checked_episode(manifest, session)
            if not is_complete_session(path.parent):
                raise ValueError(f"Incomplete session: {path}")
            reader = manifest.reader(session, interface=config.interface)
            try:
                state = np.asarray(reader.states, dtype=np.float32)
                action = np.asarray(reader.actions, dtype=np.float32)
                if (
                    state.shape != (reader.num_rows, dim)
                    or action.shape != state.shape
                    or not np.isfinite(state).all()
                    or not np.isfinite(action).all()
                ):
                    raise ValueError(f"Invalid joint arrays in {path}")
                if split == "train":
                    values = state if config.action_mode == "absolute" else state[:-1]
                    if len(values):
                        minima["state"] = np.minimum(minima["state"], values.min(axis=0))
                        maxima["state"] = np.maximum(maxima["state"], values.max(axis=0))
                        counts["state"] += len(values)
                    # Fit exactly the valid chunk labels, with each anchor held fixed across its future.
                    for offset in range(
                        1, (1 if config.action_mode == "absolute" else min(config.action_horizon, len(action) - 1)) + 1
                    ):
                        values = encode_actions(action[offset:], state[:-offset], config.track, config.action_mode)
                        minima["action"] = np.minimum(minima["action"], values.min(axis=0))
                        maxima["action"] = np.maximum(maxima["action"], values.max(axis=0))
                        counts["action"] += len(values)
                prompt = manifest.instruction_for(session)
                # Relative dataset paths may contain directories; filenames stay local to this cache.
                target = joints / (hashlib.sha256(session.encode()).hexdigest() + ".npz")
                temp = target.with_suffix(".partial.npz")
                np.savez(temp, state=state, action=action)
                temp.replace(target)
                index[session] = dict(
                    split=split,
                    prompt=prompt,
                    num_rows=reader.num_rows,
                    num_windows=max(0, reader.num_samples),
                    joints=str(target.relative_to(output)),
                )
            finally:
                reader.close()

    if not counts["action"]:
        raise ValueError("Training split contains no future action target")
    signature = manifest_signature(manifest)
    version = 2 if config.action_mode == "absolute" else 3
    stats = dict(
        version=version,
        **normalization_contract(config.track, version),
        manifest_signature=signature,
        train_sessions=manifest.train,
        state_rows="valid observation anchors",
        action_rows="1..N-1; row 0 excluded",
    )
    for key in counts:
        stats[key] = dict(minimum=minima[key].tolist(), maximum=maxima[key].tolist(), count=counts[key])
    temporary = output / "normalization.partial.json"
    temporary.write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(output / "normalization.json")
    return index


def window_seed(seed: int, session: str, row: int) -> str:
    """Stable Python random seed for one clip; process and epoch are deliberately excluded."""
    return f"{seed}:{session}:{row}"


class WindowClips:
    """Decode neighboring window canvases once. Use one instance per episode in each worker process."""

    def __init__(self, reader: EpisodeReader, session: str, split: str, seed: int, config: DataConfig):
        if split not in ("train", "val"):
            raise ValueError(f"Unknown split: {split}")
        self.reader = reader
        self.session = session
        self.seed = seed
        self.config = config
        self.canvases = OrderedDict()
        strength = config.color_jitter
        self.jitter = None
        if split == "train" and strength:
            self.jitter = VideoColorJitter(brightness=strength, contrast=strength, saturation=strength)

    def _canvas(self, row: int) -> Image.Image:
        if row in self.canvases:
            self.canvases.move_to_end(row)
        else:
            images = {camera: self.reader.image(camera, row) for camera in CAMERAS}
            self.canvases[row] = camera_canvas(images, self.config)
            if len(self.canvases) > 2 * self.config.action_horizon + 1:
                self.canvases.popitem(last=False)
        return self.canvases[row]

    def __call__(self, row: int) -> list[Image.Image]:
        if not 0 <= row < self.reader.num_samples:
            raise IndexError(row)
        offsets = range(0, self.config.action_horizon + 1, self.config.video_stride)
        video = [self._canvas(min(row + step, self.reader.num_rows - 1)) for step in offsets]
        if self.jitter is None:
            return video
        # The pinned upstream transform samples the module-level Python RNG.
        # Restore worker state to keep sampling independent of cache population order.
        state = random.getstate()
        try:
            random.seed(window_seed(self.seed, self.session, row))
            return self.jitter.apply({"video": video})["video"]
        finally:
            random.setstate(state)
