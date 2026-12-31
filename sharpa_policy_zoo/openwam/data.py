# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Shared D01 H5 windows for versioned OpenWAM core/mobile action training."""

from __future__ import annotations

import bisect
import hashlib
import json
import numpy as np
import os
import torch
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

from openwam.dataloader.transforms.multiview import assemble_multiview_layout
from openwam.dataloader.transforms.video import VideoColorJitter
from PIL import Image

from sharpa_policy_protocol.dataset import DatasetManifest, EpisodeReader, is_complete_session, session_meta
from sharpa_policy_protocol.spec import CAM_HEAD, CAM_LEFT_WRIST, CAM_RIGHT_WRIST, D01
from sharpa_policy_zoo.openwam.contract import (
    ACTION_MODES,
    MIXED_ACTION_MODE,
    encode_actions,
    policy_interface,
    validate_bounds,
)
from sharpa_policy_zoo.openwam.tactile import read_deform3

CAMERAS = (CAM_HEAD, CAM_LEFT_WRIST, CAM_RIGHT_WRIST)
CORE_CONFIG_PATH = Path(__file__).with_name("configs") / "core.json"
DEFAULT_CONFIG_PATH = CORE_CONFIG_PATH.with_name("mobile.json")


@dataclass(frozen=True)
class DataConfig:
    """OpenWAM clip geometry and train-only brightness, contrast and saturation amplitude."""

    track: str
    action_horizon: int = 32
    video_stride: int = 4
    image_height: int = 384
    image_width: int = 320
    color_jitter: float = 0
    action_mode: str = MIXED_ACTION_MODE

    def __post_init__(self):
        policy_interface(self.track)
        assert self.action_mode in ACTION_MODES, "Unsupported action representation"
        assert self.video_stride > 0 and self.action_horizon > 0
        assert self.action_horizon % (4 * self.video_stride) == 0, "Wan needs 4n+1 sampled frames"
        for size in (self.image_height, self.image_width):
            assert size > 0 and size % 32 == 0, "Wan canvas dimensions must be positive multiples of 32"
        assert 0 <= self.color_jitter <= 1, "Expected color jitter amplitude in [0, 1]"

    @property
    def interface(self):
        return policy_interface(self.track)

    @classmethod
    def load(cls, path: Path) -> DataConfig:
        values = json.loads(path.read_text())
        values.pop("training", None)
        return cls.from_payload(values)

    @classmethod
    def from_payload(cls, values):
        # Artifacts written before v3 did not declare a representation and always used absolute targets.
        return cls(**{**values, "action_mode": values.get("action_mode", "absolute")})


CORE_CONFIG = DataConfig.load(CORE_CONFIG_PATH)
MOBILE_CONFIG = DataConfig.load(DEFAULT_CONFIG_PATH)
ACTION_HORIZON = CORE_CONFIG.action_horizon
VIDEO_OFFSETS = range(0, ACTION_HORIZON + 1, CORE_CONFIG.video_stride)


def checked_episode(manifest, session):
    relative = Path(session)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Invalid session: {session}")
    path = manifest.episode_path(session)
    if not path.resolve().is_relative_to(manifest.root.resolve()):
        raise ValueError(f"Invalid session path: {session}")
    assert is_complete_session(path.parent), f"Unfinished D01 session: {session}"
    meta = session_meta(path.parent)
    if meta.get("success", (meta.get("native_metadata") or {}).get("success")) is False:
        raise ValueError(f"Explicitly failed demonstration: {session}")
    instruction = manifest.instruction_for(session)
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError(f"A nonempty shared task instruction is required: {session}")
    return path


def camera_canvas(images: dict[str, np.ndarray], config: DataConfig = CORE_CONFIG) -> Image.Image:
    """Place the head view above the two wrist views on OpenWAM's RGB canvas."""
    frames = {key: Image.fromarray(images[key]) for key in CAMERAS}
    return assemble_multiview_layout(frames, list(CAMERAS), out_h=config.image_height, out_w=config.image_width)


def load_joint_ranges(path: Path, manifest: DatasetManifest, track="core") -> dict:
    """Read per-joint state and target ranges fitted on this manifest's training sessions."""
    stats = json.loads(path.read_text())
    assert stats["train_sessions"] == manifest.train, "Statistics belong to another training split"
    signature = manifest_signature(manifest)
    assert stats["manifest_signature"] == signature, "Statistics belong to another manifest"
    return validate_bounds(stats, track)


def joint_tensor(values: np.ndarray, bounds: tuple | None, track="core", normalization_version=2) -> torch.Tensor:
    """Return float32 joints in radians, or in [-1, 1] when given fitted bounds."""
    values = np.asarray(values, dtype=np.float32)
    assert values.shape[-1] == policy_interface(track).dim(D01) and np.isfinite(values).all(), "Invalid D01 vector"
    if bounds is not None:
        lo, hi = bounds
        span = hi - lo
        denominator = np.maximum(span, 1e-6) if normalization_version >= 2 else np.where(span > 0, span, 1)
        values = np.clip(2 * (values - lo) / denominator - 1, -1, 1)
        if normalization_version == 1:
            values[..., span == 0] = 0
    return torch.from_numpy(values.copy())


def episode_sample(
    reader: EpisodeReader, row: int, prompt: str, *, config=CORE_CONFIG, ranges=None, jitter=None, tactile=False
) -> dict:
    """Return a D01 window with targets from row + 1 and validity masks for episode-end padding.

    With ``tactile`` the sample also holds ``tactile_deform3``, the ten current-row deform3 maps.
    """
    targets, is_pad = reader.action_chunk(row, config.action_horizon)
    canvases = {}
    video = []
    video_mask = []
    for offset in range(0, config.action_horizon + 1, config.video_stride):
        frame_row = row + offset
        source_row = min(frame_row, reader.num_rows - 1)
        if source_row not in canvases:
            images = {key: reader.image(key, source_row) for key in CAMERAS}
            canvases[source_row] = camera_canvas(images, config)
        video.append(canvases[source_row])
        video_mask.append(frame_row < reader.num_rows)
    if jitter is not None:
        video = jitter.apply({"video": video})["video"]
    assert reader.interface == config.interface, "Reader/config track mismatch"
    proprio = joint_tensor(
        reader.states[row : row + 1],
        ranges["state"] if ranges is not None else None,
        config.track,
        ranges["version"] if ranges is not None else 2,
    )
    targets = encode_actions(targets, reader.states[row], config.track, config.action_mode)
    action = joint_tensor(
        targets,
        ranges["action"] if ranges is not None else None,
        config.track,
        ranges["version"] if ranges is not None else 2,
    )
    sample = {
        "video": video,
        "first_frame_image": [video[0]],
        "prompt": prompt,
        "proprio": proprio,
        "action": action,
        "proprio_mask": torch.ones_like(proprio, dtype=torch.bool),
        "action_mask": torch.from_numpy(~is_pad)[:, None].expand_as(action).contiguous(),
        "video_mask": torch.tensor(video_mask, dtype=torch.bool),
    }
    if tactile:
        sample["tactile_deform3"] = torch.from_numpy(read_deform3(reader, row))
    return sample


class OpenWAMDataset(torch.utils.data.Dataset):
    """Windows with at least one future target in a manifest split. Use collate_fn=list for batches of PIL clips.

    Pass statistics to produce training-scale joints; omit it for raw radians. Color jitter is
    applied to training clips only. Pass augment=False for deterministic preprocessing.
    """

    def __init__(
        self,
        manifest: DatasetManifest,
        split: str,
        *,
        statistics: Path | None = None,
        augment: bool = True,
        config: DataConfig = CORE_CONFIG,
        tactile: bool = False,
    ):
        assert split in ("train", "val"), f"Unknown split: {split}"
        sessions = manifest.train + manifest.val
        assert len(set(sessions)) == len(sessions), "Duplicate sessions or overlapping splits"
        assert len({manifest.episode_path(s).resolve() for s in sessions}) == len(
            sessions
        ), "Aliased recordings overlap"
        self.sessions = list(manifest.train if split == "train" else manifest.val)
        self.config = config
        self.tactile = tactile
        self.ranges = load_joint_ranges(Path(statistics), manifest, config.track) if statistics is not None else None
        if self.ranges is not None and self.ranges["action_mode"] != config.action_mode:
            raise ValueError("Normalization action representation differs from the data config")
        self.jitter = None
        if split == "train" and augment and config.color_jitter:
            strength = config.color_jitter
            self.jitter = VideoColorJitter(brightness=strength, contrast=strength, saturation=strength)
        self.readers = []
        self.prompts = []
        self.window_ends = []
        count = 0
        for session in self.sessions:
            path = checked_episode(manifest, session)
            reader = manifest.reader(session, interface=config.interface)
            if not np.isfinite(reader.states).all() or not np.isfinite(reader.actions).all():
                reader.close()
                raise ValueError(f"Non-finite state/action in {path}")
            self.readers.append(reader)
            self.prompts.append(manifest.instruction_for(session))
            count += max(0, reader.num_samples)
            self.window_ends.append(count)
        assert count, f"No OpenWAM windows with a future target in {split}"
        self._pid = os.getpid()
        self._open_readers = OrderedDict()

    def __len__(self) -> int:
        return self.window_ends[-1]

    def __getitem__(self, index: int) -> dict:
        if not 0 <= index < len(self):
            raise IndexError(index)
        if os.getpid() != self._pid:
            self.close()
            self._pid = os.getpid()
        episode = bisect.bisect_right(self.window_ends, index)
        row = index - (self.window_ends[episode - 1] if episode else 0)
        # A random-window worker otherwise retains all499 HDF5 metadata/chunk caches.
        # Bound the file handles without changing arrays, pixels or sample order.
        if episode in self._open_readers:
            self._open_readers.move_to_end(episode)
        else:
            self._open_readers[episode] = None
            if len(self._open_readers) > 8:
                previous, _ = self._open_readers.popitem(last=False)
                self.readers[previous].close()
        sample = episode_sample(
            self.readers[episode],
            row,
            self.prompts[episode],
            config=self.config,
            ranges=self.ranges,
            jitter=self.jitter,
            tactile=self.tactile,
        )
        sample.update(session=self.sessions[episode], start_row=row)
        return sample

    def close(self) -> None:
        """Close any H5 image streams opened in this process."""
        for reader in self.readers:
            reader.close()
        if hasattr(self, "_open_readers"):
            self._open_readers.clear()


def manifest_signature(manifest):
    payload = dict(
        train=manifest.train, val=manifest.val, instruction=manifest.instruction, instructions=manifest.instructions
    )
    if manifest.end_rows:
        payload["end_rows"] = manifest.end_rows
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
