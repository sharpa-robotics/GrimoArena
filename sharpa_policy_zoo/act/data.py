# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""ACT training samples and preprocessing, built from the shared EpisodeReader.

The model state is the joint state, followed by the measured base velocity on the mobile tracks and the tactile
vector on the tactile tracks. The targets are absolute joint positions, followed on the mobile tracks by the
commanded base velocity. As in the original ACT, one epoch draws one uniformly random row from every episode, and the
chunk of a row near the episode end is padded and masked.
"""

from __future__ import annotations

import json
import numpy as np
import torch
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from sharpa_policy_protocol.dataset import DatasetManifest, EpisodeReader
from sharpa_policy_protocol.spec import interface_for_track
from sharpa_policy_zoo.act.detr.act_model import ACTConfig


def preprocess_image(rgb: np.ndarray, height: int, width: int) -> torch.Tensor:
    """Stretch an (H, W, 3) uint8 RGB image to (height, width); return a (3, height, width) float tensor in [0, 1]."""
    if rgb.shape[:2] != (height, width):
        rgb = np.asarray(Image.fromarray(rgb).resize((width, height), Image.Resampling.BILINEAR))
    # Decoded images may be read-only views; torch requires a writable buffer.
    return torch.from_numpy(np.array(rgb)).permute(2, 0, 1).float().div_(255.0)


def model_state(reader: EpisodeReader, rows: np.ndarray | int) -> np.ndarray:
    """Return the raw model state at ``rows``: the joint and base state, followed by the tactile vector if recorded."""
    if reader.tactile is None:
        return reader.states[rows]
    return np.concatenate([reader.states[rows], reader.tactile[rows]], axis=-1)


def target_offset(state: np.ndarray, position: np.ndarray) -> np.ndarray:
    """Return the values delta targets are relative to: ``state`` on the ``position`` dimensions, zero elsewhere."""
    return np.where(position, state, np.zeros((), dtype=state.dtype))


@dataclass
class NormStats:
    """Per-dimension mean and standard deviation of the model state and of the targets."""

    state_mean: np.ndarray
    state_std: np.ndarray
    action_mean: np.ndarray
    action_std: np.ndarray

    @classmethod
    def from_readers(cls, readers: list[EpisodeReader], min_std: float = 1e-2) -> NormStats:
        """Compute statistics over every row of ``readers``, as the original ACT does; small deviations are clipped
        to ``min_std``."""
        states, targets = [], []
        for reader in readers:
            rows = np.arange(reader.num_samples)
            states.append(model_state(reader, rows))
            targets.append(reader.actions[rows + 1])
        states = np.concatenate(states).astype(np.float64)
        targets = np.concatenate(targets).astype(np.float64)
        return cls(
            state_mean=states.mean(0).astype(np.float32),
            state_std=np.clip(states.std(0), min_std, None).astype(np.float32),
            action_mean=targets.mean(0).astype(np.float32),
            action_std=np.clip(targets.std(0), min_std, None).astype(np.float32),
        )

    def normalize_state(self, state: np.ndarray, config: ACTConfig) -> np.ndarray:
        """Normalize a raw model state; the tactile entries are clipped to ``config.tactile_clip``."""
        normalized = ((state - self.state_mean) / self.state_std).astype(np.float32)
        if config.tactile_clip is not None:
            normalized[..., config.action_dim :] = np.clip(
                normalized[..., config.action_dim :], -config.tactile_clip, config.tactile_clip
            )
        return normalized

    def save(self, path: Path) -> None:
        path.write_text(json.dumps({key: value.tolist() for key, value in self.__dict__.items()}, indent=2) + "\n")

    @classmethod
    def load(cls, path: Path) -> NormStats:
        values = json.loads(path.read_text())
        return cls(**{key: np.asarray(value, dtype=np.float32) for key, value in values.items()})


class ACTDataset(torch.utils.data.Dataset):
    """One item per listed session: a uniformly random row of it, paired with the following chunk of normalized
    targets."""

    def __init__(self, manifest: DatasetManifest, sessions: list[str], config: ACTConfig, stats: NormStats | None):
        self.config = config
        interface = interface_for_track(config.track)
        self.readers = [manifest.reader(session, interface) for session in sessions]
        assert all(reader.states.shape[1] == config.action_dim for reader in self.readers), "Joint dimension differs"
        assert not config.delta_actions, "Training uses absolute joint targets"
        self.stats = stats

    def __len__(self) -> int:
        return len(self.readers)

    def __getitem__(self, item: int) -> dict[str, torch.Tensor]:
        reader = self.readers[item]
        # torch seeds every DataLoader worker differently; numpy's global generator would repeat across workers.
        row = int(torch.randint(reader.num_samples, ()))
        stats = self.stats
        qpos = stats.normalize_state(model_state(reader, row), self.config)
        actions, is_pad = reader.action_chunk(row, self.config.chunk_size)
        targets = (actions - stats.action_mean) / stats.action_std
        images = torch.stack([
            preprocess_image(reader.image(camera, row), self.config.image_height, self.config.image_width)
            for camera in self.config.camera_names
        ])
        return {
            "qpos": torch.from_numpy(qpos),
            "image": images,
            "actions": torch.from_numpy(targets.astype(np.float32)),
            "is_pad": torch.from_numpy(is_pad),
        }
