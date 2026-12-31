# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Diffusion Policy training samples and preprocessing, built from the shared EpisodeReader.

The inputs match pi0's: the model state is the joint state, followed by the measured base velocity on the mobile
tracks and the tactile vector on the tactile tracks. The joint targets are absolute joint positions, as in the
original Diffusion Policy, or with ``action_mode="delta"`` offsets from the current joint state; on the mobile tracks
they are followed by the commanded base velocity, which is absolute in both modes. Diffusion Policy also sees the
``n_obs_steps - 1`` previous steps, and its horizon starts at the oldest of them.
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
from sharpa_policy_zoo.dp.model import DPConfig


def resize_image(rgb: np.ndarray, height: int, width: int) -> torch.Tensor:
    """Area-resize an (H, W, 3) uint8 RGB image to (height, width); return a (3, height, width) uint8 tensor."""
    if rgb.shape[:2] != (height, width):
        rgb = np.asarray(Image.fromarray(rgb).resize((width, height), Image.Resampling.BOX))
    # Decoded images may be read-only views; torch requires a writable buffer.
    return torch.from_numpy(np.array(rgb)).permute(2, 0, 1)


def model_state(reader: EpisodeReader, rows: np.ndarray | int) -> np.ndarray:
    """Return the raw model state at ``rows``: the joint and base state, followed by the tactile vector if recorded."""
    if reader.tactile is None:
        return reader.states[rows]
    return np.concatenate([reader.states[rows], reader.tactile[rows]], axis=-1)


def target_offset(state: np.ndarray, position: np.ndarray) -> np.ndarray:
    """Return the values delta targets are relative to: ``state`` on the ``position`` dimensions, zero elsewhere."""
    return np.where(position, state, np.zeros((), dtype=state.dtype))


def sample_rows(reader: EpisodeReader, config: DPConfig) -> np.ndarray:
    """Return the current-step rows used for training.

    With ``config.full_chunks_only``, keep only rows whose ``n_action_steps`` executed targets lie inside the
    episode; later targets still appear in the horizons of earlier rows.
    """
    future = config.horizon - config.n_obs_steps + 1
    last = reader.num_rows - future if config.full_chunks_only else reader.num_samples
    return np.arange(max(last, 0))


def window_rows(reader: EpisodeReader, row: int, config: DPConfig) -> tuple[np.ndarray, np.ndarray]:
    """Return the observation rows and the target rows of the horizon around current step ``row``.

    Rows before the episode start repeat the first observation and the first target; rows past its end repeat
    the last target.
    """
    start = row - config.n_obs_steps + 1
    obs_rows = np.maximum(np.arange(start, row + 1), 0)
    target_rows = np.clip(np.arange(start + 1, start + 1 + config.horizon), 1, reader.num_rows - 1)
    return obs_rows, target_rows


def action_targets(
    reader: EpisodeReader, target_rows: np.ndarray, row: np.ndarray | int, config: DPConfig
) -> np.ndarray:
    """Return the raw targets at ``target_rows``; in delta mode joint targets are offsets from the state at ``row``.

    Base velocity commands stay absolute in both modes.
    """
    targets = reader.actions[target_rows]
    if config.action_mode == "delta":
        position = reader.interface.position_mask(reader.embodiment)
        targets = targets - np.expand_dims(target_offset(reader.states[row], position), -2)
    return targets


@dataclass
class NormStats:
    """Per-dimension statistics of the model state and the targets.

    Targets, and the joint and base entries of the state, are mapped from their training range to [-1, 1], as in the
    original. Tactile entries use the mean and deviation; so does the whole state of runs saved before
    ``state_center`` existed.
    """

    state_mean: np.ndarray
    state_std: np.ndarray
    action_center: np.ndarray
    action_half_range: np.ndarray
    state_center: np.ndarray | None = None
    state_half_range: np.ndarray | None = None

    @classmethod
    def from_readers(
        cls, readers: list[EpisodeReader], config: DPConfig, min_std: float = 1e-2, min_half_range: float = 1e-3
    ) -> NormStats:
        """Compute statistics over the training rows of ``readers``; small spreads are raised to the minimums."""
        states, actions = [], []
        for reader in readers:
            rows = sample_rows(reader, config)
            windows = [window_rows(reader, int(row), config)[1] for row in rows]
            targets = action_targets(reader, np.stack(windows), rows, config)
            states.append(model_state(reader, rows))
            actions.append(targets.reshape(-1, targets.shape[-1]))
        states = np.concatenate(states).astype(np.float64)
        actions = np.concatenate(actions).astype(np.float64)
        low, high = actions.min(0), actions.max(0)
        state_low = states[:, : config.action_dim].min(0)
        state_high = states[:, : config.action_dim].max(0)
        return cls(
            state_mean=states.mean(0).astype(np.float32),
            state_std=np.clip(states.std(0), min_std, None).astype(np.float32),
            action_center=((high + low) / 2).astype(np.float32),
            action_half_range=np.clip((high - low) / 2, min_half_range, None).astype(np.float32),
            state_center=((state_high + state_low) / 2).astype(np.float32),
            state_half_range=np.clip((state_high - state_low) / 2, min_half_range, None).astype(np.float32),
        )

    def normalize_state(self, state: np.ndarray, config: DPConfig) -> np.ndarray:
        """Normalize a raw model state; the tactile entries are clipped to ``config.tactile_clip``."""
        normalized = ((state - self.state_mean) / self.state_std).astype(np.float32)
        if self.state_center is not None:
            ranged = len(self.state_center)
            normalized[..., :ranged] = (state[..., :ranged] - self.state_center) / self.state_half_range
        if config.tactile_clip is not None:
            normalized[..., config.action_dim :] = np.clip(
                normalized[..., config.action_dim :], -config.tactile_clip, config.tactile_clip
            )
        return normalized

    def normalize_actions(self, actions: np.ndarray) -> np.ndarray:
        return ((actions - self.action_center) / self.action_half_range).astype(np.float32)

    def unnormalize_actions(self, normalized: np.ndarray) -> np.ndarray:
        return normalized * self.action_half_range + self.action_center

    def save(self, path: Path) -> None:
        values = {key: value.tolist() for key, value in self.__dict__.items() if value is not None}
        path.write_text(json.dumps(values, indent=2) + "\n")

    @classmethod
    def load(cls, path: Path) -> NormStats:
        values = json.loads(path.read_text())
        return cls(**{key: np.asarray(value, dtype=np.float32) for key, value in values.items()})


class DPDataset(torch.utils.data.Dataset):
    """Training rows of the listed sessions with their observation history and horizon of targets."""

    def __init__(self, manifest: DatasetManifest, sessions: list[str], config: DPConfig, stats: NormStats | None):
        self.config = config
        interface = interface_for_track(config.track)
        self.readers = [manifest.reader(session, interface) for session in sessions]
        assert all(reader.states.shape[1] == config.action_dim for reader in self.readers), "Joint dimension differs"
        self.stats = stats
        self.index = []
        for episode, reader in enumerate(self.readers):
            for row in sample_rows(reader, config):
                self.index.append((episode, int(row)))

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, item: int) -> dict[str, torch.Tensor]:
        episode, row = self.index[item]
        reader = self.readers[episode]
        config = self.config
        obs_rows, target_rows = window_rows(reader, row, config)
        state = self.stats.normalize_state(model_state(reader, obs_rows), config)
        actions = self.stats.normalize_actions(action_targets(reader, target_rows, row, config))
        images = torch.stack([
            torch.stack([
                resize_image(reader.image(camera, int(obs_row)), config.image_height, config.image_width)
                for camera in config.camera_names
            ])
            for obs_row in obs_rows
        ])
        return {"state": torch.from_numpy(state), "images": images, "actions": torch.from_numpy(actions)}
