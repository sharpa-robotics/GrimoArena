# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""pi0 training samples and normalization statistics, built from the shared EpisodeReader."""

from __future__ import annotations

import numpy as np
import torch

from openpi.shared import normalize as _normalize

from sharpa_policy_protocol.dataset import DatasetManifest, EpisodeReader
from sharpa_policy_protocol.spec import interface_for_track
from sharpa_policy_zoo.pi0.d01_policy import raw_sample


def model_state(reader: EpisodeReader, rows: np.ndarray | int) -> np.ndarray:
    """Return the raw model state at ``rows``: the joint state, followed by the tactile vector if recorded."""
    if reader.tactile is None:
        return reader.states[rows]
    return np.concatenate([reader.states[rows], reader.tactile[rows]], axis=-1)


def sample_rows(reader: EpisodeReader, action_horizon: int, full_chunks_only: bool) -> np.ndarray:
    """Return the observation rows used for training.

    Args:
        reader: Episode to sample.
        action_horizon: Length of each action chunk.
        full_chunks_only: Keep only rows whose whole chunk lies inside the episode. Later targets still
            appear in the chunks of earlier rows.
    """
    last = reader.num_rows - action_horizon if full_chunks_only else reader.num_samples
    return np.arange(max(last, 0))


class Pi0Dataset(torch.utils.data.Dataset):
    """Raw D01 samples: training rows of the listed sessions with their following action chunks."""

    def __init__(
        self,
        manifest: DatasetManifest,
        sessions: list[str],
        track: str,
        action_horizon: int,
        full_chunks_only: bool,
    ):
        interface = interface_for_track(track)
        self.action_horizon = action_horizon
        self.full_chunks_only = full_chunks_only
        self.readers = [manifest.reader(session, interface) for session in sessions]
        self.prompts = [manifest.instruction_for(session) for session in sessions]
        self.index = []
        for episode, reader in enumerate(self.readers):
            for row in sample_rows(reader, action_horizon, full_chunks_only):
                self.index.append((episode, int(row)))

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, item: int) -> dict:
        episode, row = self.index[item]
        reader = self.readers[episode]
        actions, _ = reader.action_chunk(row, self.action_horizon)
        images = {camera: reader.image(camera, row) for camera in reader.interface.camera_keys}
        return raw_sample(images, model_state(reader, row), self.prompts[episode], actions)


def widen_velocity_quantiles(
    stats: _normalize.NormStats, velocity: np.ndarray, low: np.ndarray, high: np.ndarray
) -> _normalize.NormStats:
    """Widen the quantile range of velocity dimensions to their recorded minimum and maximum.

    Base commands are zero in most rows. A direction used in fewer than 1% of the rows falls outside the 1st and
    99th percentiles, and pi0.5 clips its normalized state to [-1, 1]; a base that rarely moves gets equal
    percentiles, and quantile normalization would then scale its commands by about 1e6. Other dimensions keep
    their quantiles.

    Args:
        stats: Statistics of one feature.
        velocity: Mask of the feature's velocity dimensions.
        low: Smallest value of each dimension over the statistics' samples.
        high: Largest value of each dimension over the statistics' samples.
    """
    q01 = np.where(velocity, np.minimum(stats.q01, low), stats.q01)
    q99 = np.where(velocity, np.maximum(stats.q99, high), stats.q99)
    return _normalize.NormStats(mean=stats.mean, std=stats.std, q01=q01, q99=q99)


def compute_norm_stats(
    readers: list[EpisodeReader],
    action_horizon: int,
    full_chunks_only: bool,
    delta_mask: np.ndarray | None = None,
) -> dict[str, _normalize.NormStats]:
    """Statistics of the state and of the action chunks over the training rows, before normalization.

    Actions enter as the model sees them: deltas from the state where ``delta_mask`` is True (every position
    dimension when it is None) and absolute values elsewhere, base velocity commands always absolute. Velocity
    dimensions get ``widen_velocity_quantiles``.
    """
    interface = readers[0].interface
    position = interface.position_mask(readers[0].embodiment)
    delta = position if delta_mask is None else delta_mask
    state_stats = _normalize.RunningStats()
    action_stats = _normalize.RunningStats()
    state_ranges, action_ranges = [], []
    for reader in readers:
        rows = sample_rows(reader, action_horizon, full_chunks_only)
        if len(rows) == 0:
            continue
        future = np.minimum(rows[:, None] + 1 + np.arange(action_horizon)[None, :], reader.num_rows - 1)
        actions = reader.actions[future] - np.where(delta, reader.states[rows], 0.0)[:, None, :]
        states = model_state(reader, rows)
        state_stats.update(states)
        action_stats.update(actions.reshape(-1, actions.shape[-1]))
        state_ranges.append((states.min(axis=0), states.max(axis=0)))
        action_ranges.append((actions.min(axis=(0, 1)), actions.max(axis=(0, 1))))
    state_low = np.min([low for low, _ in state_ranges], axis=0)
    state_high = np.max([high for _, high in state_ranges], axis=0)
    action_low = np.min([low for low, _ in action_ranges], axis=0)
    action_high = np.max([high for _, high in action_ranges], axis=0)
    state_velocity = np.zeros(len(state_low), dtype=bool)
    state_velocity[: len(position)] = ~position
    return {
        "state": widen_velocity_quantiles(state_stats.get_statistics(), state_velocity, state_low, state_high),
        "actions": widen_velocity_quantiles(action_stats.get_statistics(), ~position, action_low, action_high),
    }
