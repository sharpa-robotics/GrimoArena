# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""DM0.5 training samples and normalization statistics, built from the shared EpisodeReader.

The inputs and targets match pi0's: the model state is the joint state, followed by the measured base velocity on
the mobile tracks and the tactile vector on the tactile tracks; the targets are joint deltas from the observed joint
state, or absolute targets where the delta mask is False, followed by the absolute base velocity commands on the
mobile tracks.
"""

from __future__ import annotations

import numpy as np
import torch

from opendm.data import normalize as _normalize

from sharpa_policy_protocol.dataset import DatasetManifest, EpisodeReader
from sharpa_policy_protocol.spec import interface_for_track
from sharpa_policy_zoo.dm05.d01_policy import raw_sample


def model_state(reader: EpisodeReader, rows: np.ndarray | int) -> np.ndarray:
    """Return the raw model state at ``rows``: the joint (and base velocity) state, then the tactile vector if read."""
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


def action_targets(
    reader: EpisodeReader, actions: np.ndarray, rows: np.ndarray | int, delta_mask: np.ndarray
) -> np.ndarray:
    """Return the model's targets for action chunks: deltas from the state at ``rows`` on ``delta_mask``, the
    recorded values elsewhere.

    Args:
        reader: Episode the actions come from.
        actions: Recorded actions ``(..., H, dim)`` following each of ``rows``.
        rows: Observation rows the chunks start from.
        delta_mask: True on the action dimensions modelled as deltas.
    """
    return actions - np.where(delta_mask, reader.states[rows], np.float32(0.0))[..., None, :]


def widen_velocity_quantiles(stats: _normalize.NormStats, velocity: np.ndarray) -> _normalize.NormStats:
    """Widen the quantile range of velocity dimensions to their recorded minimum and maximum.

    OpenDM's quantile normalization clips values to ``[q01, q99]``. Base commands are zero in most rows, so a
    direction used in fewer than 1% of the rows would be clipped away, and a base that rarely moves gets equal
    quantiles. Other dimensions keep their quantiles.

    Args:
        stats: Statistics of one feature.
        velocity: Mask of the feature's velocity dimensions.
    """
    q01 = np.where(velocity, np.minimum(stats.q01, stats.min), stats.q01)
    q99 = np.where(velocity, np.maximum(stats.q99, stats.max), stats.q99)
    return _normalize.NormStats(mean=stats.mean, std=stats.std, q01=q01, q99=q99, min=stats.min, max=stats.max)


class Dm05Dataset(torch.utils.data.Dataset):
    """Training rows of the listed sessions, each paired with the following chunk of action targets.

    Items are raw samples, or model inputs when ``transforms`` is set.
    """

    def __init__(
        self,
        manifest: DatasetManifest,
        sessions: list[str],
        track: str,
        action_horizon: int,
        full_chunks_only: bool,
        delta_mask: np.ndarray,
        transforms=None,
    ):
        interface = interface_for_track(track)
        self.action_horizon = action_horizon
        self.delta_mask = delta_mask
        self.transforms = transforms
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
        # Each open H5 handle holds ~15 MB of HDF5 caches; a worker that kept every episode open ran out of memory.
        reader.close()
        targets = action_targets(reader, actions, row, self.delta_mask)
        sample = raw_sample(images, model_state(reader, row), self.prompts[episode], targets)
        return sample if self.transforms is None else self.transforms(sample)


def compute_norm_stats(
    readers: list[EpisodeReader], action_horizon: int, full_chunks_only: bool, delta_mask: np.ndarray
) -> tuple[_normalize.NormStats, _normalize.NormStats]:
    """Statistics of the state and of the action targets over the training rows, before normalization.

    The targets are those of ``action_targets``; velocity dimensions get ``widen_velocity_quantiles``.
    """
    state_stats = _normalize.RunningStats()
    action_stats = _normalize.RunningStats()
    for reader in readers:
        rows = sample_rows(reader, action_horizon, full_chunks_only)
        if len(rows) == 0:
            continue
        future = np.minimum(rows[:, None] + 1 + np.arange(action_horizon)[None, :], reader.num_rows - 1)
        targets = action_targets(reader, reader.actions[future], rows, delta_mask)
        state_stats.update(model_state(reader, rows))
        action_stats.update(targets.reshape(-1, targets.shape[-1]))
    state, action = state_stats.get_statistics(), action_stats.get_statistics()
    velocity = ~readers[0].interface.position_mask(readers[0].embodiment)
    if not velocity.any():
        return state, action
    # The model state holds the tactile vector, if any, after the joint and base velocity dimensions.
    state_velocity = np.zeros(len(state.mean), dtype=bool)
    state_velocity[: len(velocity)] = velocity
    return widen_velocity_quantiles(state, state_velocity), widen_velocity_quantiles(action, velocity)
