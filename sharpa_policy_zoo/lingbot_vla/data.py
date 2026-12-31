# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""LingBot-VLA training samples and normalization statistics, built from the shared EpisodeReader.

``D01VLADataset`` takes the place of LingBot-VLA's LeRobot-backed ``VLADataset`` in its training script: it reads
the manifest's training sessions and passes each raw sample through LingBot-VLA's own ``FeatureTransform``.
Every row with at least one future action is a training sample, and steps past the end of the episode repeat the
last target, as LeRobot pads the chunks of the recordings LingBot-VLA trains on.
"""

from __future__ import annotations

import dataclasses
import multiprocessing
import numpy as np
import os
import torch
from pathlib import Path

import lingbotvla.utils.normalize as _normalize
from lingbotvla.data.vla_data.utils import FeatureTransform

from sharpa_policy_protocol.dataset import DatasetManifest, EpisodeReader
from sharpa_policy_protocol.spec import InterfaceSpec, interface_for_track
from sharpa_policy_zoo.lingbot_vla.d01_policy import CAMERAS, joint_groups, raw_sample

DATA_ROOT_ENV = "SHARPA_LINGBOT_DATA_ROOT"
"""Environment variable that relocates the manifest's session root, for example on a training node."""


def episode_sample(reader: EpisodeReader, row: int, prompt: str, chunk_size: int, load_images: bool = True) -> dict:
    """Return the raw sample of ``row``: its state, images and the following chunk of actions."""
    actions, is_pad = reader.action_chunk(row, chunk_size)
    if load_images:
        images = {camera: reader.image(camera, row) for camera in CAMERAS}
        return raw_sample(images, reader.states[row], prompt, chunk_size, actions, is_pad)
    sample = {
        "observation.state": torch.from_numpy(reader.states[row].astype(np.float32)),
        "action": torch.from_numpy(actions.astype(np.float32)),
        "action_is_pad": torch.from_numpy(is_pad),
        "task": prompt,
    }
    return sample


def load_episodes(
    manifest_path: Path, data_root: Path | None, interface: InterfaceSpec
) -> tuple[list[EpisodeReader], list[str]]:
    """Return a reader of the track's vectors and the instruction of every training session of a manifest."""
    manifest = DatasetManifest.load(manifest_path, root=data_root)
    readers = [manifest.reader(session, interface) for session in manifest.train]
    prompts = [manifest.instruction_for(session) for session in manifest.train]
    return readers, prompts


class D01VLADataset(torch.utils.data.Dataset):
    """Drop-in for LingBot-VLA's ``VLADataset`` that reads Platform H5 sessions.

    The constructor takes ``VLADataset``'s arguments; ``repo_id`` is the run's manifest. Unlike ``VLADataset``,
    the chunk length is the training config's ``chunk_size`` rather than a fixed 50, and a sample that fails to
    load raises instead of being replaced by a random one. ``track`` selects the benchmark track whose state and
    action vectors are read; it must match the robot config.
    """

    def __init__(
        self,
        repo_id,
        data_name,
        data_config,
        robot_config_root,
        config=None,
        tokenizer=None,
        image_processor=None,
        video_backend="torchcodec",
        chunk_size=None,
        image_size=(224, 224),
        do_nomalize=True,
        use_depth_align=False,
        track="core",
    ):
        assert tuple(image_size) == (224, 224), "Raw samples are resized to 224x224"
        assert not use_depth_align, "The depth variant is not adapted"
        self.chunk_size = int(chunk_size if chunk_size is not None else data_config.chunk_size)
        self.track = track
        # Same data_config updates as VLADataset.
        if do_nomalize:
            data_config.max_state_dim = config.max_state_dim
            data_config.max_action_dim = config.max_action_dim
            data_config.resize_imgs_with_padding = config.resize_imgs_with_padding
            data_config.tokenizer_max_length = config.tokenizer_max_length
        self.load_images = do_nomalize
        robot_config = os.path.join(robot_config_root, f"{data_name}.yaml")
        self.feature_transform = FeatureTransform(
            robot_config,
            data_config,
            tokenizer,
            image_processor,
            do_nomalize,
            chunk_size=self.chunk_size,
            use_depth_align=use_depth_align,
            norm_stats_path=data_config.norm_stats_file,
            load_image=self.load_images,
        )
        data_root = os.environ.get(DATA_ROOT_ENV)
        self.readers, self.prompts = load_episodes(
            Path(repo_id), Path(data_root) if data_root else None, interface_for_track(track)
        )
        self.index = []
        for episode, reader in enumerate(self.readers):
            for row in range(reader.num_samples):
                self.index.append((episode, row))

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, item: int) -> dict:
        episode, row = self.index[item]
        sample = episode_sample(self.readers[episode], row, self.prompts[episode], self.chunk_size, self.load_images)
        return self.feature_transform.apply(sample)


def widen_velocity_quantiles(stats: _normalize.NormStats) -> _normalize.NormStats:
    """Widen the q01-q99 range of a velocity feature's dimensions to their recorded minimum and maximum.

    Base commands are zero in most samples, so a direction used in fewer than 1% of them falls outside the 1st and
    99th percentiles and a base that rarely moves gets equal percentiles; ``bounds_99`` normalization would then
    clip or blow up its commands, as for pi0, DM0.5 and GR00T. ``meanstd`` reads neither quantile.
    """
    q01 = np.minimum(np.asarray(stats.q01), np.asarray(stats.min))
    q99 = np.maximum(np.asarray(stats.q99), np.asarray(stats.max))
    return dataclasses.replace(stats, q01=q01, q99=q99)


_REPLAY: dict[str, tuple[list[np.ndarray], list[bool]]] = {}
"""Each feature's statistics batches and whether each re-bins the histograms, read by forked replay workers."""


def _replay_running_stats(key: str, columns: slice) -> _normalize.RunningStats:
    """Return ``RunningStats`` updated with ``columns`` of every batch of ``key`` in ``_REPLAY``.

    ``RunningStats.update`` re-bins the histograms of every column when any column's minimum or maximum moves, so
    the decision comes from all of the feature's columns. Otherwise each column is updated on its own, and the
    columns' statistics equal those of one ``RunningStats`` over the whole feature.
    """
    batches, rebins = _REPLAY[key]
    stats = _normalize.RunningStats()
    for batch, rebin in zip(batches, rebins, strict=True):
        part = np.ascontiguousarray(batch[:, columns])
        if stats._count == 0:
            stats.update(part)
            continue
        # The remainder of RunningStats.update after its first batch.
        stats._max = np.maximum(stats._max, np.max(part, axis=0))
        stats._min = np.minimum(stats._min, np.min(part, axis=0))
        if rebin:
            stats._adjust_histograms()
        num_elements = part.shape[0]
        stats._count += num_elements
        batch_mean = np.mean(part, axis=0)
        batch_mean_of_squares = np.mean(part**2, axis=0)
        stats._mean += (batch_mean - stats._mean) * (num_elements / stats._count)
        stats._mean_of_squares += (batch_mean_of_squares - stats._mean_of_squares) * (num_elements / stats._count)
        stats._update_histograms(part)
    return stats


def _rebin_flags(batches: list[np.ndarray]) -> list[bool]:
    """Return, per batch, whether ``RunningStats.update`` over all columns re-bins its histograms."""
    flags = [False]
    low, high = np.min(batches[0], axis=0), np.max(batches[0], axis=0)
    for batch in batches[1:]:
        new_low, new_high = np.min(batch, axis=0), np.max(batch, axis=0)
        flags.append(bool(np.any(new_high > high) or np.any(new_low < low)))
        low, high = np.minimum(low, new_low), np.maximum(high, new_high)
    return flags


def _merge_columns(parts: list[_normalize.RunningStats]) -> _normalize.RunningStats:
    """Join ``RunningStats`` of consecutive column ranges into one over all of them."""
    merged = _normalize.RunningStats()
    merged._count = parts[0]._count
    for name in ("_mean", "_mean_of_squares", "_min", "_max"):
        setattr(merged, name, np.concatenate([getattr(part, name) for part in parts]))
    merged._histograms = [histogram for part in parts for histogram in part._histograms]
    merged._bin_edges = [edges for part in parts for edges in part._bin_edges]
    return merged


def compute_norm_stats(
    dataset: D01VLADataset, batch_size: int, processes: int = 1
) -> tuple[dict[str, _normalize.NormStats], int]:
    """Statistics of the unified state and action features, as LingBot-VLA's ``scripts/compute_norm.py`` computes them.

    ``dataset`` must be built with ``do_nomalize=False``, which returns the features before normalization. States
    are counted per sample; delta actions per chunk step, giving ``(chunk_size, dim)`` statistics; absolute actions
    only at the first step of each chunk. The statistics are updated in batches of ``batch_size`` samples in dataset
    order, as the script's unshuffled DataLoader with the training micro batch size does: the quantiles of
    ``RunningStats`` depend on the batches through its histogram bins. Base velocity features additionally get
    ``widen_velocity_quantiles``.

    The samples are read once; ``processes`` workers then update ranges of each feature's columns, which gives the
    same statistics as one process because the histogram re-binning is still decided over all columns.

    Args:
        dataset: Samples built with ``do_nomalize=False``.
        batch_size: Samples per statistics update.
        processes: Processes that update the statistics.

    Returns:
        The statistics keyed by feature, and the number of samples.
    """
    assert not dataset.load_images, "Build the dataset with do_nomalize=False"
    transform = dataset.feature_transform
    delta = transform.action_subtract_state
    velocity_keys = set()
    for group in joint_groups(dataset.track):
        if group.velocity:
            velocity_keys.update((f"observation.state.{group.name}", f"action.{group.name}"))
    keys = transform.actions + transform.states
    batches = {key: [] for key in keys}
    for start in range(0, len(dataset), batch_size):
        values = {key: [] for key in keys}
        for item in range(start, min(start + batch_size, len(dataset))):
            features = dataset[item]
            for key in transform.states:
                values[key].append(features[key].numpy().reshape(-1))
            for key in transform.actions:
                chunk = features[key].numpy()
                values[key].append(chunk.reshape(-1) if delta[key] else chunk[0])
        for key, rows in values.items():
            batches[key].append(np.stack(rows))
    tasks = []
    total_columns = sum(batches[key][0].shape[1] for key in keys)
    width = max(1, -(-total_columns // (4 * processes)))
    for key in keys:
        _REPLAY[key] = (batches[key], _rebin_flags(batches[key]))
        columns = batches[key][0].shape[1]
        tasks.extend((key, slice(start, min(start + width, columns))) for start in range(0, columns, width))
    try:
        # Forked workers read _REPLAY without copying the batches.
        with multiprocessing.get_context("fork").Pool(processes) as pool:
            parts = pool.starmap(_replay_running_stats, tasks)
    finally:
        _REPLAY.clear()
    stats = {key: _merge_columns([part for (name, _), part in zip(tasks, parts) if name == key]) for key in keys}
    norm_stats = {}
    for key, running in stats.items():
        chunk_size = dataset.chunk_size if delta.get(key, False) else None
        norm_stats[key] = running.get_statistics(chunk_size=chunk_size)
        if key in velocity_keys:
            norm_stats[key] = widen_velocity_quantiles(norm_stats[key])
    return norm_stats, len(dataset)
