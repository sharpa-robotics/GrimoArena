# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Platform H5 sessions presented to MolmoAct2's training code as a LeRobot dataset.

MolmoAct2 builds every robot training example in ``LeRobotDatasetWrapper.get`` from LeRobot frames, reads the
dataset's fps and features from ``LeRobotDatasetMetadata`` and its normalization statistics from ``meta.stats``.
``install_h5_source`` replaces only those two LeRobot classes, for the repo id of the run's source file, with
``H5LeRobotDataset`` and ``H5LeRobotMetadata``; the wrapper, the robot processor, the prompt and the collator stay
MolmoAct2's own code.

State and action vectors list the joints in ``PART_ORDER``, both arms first: MolmoAct2's pre-trained action expert
has trained output rows only for the first 14 action dimensions (the bimanual YAM arms; rows 14-31 are zero), so the
two 7-joint arms take those rows. On the mobile track the base velocity [vx, vy, wz] follows the joints, measured in
the state and commanded in the action. Actions are absolute, except the joints of the run's relative parts, whose
targets are deltas from the state of the frame the chunk starts at; base velocity commands are always absolute.
``to_molmo_order`` and ``to_benchmark_order`` convert from and to the benchmark track's order.

The frames follow LeRobot's conventions: frame ``t`` of an episode is H5 row ``t`` with the joint target of row
``t + 1`` as its ``action``, as in the GR00T conversion, so the last row, which has no target, is dropped. Delta
timestamps return the following targets, clamped to the episode's last frame and flagged in ``action_is_pad``;
camera frames are float CHW tensors in [0, 1], as LeRobot's video decoder returns them. The statistics are those
LeRobot computes for a converted dataset (``compute_episode_stats`` and ``aggregate_stats``), with the quantiles of
all frames in place of LeRobot's averaged episode quantiles unless the run asks for the latter (see
``compute_lerobot_stats``).
"""

from __future__ import annotations

import bisect
import functools
import json
import numpy as np
import os
import torch
from collections import OrderedDict
from pathlib import Path

from sharpa_policy_protocol.dataset import DatasetManifest, EpisodeReader
from sharpa_policy_protocol.spec import (
    CORE,
    D01,
    LEFT_ARM,
    LEFT_HAND,
    RIGHT_ARM,
    RIGHT_HAND,
    TORSO,
    InterfaceSpec,
    interface_for_track,
)

SUPPORTED_TRACKS = ("core", "mobile")
"""Tracks the adapter supports; MolmoAct2 writes the state into the prompt and has no tactile input."""

PART_ORDER = (LEFT_ARM, RIGHT_ARM, LEFT_HAND, RIGHT_HAND, TORSO)
"""Order of the D01 joint groups in MolmoAct2's state and action vectors; other parts of a track, the base
velocity, follow in track order."""


def part_order(interface: InterfaceSpec) -> tuple[str, ...]:
    """Return the order of a track's parts in MolmoAct2's state and action vectors."""
    extra = tuple(key for key in interface.part_keys if key not in PART_ORDER)
    order = PART_ORDER + extra
    assert sorted(order) == sorted(interface.part_keys), f"{interface.track} lacks parts of {PART_ORDER}"
    return order


@functools.cache
def _molmo_columns(track: str) -> np.ndarray:
    """Return, for each MolmoAct2 dimension, its column in the track's benchmark vector."""
    interface = interface_for_track(track)
    starts = {}
    start = 0
    for key in interface.part_keys:
        starts[key] = start
        start += D01.part(key).dim
    order = part_order(interface)
    return np.concatenate([np.arange(starts[key], starts[key] + D01.part(key).dim) for key in order])


def to_molmo_order(values: np.ndarray, interface: InterfaceSpec) -> np.ndarray:
    """Reorder the last axis of a track's benchmark state or action vectors into MolmoAct2's order."""
    return np.asarray(values)[..., _molmo_columns(interface.track)]


def to_benchmark_order(values: np.ndarray, interface: InterfaceSpec) -> np.ndarray:
    """Reorder the last axis of MolmoAct2 state or action vectors back into the track's benchmark order."""
    return np.asarray(values)[..., np.argsort(_molmo_columns(interface.track))]


def delta_mask(interface: InterfaceSpec, relative_parts: tuple[str, ...] | list[str]) -> np.ndarray:
    """Return a boolean mask over the track's benchmark action vector that is True on the joints of
    ``relative_parts``, whose targets are deltas from the current state."""
    for key in relative_parts:
        assert key in interface.part_keys and not D01.part(key).velocity, f"{key} cannot be relative"
    return np.concatenate([np.full(D01.part(key).dim, key in relative_parts) for key in interface.part_keys])


def velocity_mask(interface: InterfaceSpec) -> np.ndarray:
    """Return a boolean mask over MolmoAct2's vector that is True for velocity dimensions (the base)."""
    return to_molmo_order(~interface.position_mask(D01), interface)


SOURCE_ENV = "SHARPA_MOLMOACT2_SOURCE"
"""Environment variable naming the run's source file; DataLoader workers inherit it."""


def repo_id(track: str) -> str:
    """Return the LeRobot repo id under which a run's training sessions are presented, ``sharpa/d01_<track>``."""
    return f"sharpa/d01_{track}"


CAMERA_KEYS = {camera: f"observation.images.{camera}" for camera in CORE.camera_keys}
"""LeRobot camera feature of each D01 camera, in the order MolmoAct2 receives them: head, left wrist, right wrist."""

FPS = int(round(D01.control_hz))


def vector_names(interface: InterfaceSpec) -> list[str]:
    """Return the names of the state and action dimensions in MolmoAct2's order: joint names, then the base
    velocity components ``base_vx``, ``base_vy`` and ``base_wz`` on the mobile track."""
    names = []
    for key in part_order(interface):
        names += list(D01.part(key).joint_names)
    return names


def features(interface: InterfaceSpec) -> dict:
    """Return the LeRobot features of the presented dataset."""
    names = vector_names(interface)
    result = {
        "observation.state": {"dtype": "float32", "shape": [len(names)], "names": names},
        "action": {"dtype": "float32", "shape": [len(names)], "names": names},
    }
    for camera, key in CAMERA_KEYS.items():
        spec = D01.camera(camera)
        result[key] = {
            "dtype": "video",
            "shape": [spec.height, spec.width, 3],
            "names": ["height", "width", "channels"],
        }
    for name, dtype in (("timestamp", "float32"), ("frame_index", "int64"), ("episode_index", "int64"),
                        ("index", "int64"), ("task_index", "int64")):  # fmt: skip
        result[name] = {"dtype": dtype, "shape": [1], "names": None}
    return result


QUANTILE_MODES = ("exact", "lerobot")


def widen_velocity_quantiles(stats: dict, velocity: np.ndarray) -> dict:
    """Widen the q01-q99 range of velocity dimensions to their recorded minimum and maximum.

    Base commands are zero in most frames. MolmoAct2's q01/q99 normalization clips to [-1, 1], so a direction used
    in fewer than 1% of the frames would be clipped away, and a base that rarely moves gets equal percentiles, which
    leave the policy a single base command. Other dimensions keep their quantiles, as for pi0, DM0.5 and GR00T.

    Args:
        stats: LeRobot statistics of one feature, with ``min``, ``max``, ``q01`` and ``q99``.
        velocity: Mask of the feature's velocity dimensions.
    """
    q01 = np.array(stats["q01"], dtype=np.float32, copy=True)
    q99 = np.array(stats["q99"], dtype=np.float32, copy=True)
    q01[velocity] = np.minimum(q01[velocity], np.asarray(stats["min"], dtype=np.float32)[velocity])
    q99[velocity] = np.maximum(q99[velocity], np.asarray(stats["max"], dtype=np.float32)[velocity])
    return {**stats, "q01": q01, "q99": q99}


def compute_lerobot_stats(
    readers: list[EpisodeReader],
    quantiles: str = "exact",
    relative_parts: tuple[str, ...] | list[str] = (),
    action_horizon: int = 1,
) -> dict:
    """Return the state and action statistics in LeRobot's ``meta/stats.json`` layout, as JSON lists.

    Without ``relative_parts`` the action statistics are those of the recorded targets of every frame. With them,
    they are those of the training targets: every frame's chunk of ``action_horizon`` targets, clamped to the
    episode's last frame, with the relative joints taken as deltas from the frame's state.

    LeRobot computes per-episode statistics and aggregates them; the aggregated mean, standard deviation, minimum and
    maximum are exact, but its quantiles are the frame-weighted mean of the episode quantiles. ``quantiles="lerobot"``
    keeps those. ``"exact"`` replaces them with the quantiles of all frames: on the D01 recordings the averaged
    q01-q99 range is up to half as wide as the frames', and MolmoAct2's q01/q99 normalization clips to [-1, 1], so
    the averaged range clips about ten times as many training targets. Base velocity dimensions then get
    ``widen_velocity_quantiles``.
    """
    from lerobot.datasets.compute_stats import aggregate_stats, compute_episode_stats

    assert quantiles in QUANTILE_MODES, f"quantiles must be one of {QUANTILE_MODES}"
    interface = readers[0].interface
    specs = features(interface)
    vector_features = {key: specs[key] for key in ("observation.state", "action")}
    relative = delta_mask(interface, relative_parts)
    episode_stats = []
    frames = {key: [] for key in vector_features}
    for reader in readers:
        rows = np.arange(reader.num_samples)
        if relative.any():
            future = np.minimum(rows[:, None] + 1 + np.arange(action_horizon)[None, :], reader.num_rows - 1)
            targets = reader.actions[future] - np.where(relative, reader.states[rows], np.float32(0.0))[:, None, :]
            targets = targets.reshape(-1, targets.shape[-1])
        else:
            targets = reader.actions[rows + 1]
        data = {
            "observation.state": to_molmo_order(reader.states[rows], interface).astype(np.float32),
            "action": to_molmo_order(targets, interface).astype(np.float32),
        }
        episode_stats.append(compute_episode_stats(data, vector_features))
        for key, values in data.items():
            frames[key].append(values)
    stats = aggregate_stats(episode_stats)
    if quantiles == "exact":
        for key, values in frames.items():
            values = np.concatenate(values)
            for name in stats[key]:
                if name.startswith("q") and name[1:].isdigit():
                    stats[key][name] = np.quantile(values, int(name[1:]) / 100.0, axis=0).astype(np.float32)
    velocity = velocity_mask(interface)
    if velocity.any():
        for key in vector_features:
            stats[key] = widen_velocity_quantiles(stats[key], velocity)
    return {key: {name: np.asarray(value).tolist() for name, value in values.items()} for key, values in stats.items()}


def write_source(
    path: Path,
    manifest_path: Path,
    data_root: Path | None,
    quantiles: str = "exact",
    track: str = "core",
    relative_parts: tuple[str, ...] | list[str] = (),
    action_horizon: int = 1,
) -> dict:
    """Write the run's source file: track, relative parts, manifest, episode lengths and instructions, and the
    statistics of the training targets."""
    assert track in SUPPORTED_TRACKS, f"MolmoAct2 is adapted for the {SUPPORTED_TRACKS} tracks, not {track!r}"
    interface = interface_for_track(track)
    manifest = DatasetManifest.load(manifest_path, root=data_root)
    readers = [manifest.reader(session, interface) for session in manifest.train]
    instructions = [manifest.instruction_for(session) for session in manifest.train]
    tasks = sorted(set(instructions))
    source = {
        "repo_id": repo_id(track),
        "track": track,
        "relative_parts": list(relative_parts),
        "manifest": str(manifest_path),
        "data_root": None if data_root is None else str(data_root),
        "tasks": tasks,
        "episodes": [
            {"session": session, "length": reader.num_samples, "task_index": tasks.index(instruction)}
            for session, reader, instruction in zip(manifest.train, readers, instructions)
        ],
        "quantiles": quantiles,
        "stats": compute_lerobot_stats(readers, quantiles, relative_parts, action_horizon),
    }
    for reader in readers:
        reader.close()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(source) + "\n")
    return source


def load_source() -> dict:
    """Return the run's source file named by ``SOURCE_ENV``."""
    path = os.environ.get(SOURCE_ENV)
    assert path, f"{SOURCE_ENV} is not set"
    return json.loads(Path(path).read_text())


MAX_OPEN_READERS = 64
"""Episode readers each dataset copy (one per DataLoader worker) keeps; beyond this the least recently used is closed.
A reader holds its whole episode's states, actions and tactile arrays, so a worker that kept every reader would grow
to the full dataset in host memory."""


class H5LeRobotMetadata:
    """Stands in for ``LeRobotDatasetMetadata`` of the run's repo id: fps, features, episodes and statistics."""

    def __init__(self, repo_id: str, root=None, revision=None, **kwargs):
        source = load_source()
        assert repo_id == source["repo_id"], f"{repo_id} is not the run's repo id {source['repo_id']}"
        self.repo_id = repo_id
        self.root = Path(source["manifest"]).parent
        self.revision = None
        self.fps = FPS
        # Source files written before the mobile track hold core data and no track.
        self.interface = interface_for_track(source.get("track", "core"))
        self.features = features(self.interface)
        self.tasks = list(source["tasks"])
        self.episodes = []
        start = 0
        for index, episode in enumerate(source["episodes"]):
            length = int(episode["length"])
            self.episodes.append({
                "episode_index": index,
                "length": length,
                "dataset_from_index": start,
                "dataset_to_index": start + length,
                "tasks": [self.tasks[episode["task_index"]]],
                "task_index": int(episode["task_index"]),
                "session": episode["session"],
            })
            start += length
        self.total_episodes = len(self.episodes)
        self.total_frames = start
        self.total_tasks = len(self.tasks)
        self.stats = {
            key: {
                name: np.asarray(value, dtype=np.float32 if name != "count" else np.int64)
                for name, value in values.items()
            }
            for key, values in source["stats"].items()
        }
        self._source = source

    @property
    def camera_keys(self) -> list[str]:
        return [key for key, spec in self.features.items() if spec["dtype"] in ("video", "image")]

    @property
    def video_keys(self) -> list[str]:
        return [key for key, spec in self.features.items() if spec["dtype"] == "video"]


class H5LeRobotDataset(torch.utils.data.Dataset):
    """Stands in for ``LeRobotDataset`` of the run's repo id, with LeRobot's frame layout and delta-timestamp padding.

    The constructor takes ``LeRobotDataset``'s arguments; episodes are opened lazily, so the dataset is cheap to build
    in every DataLoader worker.
    """

    def __init__(
        self,
        repo_id: str,
        root=None,
        episodes=None,
        image_transforms=None,
        delta_timestamps: dict[str, list[float]] | None = None,
        tolerance_s: float = 1e-4,
        revision=None,
        download_videos: bool = True,
        video_backend=None,
        **kwargs,
    ):
        assert episodes is None, "Episode subsets of the H5 source are not supported"
        assert image_transforms is None, "LeRobot image transforms are not used by MolmoAct2"
        self.meta = H5LeRobotMetadata(repo_id)
        self.repo_id = repo_id
        self.root = self.meta.root
        self.revision = None
        self.episodes = None
        self.delta_timestamps = delta_timestamps
        self.delta_indices = None
        if delta_timestamps:
            self.delta_indices = {
                key: [int(round(t * self.meta.fps)) for t in timestamps] for key, timestamps in delta_timestamps.items()
            }
            assert set(self.delta_indices) <= {
                "action"
            }, f"Only action history is supported: {list(self.delta_indices)}"
        source = self.meta._source
        manifest = DatasetManifest.load(source["manifest"], root=source["data_root"])
        self._manifest = manifest
        self._sessions = [episode["session"] for episode in source["episodes"]]
        self._interface = self.meta.interface
        # Source files written before relative parts existed hold absolute actions only.
        self._delta = to_molmo_order(delta_mask(self._interface, source.get("relative_parts", [])), self._interface)
        self._starts = [episode["dataset_from_index"] for episode in self.meta.episodes]
        self._readers: OrderedDict[int, EpisodeReader] = OrderedDict()

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_readers"] = OrderedDict()
        return state

    def __len__(self) -> int:
        return self.meta.total_frames

    @property
    def num_frames(self) -> int:
        return self.meta.total_frames

    @property
    def num_episodes(self) -> int:
        return self.meta.total_episodes

    def _reader(self, episode: int) -> EpisodeReader:
        reader = self._readers.get(episode)
        if reader is not None:
            self._readers.move_to_end(episode)
            return reader
        reader = self._manifest.reader(self._sessions[episode], self._interface)
        assert reader.num_samples == self.meta.episodes[episode]["length"], f"{self._sessions[episode]} changed"
        self._readers[episode] = reader
        while len(self._readers) > MAX_OPEN_READERS:
            _, evicted = self._readers.popitem(last=False)
            evicted.close()
        return reader

    def __getitem__(self, idx: int) -> dict:
        assert 0 <= idx < len(self), f"Index {idx} out of range"
        episode = bisect.bisect_right(self._starts, idx) - 1
        info = self.meta.episodes[episode]
        row = idx - info["dataset_from_index"]
        length = info["length"]
        reader = self._reader(episode)
        state = to_molmo_order(reader.states[row], self._interface).astype(np.float32)
        # Relative joints are deltas from the state of this frame, which every target of its chunk shares.
        offset = np.where(self._delta, state, np.float32(0.0))
        action = to_molmo_order(reader.actions[row + 1], self._interface).astype(np.float32) - offset
        item = {
            "observation.state": torch.from_numpy(state),
            "action": torch.from_numpy(action),
            "timestamp": torch.tensor(row / self.meta.fps, dtype=torch.float32),
            "frame_index": torch.tensor(row, dtype=torch.int64),
            "episode_index": torch.tensor(episode, dtype=torch.int64),
            "index": torch.tensor(idx, dtype=torch.int64),
            "task_index": torch.tensor(info["task_index"], dtype=torch.int64),
        }
        for key, deltas in (self.delta_indices or {}).items():
            frames = row + np.asarray(deltas)
            item[f"{key}_is_pad"] = torch.from_numpy((frames < 0) | (frames >= length))
            frames = np.clip(frames, 0, length - 1)
            targets = to_molmo_order(reader.actions[frames + 1], self._interface).astype(np.float32) - offset
            item[key] = torch.from_numpy(targets)
        for camera, key in CAMERA_KEYS.items():
            # Decoded images may be read-only views; torch requires a writable buffer.
            rgb = np.array(reader.image(camera, row))
            item[key] = torch.from_numpy(rgb).permute(2, 0, 1).to(torch.float32) / 255.0
        item["task"] = info["tasks"][0]
        return item


class _SourceMarker:
    """Pickled with every LeRobotDatasetWrapper so that unpickling it in a spawned worker installs the H5 source."""

    def __reduce__(self):
        return (_restore_source_marker, ())


def _restore_source_marker() -> _SourceMarker:
    install_h5_source()
    return _SourceMarker()


def install_h5_source() -> None:
    """Route MolmoAct2's LeRobot dataset and metadata construction for the run's repo id to the H5 source.

    Other repo ids keep LeRobot's classes. MolmoAct2 starts DataLoader workers with ``spawn``; the wrappers carry a
    marker whose unpickling repeats this installation in each worker before any dataset is reopened there.
    """
    import olmo.data.lerobot_wrapper as wrapper_module

    if getattr(wrapper_module, "_sharpa_h5_source_installed", False):
        return
    repo_id = load_source()["repo_id"]
    lerobot_dataset = wrapper_module._MolmoLeRobotDataset
    lerobot_metadata = wrapper_module.LeRobotDatasetMetadata

    def dataset(*args, **kwargs):
        requested = kwargs.get("repo_id", args[0] if args else None)
        if requested == repo_id:
            kwargs.pop("repo_id", None)
            return H5LeRobotDataset(repo_id, *args[1:], **kwargs)
        return lerobot_dataset(*args, **kwargs)

    def metadata(*args, **kwargs):
        requested = kwargs.get("repo_id", args[0] if args else None)
        if requested == repo_id:
            return H5LeRobotMetadata(repo_id)
        return lerobot_metadata(*args, **kwargs)

    wrapper_module._MolmoLeRobotDataset = dataset
    wrapper_module.LeRobotDatasetMetadata = metadata
    try:
        import launch_scripts.lerobot_utils.stats as stats_module
    except ImportError:
        stats_module = None
    if stats_module is not None:
        stats_module.LeRobotDatasetMetadata = metadata

    wrapper_class = wrapper_module.LeRobotDatasetWrapper
    original_getstate = wrapper_class.__getstate__

    def __getstate__(self):
        state = original_getstate(self)
        state["_sharpa_h5_source"] = _SourceMarker()
        return state

    wrapper_class.__getstate__ = __getstate__
    wrapper_module._sharpa_h5_source_installed = True
