# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""FastWAM window access backed by the public benchmark EpisodeReader."""

import numpy as np
from collections import OrderedDict
from pathlib import Path

from sharpa_policy_protocol.dataset import EpisodeReader
from sharpa_policy_protocol.spec import D01, interface_for_track

PART_PATHS = (
    ("left_arm", "left_arm/joint/position"),
    ("left_hand", "left_hand/joint/position"),
    ("right_arm", "right_arm/joint/position"),
    ("right_hand", "right_hand/joint/position"),
    ("torso", "torso/position"),
)
STREAMS = ("binocular", "wrist_left", "wrist_right")
MAX_OPEN_H5 = 32
_OPEN_EPISODES = OrderedDict()


def causal_indices(times, queries, max_age):
    times = np.asarray(times, dtype=np.float64)
    queries = np.asarray(queries, dtype=np.float64)
    if times.ndim != 1 or not len(times) or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("Sensor timestamps must be finite and strictly increasing")
    index = np.searchsorted(times, queries + 1e-8, side="right") - 1
    valid = index >= 0
    age = queries - times[np.maximum(index, 0)]
    valid &= (age >= -1e-8) & (age <= max_age + 1e-8)
    return np.maximum(index, 0), valid


class Episode:
    """Keep native state/action semantics and bound lazily opened image handles."""

    def __init__(self, path, *, track="core", end_row=None):
        self.path = Path(path)
        self.track = track
        self.interface = interface_for_track(track)
        self.dim = self.interface.dim(D01)
        self.reader = EpisodeReader(self.path, interface=self.interface, end_row=end_row)
        if self.reader.num_rows < 2:
            raise ValueError("An episode needs an initial boundary and a future action")
        if not np.isfinite(self.reader.states).all() or not np.isfinite(self.reader.actions).all():
            raise ValueError("Recording contains non-finite state/actions")
        # A core-only policy cannot reproduce a demonstration with commanded chassis motion.
        if track == "core":
            import h5py

            with h5py.File(self.path, "r") as stream:
                if "action/chassis/vel" in stream and np.any(np.abs(stream["action/chassis/vel"][:]) > 1e-6):
                    raise ValueError("Moving-chassis demonstrations require track=mobile")
        self.num_rows = self.reader.num_rows

    @property
    def states(self):
        return self.reader.states

    @property
    def actions(self):
        return self.reader.actions

    @property
    def _handle(self):
        return self.reader._file

    def sample_rows(self, horizon=32, full_chunks_only=False):
        return range(max(self.num_rows - (horizon if full_chunks_only else 1), 0))

    def action_chunk(self, row, horizon=32):
        return self.reader.action_chunk(row, horizon)

    def image(self, camera, row):
        _OPEN_EPISODES[id(self)] = self
        _OPEN_EPISODES.move_to_end(id(self))
        while len(_OPEN_EPISODES) > MAX_OPEN_H5:
            _, episode = _OPEN_EPISODES.popitem(last=False)
            episode.reader.close()
        return self.reader.image(camera, row)

    def close(self):
        _OPEN_EPISODES.pop(id(self), None)
        self.reader.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
