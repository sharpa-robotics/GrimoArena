# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from collections import OrderedDict
from types import SimpleNamespace

from sharpa_policy_zoo.molmoact2 import data


class _Reader:
    num_samples = 10

    def __init__(self):
        self.closed = False

    def close(self):
        self.closed = True


def test_dataset_closes_the_least_recently_used_reader(monkeypatch):
    monkeypatch.setattr(data, "MAX_OPEN_READERS", 2)
    opened = []

    def open_reader(session, interface):
        reader = _Reader()
        opened.append((session, reader))
        return reader

    dataset = object.__new__(data.H5LeRobotDataset)
    dataset.meta = SimpleNamespace(episodes=[{"length": 10}] * 3)
    dataset._sessions = ["a", "b", "c"]
    dataset._interface = None
    dataset._manifest = SimpleNamespace(reader=open_reader)
    dataset._readers = OrderedDict()

    first = dataset._reader(0)
    dataset._reader(1)
    assert dataset._reader(0) is first
    dataset._reader(2)

    assert list(dataset._readers) == [0, 2]
    assert [(session, reader.closed) for session, reader in opened] == [("a", False), ("b", True), ("c", False)]
    dataset._reader(1)
    assert [session for session, _ in opened] == ["a", "b", "c", "b"]
