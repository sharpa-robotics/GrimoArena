# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import pytest
from phoenix_d01 import gpu

GIB = 1 << 30


@pytest.mark.parametrize(
    "memory_gib, local_world, expected",
    [(256, 8, 2), (251, 8, 2), (1024, 8, 8), (1000, 8, 8), (2048, 8, 8), (64, 8, 1), (1024, 4, 4)],
)
def test_host_load_slots_follow_host_memory(monkeypatch, memory_gib, local_world, expected):
    monkeypatch.delenv("PHOENIX_LOAD_SLOTS", raising=False)
    monkeypatch.setenv("LOCAL_WORLD_SIZE", str(local_world))
    monkeypatch.setattr(gpu, "host_memory_bytes", lambda: memory_gib * GIB)
    assert gpu.host_load_slots() == expected


def test_host_load_slots_explicit_override(monkeypatch):
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "8")
    monkeypatch.setattr(gpu, "host_memory_bytes", lambda: 1024 * GIB)
    monkeypatch.setenv("PHOENIX_LOAD_SLOTS", "3")
    assert gpu.host_load_slots() == 3
    monkeypatch.setenv("PHOENIX_LOAD_SLOTS", "0")
    with pytest.raises(AssertionError):
        gpu.host_load_slots()


def test_host_memory_bytes_is_positive():
    assert gpu.host_memory_bytes() > 0
