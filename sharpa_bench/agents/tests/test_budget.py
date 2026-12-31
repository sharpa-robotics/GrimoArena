# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Accounted exploration clock regressions without starting a simulator."""
import json

import pytest

from sharpa_bench.agents import budget


def test_lanes_waits_simulation_and_cutoff(tmp_path, monkeypatch):
    now = [100.0]
    monkeypatch.setattr(budget.time, "monotonic", lambda: now[0])
    clock = budget.ExplorationBudget(tmp_path)
    clock.initialize(60)
    now[0] += 500  # cold start
    for call in "abcd":
        clock.update(call=call, active=True)
    now[0] += 10
    for call in "abcd":
        clock.update(call=call, active=False)
    now[0] += 100  # tools, including idle simulation wall time
    assert not clock.update(advance=4 * 2.5, archive=True)
    row = json.loads((tmp_path / "budget.json").read_text())
    assert row["model_seconds"] == pytest.approx(40)
    assert row["simulation_seconds"] == pytest.approx(10)
    clock.update(call="a", active=True)
    now[0] += 20
    assert clock.update(archive=True)
    assert clock.update(advance=100, archive=True)
    row = json.loads((tmp_path / "budget.json").read_text())
    assert row["model_seconds"] + row["simulation_seconds"] == pytest.approx(60)


def test_concurrent_simulation_reservations(tmp_path, monkeypatch):
    clock = budget.ExplorationBudget(tmp_path)
    clock.initialize(4)
    for i in range(4):
        monkeypatch.setattr(budget.os, "getpid", lambda i=i: i)
        assert not clock.update(reserve=1)
    monkeypatch.setattr(budget.os, "getpid", lambda: 5)
    assert clock.update(reserve=1)
    for i in range(4):
        monkeypatch.setattr(budget.os, "getpid", lambda i=i: i)
        clock.update(settled=True, archive=True)
    assert json.loads((tmp_path / "budget.json").read_text())["simulation_seconds"] == 4


def test_first_success_includes_completed_step_and_survives_resume(tmp_path):
    clock = budget.ExplorationBudget(tmp_path)
    clock.initialize(60)
    clock.update(advance=10)
    clock.update(reserve=2)
    clock.update(settled=True, success=True)
    clock.initialize(60)
    clock.update(advance=8, success=True, archive=True)
    record = json.loads((tmp_path / "budget.json").read_text())
    assert record["first_success_seconds"] == 12
    assert record["simulation_seconds"] == 20
