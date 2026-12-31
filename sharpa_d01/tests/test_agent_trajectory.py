# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for task-independent D01 actions, recording, replay and physical acceptance."""

import json
import numpy as np
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from sharpa_d01.examples.generate_trajectories import _load_commands, _read_plan, _write_trial
from sharpa_d01.interface.kinematics import PART_JOINTS
from sharpa_d01.interface.local import LocalAgent
from sharpa_d01.interface.messages import RobotAction
from sharpa_d01.interface.trajectory import PhysicsAudit, count_presses, interpolate, split_targets, vector
from sharpa_d01.robot.joints import MOTION_JOINTS


def test_agent_actions_preserve_joint_order_and_reject_unsupported_parts():
    interface = Mock()
    agent = LocalAgent(interface)
    agent.send_action(RobotAction(left_hand=np.linspace(0, 0.5, 22)))
    targets = interface.send_targets.call_args.args[0]
    assert set(targets) == {"left_hand"}
    np.testing.assert_allclose(targets["left_hand"], np.linspace(0, 0.5, 22))
    for action in (
        RobotAction(),
        RobotAction(right_arm=[0] * 6),
        RobotAction(torso=[np.nan] * 8),
        RobotAction(chassis=[1, 0, 0]),
    ):
        with pytest.raises(ValueError):
            agent.send_action(action)
    assert interface.send_targets.call_count == 1
    interface.step.assert_not_called()


def test_joint_interpolation_is_bounded_and_preserves_other_groups():
    initial = split_targets(np.zeros(66))
    assert [name for names in PART_JOINTS.values() for name in names] == MOTION_JOINTS
    q = list(interpolate(initial, {"right_arm": np.ones(7)}, 0.1, 1 / 30))
    rows = np.stack([vector(initial), *map(vector, q)])
    np.testing.assert_equal(rows[-1, 15:22], 1)
    assert not rows[:, :15].any() and not rows[:, 22:].any()
    assert np.max(abs(np.diff(rows, axis=0))) * 30 <= 2.15
    for targets in ({"object": [0]}, {"left_arm": [0, 1]}, {"torso": [np.inf] * 8}):
        with pytest.raises(ValueError):
            list(interpolate(initial, targets, 1, 1 / 30))


def test_contact_requires_press_and_free_rebound_for_each_cycle():
    cycle = [0.011] * 4 + [0.0007] * 4
    contacts = [True] * 4 + [False] * 4
    assert count_presses(cycle * 2, contacts * 2, (0, 0.013), 1 / 30) == 2
    assert count_presses(cycle, [False] * 8, (0, 0.013), 1 / 30) == 0
    assert count_presses(cycle, [True] * 8, (0, 0.013), 1 / 30) == 0
    assert count_presses(cycle, contacts, (0, 0.013), 0.01) == 0


def test_audit_rejects_external_inputs_without_mutating_them():
    audit = PhysicsAudit.__new__(PhysicsAudit)
    audit.scene_bodies = np.array([True, False, True])
    audit.scene_dofs = np.array([False, True])
    audit.d = SimpleNamespace(qfrc_applied=np.array([2.0, 0.0]), xfrc_applied=np.zeros((3, 6)))
    audit.check_inputs()
    audit.d.qfrc_applied[1] = 0.01
    with pytest.raises(RuntimeError, match="External force"):
        audit.check_inputs()
    assert audit.d.qfrc_applied[1] == 0.01
    audit.d.qfrc_applied[1] = 0
    audit.d.xfrc_applied[2, 4] = np.nan
    with pytest.raises(RuntimeError, match="External force"):
        audit.check_inputs()


def test_free_plan_recording_replays_targets_only(tmp_path):
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps([{"seconds": 0.3, "positions": {"object": [1]}}]))
    with pytest.raises(ValueError):
        _read_plan(plan)
    plan.write_text(json.dumps([{"seconds": 0.3, "positions": {"right_arm": [0.1] * 7}}]))
    agent = Mock()
    agent.get_task_progress.return_value = None
    rollout = SimpleNamespace(
        agent=agent,
        dt=1 / 30,
        commands=[np.zeros(66)],
        measured=[np.ones(66)],
        contacts=[False],
        travel=[0.0],
        tips_W=[[0, 0, 0]],
        stages=["settle"],
    )
    metadata = {"seed": 1, "scene_sha256": "test", "goal": {"waypoints": _read_plan(plan)}}
    assert _write_trial(tmp_path, rollout, metadata) == "unscored"
    path = tmp_path / "trial_1_unscored.npz"
    record, targets, stages = _load_commands(path, "test")
    assert record["task"] is None and record["action"]["passed"] is None
    assert stages.tolist() == ["settle"]
    assert not targets.any()
    with pytest.raises(ValueError, match="scene"):
        _load_commands(path, "other")
