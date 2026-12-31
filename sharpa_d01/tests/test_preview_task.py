# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Exercise the D01 preview against Arena's real success tracker without starting a simulator."""

import torch
from types import SimpleNamespace
from unittest.mock import Mock, patch

from isaaclab_arena.tasks.task_success import TaskSuccessWindow
from sharpa_d01.preview.preview_task import PreviewTask


def _env(task=None):
    speed = torch.zeros((1, 3))
    base = SimpleNamespace(
        device="cpu",
        num_envs=1,
        step_dt=0.1,
        cfg=SimpleNamespace(d01_scene_metadata={"scene": {"task": task}}),
        arena_world=SimpleNamespace(get_root_linear_velocity_w=lambda _: speed),
        sim=Mock(),
        scene={},
    )
    return base, speed


def _slow(threshold):
    return {"predicate": "velocity_below_threshold", "subject_name": "cup", "linear_velocity_threshold": threshold}


def test_preview_ignores_deadline_but_evaluation_times_out_and_both_require_consecutive_steps():
    task = {"id": "drop", "episode_length_s": 0.3, "success": {"hold_s": 0.2, "all_of": [_slow(1)]}}
    base, velocity = _env(task)
    evaluation = TaskSuccessWindow(base, task, base.step_dt)
    trial = PreviewTask(base)
    for speed in (0, 2, 0):
        velocity[0, 0] = speed
        trial.observe_step()
        evaluation.observe_step()
    assert evaluation.timed_out and not evaluation.success
    report = trial.snapshot()
    assert "elapsed_s" not in report and "limit_s" not in report
    assert report["status"] == "running"
    assert report["stages"]["success"]["consecutive_steps"] == 1
    trial.observe_step()
    evaluation.observe_step()
    assert trial.snapshot()["status"] == "success"
    assert evaluation.timed_out and not evaluation.success
    assert task["episode_length_s"] == 0.3
    trial.reset(base)
    assert trial.snapshot()["episode"] == 2
    assert trial.snapshot()["status"] == "running"
    assert trial.snapshot()["stages"]["success"]["consecutive_steps"] == 0


def test_required_stages_count_even_if_optional_stage_never_occurs():
    task = {
        "id": "mix",
        "success": {
            "milestones": [
                {"name": "optional", "required": False, "hold_s": 0.1, "all_of": [_slow(0.1)]},
                {"name": "slow", "required": True, "hold_s": 0.1, "all_of": [_slow(2)]},
            ],
            "hold_s": 0.2,
            "all_of": [_slow(1)],
        },
    }
    base, velocity = _env(task)
    trial = PreviewTask(base)
    velocity[0, 0] = 1.5
    trial.observe_step()
    stages = trial.snapshot()["stages"]
    assert list(stages) == ["optional", "slow", "success"]
    assert stages["optional"]["status"] != "completed"
    assert stages["slow"]["status"] == "completed"
    assert stages["success"]["status"] == "active"
    velocity[0, 0] = 0.5
    trial.observe_step()
    trial.observe_step()
    result = trial.snapshot()
    assert result["score"] == 1 and result["status"] == "success"
    assert result["stages"]["success"]["status"] == "completed"
    velocity[0, 0] = 2
    trial.observe_step()
    assert trial.snapshot() == result


def test_scene_can_be_inspected_without_a_task():
    base, _ = _env()
    trial = PreviewTask(base)
    trial.observe_step()
    assert trial.snapshot()["status"] == "unscored"
    assert "stages" not in trial.snapshot()
    assert "press" not in trial.snapshot()


def test_prismatic_joint_must_cross_each_threshold_and_hold_the_final_position():
    def bound(**limits):
        return {
            "predicate": "joint_position_in_range",
            "asset_cfg": {"name": "slider", "joint_names": ["travel"]},
            **limits,
        }

    extended = bound(min_position=0.025)
    retracted = bound(max_position=0.003)
    task = {
        "id": "cycle",
        "episode_length_s": 1,
        "success": {
            "milestones": [
                {"name": "extend", "required": True, "hold_s": 0.1, "all_of": [extended]},
                {"name": "retract", "required": True, "hold_s": 0.1, "all_of": [retracted]},
                {"name": "repeat", "required": True, "hold_s": 0.1, "all_of": [extended]},
            ],
            "hold_s": 0.2,
            "all_of": [retracted],
        },
    }
    base, _ = _env(task)
    base.step_dt = 1 / 30
    measured = torch.zeros(1, 1)
    names = ["travel"]
    slider = SimpleNamespace(
        num_joints=1,
        joint_names=names,
        find_joints=Mock(return_value=([0], names)),
        data=SimpleNamespace(joint_names=names, joint_pos=SimpleNamespace(torch=measured)),
    )
    base.scene = {"slider": slider}
    base.unwrapped = SimpleNamespace(scene=SimpleNamespace(articulations=base.scene))
    with patch("sharpa_d01.preview.preview_task._joint_units", return_value={"slider": {"travel": "mm"}}):
        trial = PreviewTask(base)
        assert "25 mm" in trial.snapshot()["stage_labels"]["extend"]["rule"]

        def hold(mm, steps):
            measured.fill_(mm / 1000)
            for _ in range(steps):
                trial.observe_step()
            return trial.snapshot()

        assert hold(1, 31)["score"] == 0
        assert hold(24, 5)["score"] == 0
        assert hold(26, 10)["stages"]["retract"]["status"] == "active"
        assert hold(1, 5)["stages"]["repeat"]["status"] == "active"
        assert hold(26, 3)["stages"]["success"]["status"] == "active"
        assert hold(1, 5)["status"] == "running"
        assert hold(4, 1)["stages"]["success"]["consecutive_steps"] == 0
        assert hold(1, 6)["status"] == "success"
