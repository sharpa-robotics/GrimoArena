# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import torch
from dataclasses import replace
from types import SimpleNamespace

import pytest
from isaaclab.envs.mdp.terminations import time_out

from isaaclab_arena.progress_tracking.completion_criteria import CompletionCriteria
from isaaclab_arena.progress_tracking.progress_tracker import ProgressTracker
from isaaclab_arena.progress_tracking.tracked_event_cfg import TrackedEventCfg
from isaaclab_arena.tasks.predicates.object_settling import ObjectInitialRestPoseRecorder
from isaaclab_arena.tasks.predicates.temporal import TrueForConsecutiveStepsCfg


def _at_start(env):
    return env.start


def _at_goal(env):
    return env.goal


def _marker(env):
    return env.marker


@pytest.mark.parametrize("reaches_goal", [True, False])
def test_resume_progress_before_success_or_timeout(reaches_goal):
    env = SimpleNamespace(
        episode_length_buf=torch.zeros(2, dtype=torch.long),
        max_episode_length=5,
        start=torch.ones(2, dtype=torch.bool),
        goal=torch.ones(2, dtype=torch.bool),
        marker=torch.ones(2, dtype=torch.bool),
    )
    tracker = ProgressTracker(
        [CompletionCriteria("goal", [_at_start, TrueForConsecutiveStepsCfg(_at_goal, 3)])],
        2,
        "cpu",
        tracked_events=[
            TrackedEventCfg("instant", [_marker]),
            TrackedEventCfg("held", [TrueForConsecutiveStepsCfg(_marker, 3)]),
        ],
    )

    def step():
        env.episode_length_buf += 1
        tracker.step(env, env.episode_length_buf)

    def play():
        trace = []
        env.goal[0] = reaches_goal
        for marker in (True, False, True):
            env.marker[0] = marker
            step()
            trace.append((tracker.save_state(0), bool(time_out(env)[0])))
            if tracker.is_complete()[0] or time_out(env)[0]:
                break
        return trace

    step()
    step()
    clock = int(env.episode_length_buf[0])
    saved = tracker.save_state(0)
    assert tracker.get_consecutive_step_summary(0)[0]["consecutive_steps"] == 1
    assert [event.name for event in saved.occurrences] == ["instant"]
    first = play()
    assert (first[-1][0].task_success, first[-1][1]) == (reaches_goal, not reaches_goal)
    assert ("held", 3) in [(event.name, event.step) for event in first[-1][0].occurrences]

    other_slot = tracker.save_state(1)
    with pytest.raises(ValueError):
        tracker.load_state(0, replace(saved, tracked_events=()))
    assert tracker.save_state(0) == first[-1][0]
    tracker.load_state(0, saved)
    env.episode_length_buf[0] = clock
    assert tracker.save_state(1) == other_slot
    assert tracker.save_state(0) == saved
    assert play() == first
    source = tracker.save_state(0)
    tracker.load_state(1, source)
    imported = tracker.save_state(1)
    assert imported.events == tuple(replace(event, env_idx=1) for event in source.events)
    assert imported.occurrences == tuple(replace(event, env_idx=1) for event in source.occurrences)
    assert tracker.save_state(0) == source


def test_restore_only_saved_rest_poses_in_selected_slot():
    recorder = ObjectInitialRestPoseRecorder(2, "cpu")
    points_W = torch.tensor([[0.1, 0.2, 0.3], [1.1, 1.2, 1.3]])
    recorder.record("cube", points_W, torch.tensor([True, True]))
    saved = recorder.save_state(0)
    recorder.reset([0])
    recorder.record("cube", points_W + 4, torch.tensor([True, False]))
    recorder.record("cup", points_W + 2, torch.tensor([True, True]))
    recorder.load_state(0, saved)
    cube_W, settled_cube = recorder.get("cube")
    cup_W, settled_cup = recorder.get("cup")
    assert torch.equal(cube_W, points_W)
    assert settled_cube.tolist() == [True, True]
    assert torch.isnan(cup_W[0]).all() and torch.equal(cup_W[1], points_W[1] + 2)
    assert settled_cup.tolist() == [False, True]
    recorder.record("cube", points_W + 6, torch.tensor([True, True]))
    assert torch.equal(recorder.get("cube")[0], points_W)
