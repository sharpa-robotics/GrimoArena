# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""D01 tasks: control-fault failures only, or the scene task's success block evaluated with Arena predicates."""

from __future__ import annotations

import torch

from isaaclab.managers import TerminationTermCfg

from isaaclab_arena.metrics.success_rate import SuccessRateMetric
from isaaclab_arena.tasks.no_task import NoTask
from isaaclab_arena.tasks.task_success import make_success_criteria, task_timeout_s
from isaaclab_arena.tasks.task_termination_cfg import TaskTerminationCfg
from sharpa_d01.control.actions import control_fault


def _control_fault_failures() -> dict[str, TerminationTermCfg]:
    return {"d01_control_fault": TerminationTermCfg(func=control_fault)}


def no_progress(env, max_steps: int) -> torch.Tensor:
    """Return whether each environment went ``max_steps`` control steps without completing a task stage.

    The count starts with the episode and restarts at every completed stage.
    """
    env.update_task_progress()
    last_stage_step = [max((event.step for event in events), default=0) for events in env.progress_tracker.get_events()]
    return env.episode_length_buf - torch.tensor(last_stage_step, device=env.device) >= max_steps


class D01ControlTask(NoTask):
    """No success condition; an episode ends only on a D01 control fault."""

    def get_termination_cfg(self) -> TaskTerminationCfg:
        return TaskTerminationCfg(timeout_s=None, failures=_control_fault_failures())


class D01SceneTask(D01ControlTask):
    """Succeed once the scene task's success condition has held for its hold time; time out after the episode.

    The language instruction is the task's ``instruction``, or its display name when it has none.

    Args:
        task: Validated scene task block with ``id``, ``success`` and optional ``instruction``,
            ``episode_length_s`` and ``no_progress_s``, the longest time without a newly completed stage.
        step_dt: Control step in seconds.
        record_state_trace: Keep each episode's per-step object states (sharpa_d01.evaluation.state_trace).
    """

    name = "d01_scene_task"

    def __init__(self, task: dict, step_dt: float, record_state_trace: bool = False):
        super().__init__(episode_length_s=task_timeout_s(task), task_description=task.get("instruction", task["name"]))
        self.task = task
        self.step_dt = step_dt
        self.record_state_trace = record_state_trace

    def get_termination_cfg(self) -> TaskTerminationCfg:
        failures = _control_fault_failures()
        if "no_progress_s" in self.task:
            max_steps = round(self.task["no_progress_s"] / self.step_dt)
            failures["no_progress"] = TerminationTermCfg(func=no_progress, params={"max_steps": max_steps})
        return TaskTerminationCfg(
            timeout_s=self.episode_length_s,
            success=[make_success_criteria(self.task, self.step_dt)],
            failures=failures,
        )

    def get_metrics(self):
        return [SuccessRateMetric()]

    def get_recorder_term_cfg(self):
        if not self.record_state_trace:
            return None
        from isaaclab.managers.recorder_manager import RecorderManagerBaseCfg
        from isaaclab.utils import configclass

        from sharpa_d01.evaluation.state_trace import StateTraceRecorderCfg

        @configclass
        class StateTraceRecordersCfg(RecorderManagerBaseCfg):
            d01_state_trace: StateTraceRecorderCfg = StateTraceRecorderCfg()

        return StateTraceRecordersCfg()
