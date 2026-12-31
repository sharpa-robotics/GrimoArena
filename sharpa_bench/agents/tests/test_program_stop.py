# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Tests of agent programs that stop before their episode ends, run without the sandbox and the upstream runtimes."""

import json
import numpy as np
import sys

import pytest

from sharpa_bench.agents.artifact import freeze
from sharpa_bench.agents.model import AgentProgramModel, ProgramStopped
from sharpa_policy_protocol.spec import D01, MOBILE, SCHEMA_VERSION

WORKER = """
import json, sys
def call(name, **arguments):
    print(json.dumps({"id": 1, "name": name, "arguments": arguments}), flush=True)
    return json.loads(sys.stdin.readline())["result"]
"""
STEP_THEN_EXIT = """
targets = call("get_robot_state")["state"]
targets["left_arm_joint_state"] = [0.5] * 7
targets["base_velocity"] = [1, 0, 0]
call("step", targets=targets)
"""


class DirectProgram(AgentProgramModel):
    """Run the program with this interpreter instead of the sandboxed runtime."""

    name = "aspire"
    entrypoint = "code.py"

    def command(self):
        return [sys.executable, "-c", WORKER + self.program.read_text()]


def _model(tmp_path, source, hold_after_stop=True):
    candidate = tmp_path / "code.py"
    candidate.write_text(source)
    freeze(candidate, tmp_path / "artifact", "aspire", "mobile", "T21")
    model = DirectProgram(tmp_path / "artifact", tmp_path, hold_after_stop)
    model.hello(dict(schema_version=SCHEMA_VERSION, embodiment=D01.name, track="mobile", num_envs=1, control_hz=30))
    return model


def _act(model, position=0.0):
    """Return the targets for one observation whose joints and base velocity all read ``position``."""
    state = MOBILE.split(np.full(69, position, dtype=np.float32), D01)
    model.update_obs([dict(env_idx=0, instruction="test", state=state, vision={})])
    [[targets]] = model.get_action([0])
    return json.loads(json.dumps(targets))


def test_the_robot_holds_the_last_targets_of_a_program_that_exits(tmp_path):
    model = _model(tmp_path, STEP_THEN_EXIT)
    assert _act(model)["base_velocity"] == [1, 0, 0]
    for position in (0.1, 0.2):
        held = _act(model, position)
        assert held["left_arm_joint_state"] == [0.5] * 7 and held["base_velocity"] == [0, 0, 0]
    model.reset([0])
    assert _act(model)["base_velocity"] == [1, 0, 0], "A reset starts the program again"
    model.reset([0])


@pytest.mark.parametrize(
    "source",
    [
        "call('get_robot_state'); raise ValueError('no cup found')",
        "call('step', targets={'left_arm_joint_state': [0] * 7})",
        "call('unknown_tool')",
    ],
)
def test_a_program_that_fails_before_its_first_step_holds_the_measured_pose(tmp_path, source):
    held = _act(_model(tmp_path, source), 0.25)
    assert held["right_arm_joint_state"] == [0.25] * 7 and held["base_velocity"] == [0, 0, 0]


def test_a_program_that_never_starts_is_an_error(tmp_path):
    model = _model(tmp_path, "raise SystemExit(3)")
    with pytest.raises(ProgramStopped, match="code 3"):
        _act(model)


def test_development_reports_a_stopped_program(tmp_path):
    model = _model(tmp_path, STEP_THEN_EXIT, hold_after_stop=False)
    _act(model)
    with pytest.raises(ProgramStopped, match="exited before the episode ended"):
        _act(model)
