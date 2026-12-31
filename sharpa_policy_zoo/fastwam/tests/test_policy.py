# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np

import pytest

from sharpa_policy_zoo.fastwam.data import Normalization
from sharpa_policy_zoo.fastwam.policy import PolicyAdapter
from sharpa_policy_zoo.fastwam.spec import CAMERAS, action_frames, state_vector


def normalization():
    return Normalization({
        "action_mode": "arm_hand_delta_torso_absolute",
        "std_reg": 1e-8,
        "state": {"mean": [0] * 66, "std": [1] * 66},
        "action": {"mean": [0] * 66, "std": [1] * 66},
    })


def frame(env):
    return {
        "schema_version": "sharpa.v1",
        "env_idx": env,
        "instruction": "pick the cup",
        "state": action_frames(np.ones((1, 66), np.float32) * env)[0],
        "vision": {c["key"]: {"color": np.zeros((c["height"], c["width"], 3), np.uint8)} for c in CAMERAS},
    }


def hello():
    return {
        "schema_version": "sharpa.v1",
        "embodiment": "sharpa_d01",
        "track": "core",
        "num_envs": 2,
        "control_hz": 30,
    }


def test_no_backend_cannot_emit_commands():
    adapter = PolicyAdapter(normalization())
    adapter.hello(hello())
    adapter.update_obs([frame(0)])
    with pytest.raises(RuntimeError, match="No model"):
        adapter.get_action([0])


def test_protocol_per_environment_reset_and_joint_reconstruction():
    class ArithmeticFixture:
        # Numerical fixture, not a learned policy or model.
        def predict(self, observation, state):
            return np.full((32, 66), 0.2, np.float32)

    adapter = PolicyAdapter(normalization(), ArithmeticFixture(), execute_steps=10)
    assert adapter.hello(hello())["action_horizon"] == 10
    adapter.update_obs([frame(0), frame(1)])
    chunk = adapter.get_action([1])[0]
    result = state_vector(chunk[0])
    np.testing.assert_allclose(result[:58], 1.2, atol=1e-6)
    np.testing.assert_allclose(result[58:], 0.2, atol=1e-6)
    adapter.reset([0])
    assert len(adapter.get_action([1])[0]) == 10
    with pytest.raises(RuntimeError, match="new observation"):
        adapter.get_action([0])


@pytest.mark.parametrize(
    "field,value",
    [
        ("track", "mobile"),
        ("track", "tactile"),
        ("control_hz", 50),
        ("num_envs", 0),
        ("schema_version", "old"),
    ],
)
def test_handshake_rejects_unimplemented_contracts(field, value):
    request = hello()
    request[field] = value
    with pytest.raises(ValueError):
        PolicyAdapter(normalization()).hello(request)


def test_nonfinite_and_wrong_hand_shape_rejected():
    adapter = PolicyAdapter(normalization())
    adapter.hello(hello())
    bad = frame(0)
    bad["state"]["left_ee_joint_state"] = np.zeros(1, np.float32)
    with pytest.raises(ValueError):
        adapter.update_obs([bad])
