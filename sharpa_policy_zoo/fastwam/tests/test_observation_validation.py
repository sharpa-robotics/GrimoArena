# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Reject invalid batches without partially advancing per-environment observations."""

import copy
import numpy as np

import pytest

from sharpa_policy_zoo.fastwam.data import Normalization
from sharpa_policy_zoo.fastwam.policy import PolicyAdapter
from sharpa_policy_zoo.fastwam.spec import CAMERAS, action_frames


def mobile_policy():
    stats = {
        "track": "mobile",
        "action_mode": "arm_hand_delta_torso_base_absolute",
        "std_reg": 1e-8,
        "state": {"mean": [0] * 69, "std": [1] * 69},
        "action": {"mean": [0] * 69, "std": [1] * 69},
    }
    policy = PolicyAdapter(Normalization(stats))
    policy.hello(
        {"schema_version": "sharpa.v1", "embodiment": "sharpa_d01", "track": "mobile", "num_envs": 2, "control_hz": 30}
    )
    return policy


def observation(env, value):
    return {
        "schema_version": "sharpa.v1",
        "env_idx": env,
        "instruction": "push the chair",
        "state": action_frames(np.full((1, 69), value, np.float32), "mobile")[0],
        "vision": {c["key"]: {"color": np.zeros((c["height"], c["width"], 3), np.uint8)} for c in CAMERAS},
    }


def test_bad_second_frame_does_not_replace_first_environments_anchor():
    policy = mobile_policy()
    policy.update_obs([observation(0, 1), observation(1, 2)])
    invalid = observation(1, 9)
    invalid["instruction"] = ""
    with pytest.raises(ValueError):
        policy.update_obs([observation(0, 99), invalid])
    np.testing.assert_array_equal(policy.latest[0]["state"]["left_arm_joint_state"], np.full(7, 1))


def test_saved_observation_owns_its_arrays():
    policy = mobile_policy()
    original = observation(0, 3)
    expected = copy.deepcopy(original)
    policy.update_obs([original])
    original["state"]["base_velocity"][:] = 123
    np.testing.assert_array_equal(policy.latest[0]["state"]["base_velocity"], expected["state"]["base_velocity"])


@pytest.mark.parametrize("shape,value", [((32, 66), 0), ((32, 69), np.nan), ((32, 69), np.inf)])
def test_invalid_model_output_never_becomes_an_action_frame(shape, value):
    policy = mobile_policy()
    policy.update_obs([observation(0, 3)])

    class Backend:
        def predict(self, frame, state):
            return np.full(shape, value, np.float32)

    policy.backend = Backend()
    with pytest.raises(ValueError, match="Backend output"):
        policy.get_action([0])
