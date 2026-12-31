# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Target-only limit margins at the simulation/native-control boundary."""

import math
import torch
import unittest
from pathlib import Path

from sharpa_d01.control.native_sdk.bindings import load_config
from sharpa_d01.control.target_margin import JointTargetMargin, native_target_limits


class TargetMarginTests(unittest.TestCase):
    def test_native_motor_limits_are_converted_before_applying_margin(self):
        config = load_config(Path(__file__).parents[1] / "control/native_sdk/ha12.json")
        limits = torch.deg2rad(torch.tensor([[[-180.0, 180.0]] * 66]))
        limits[0, 7, 1] = math.radians(60)
        bounds = native_target_limits(limits, config)
        expected = torch.deg2rad(torch.tensor([[0.0, 85.0], [-140.0, 0.0], [-30.0, 50.0]]))
        torch.testing.assert_close(bounds[0, [0, 1, 7]], expected)
        torch.testing.assert_close(bounds[:, 2:4], limits[:, 2:4])
        torch.testing.assert_close(limits[0, 7, 1], torch.tensor(math.radians(60)))

    def test_home_feedback_near_limit_is_inset_without_mutating_input(self):
        names = ["j1", "j2", "other"]
        limits = torch.deg2rad(torch.tensor([[[0.0, 85.0], [-140.0, 0.0], [-90.0, 90.0]]]))
        guard = JointTargetMargin(names, limits, {"j1": 0.1, "j2": 0.1})
        feedback = torch.deg2rad(torch.tensor([[0.0, 0.0193, 100.0]]))
        original = feedback.clone()
        targets = guard.apply(feedback)
        torch.testing.assert_close(targets, torch.deg2rad(torch.tensor([[0.1, -0.1, 100.0]])))
        torch.testing.assert_close(feedback, original)

    def test_per_environment_limits_and_nonfinite_native_validation(self):
        limits = torch.tensor([[[-1.0, 1.0]], [[-2.0, 2.0]]])
        guard = JointTargetMargin(["joint"], limits, {"joint": math.degrees(0.1)})
        torch.testing.assert_close(guard.apply(torch.tensor([[3.0], [-3.0]])), torch.tensor([[0.9], [-1.9]]))
        for value in (float("nan"), float("inf"), -float("inf")):
            targets = torch.full((2, 1), value)
            torch.testing.assert_close(guard.apply(targets), targets, equal_nan=True)

    def test_zero_margin_preserves_native_admission_and_rejects_exhausted_range(self):
        limits = torch.tensor([[[-1.0, 1.0]]])
        guard = JointTargetMargin(["joint"], limits, {"joint": 0})
        targets = torch.tensor([[4.0]])
        torch.testing.assert_close(guard.apply(targets), targets)
        with self.assertRaisesRegex(AssertionError, "consumes the range"):
            JointTargetMargin(["joint"], limits, {"joint": math.degrees(1.0)})


if __name__ == "__main__":
    unittest.main()
