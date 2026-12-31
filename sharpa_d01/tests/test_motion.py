# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""CPU tests for phase boundaries, independent reset clocks and initial continuity."""

import math
import torch
import unittest

from sharpa_d01.examples.motion import WholeBodyTrajectory
from sharpa_d01.robot.joints import POSITION_JOINTS


class MotionTests(unittest.TestCase):
    def setUp(self):
        self.baseline = torch.zeros(3, len(POSITION_JOINTS))
        self.motion = WholeBodyTrajectory(self.baseline)

    def test_invalid_motion_durations(self):
        for kwargs in ({"transition": float("nan")}, {"hold": float("inf")}, {"settle": -1}):
            with self.assertRaises(ValueError):
                WholeBodyTrajectory(self.baseline, **kwargs)

    def test_stage_endpoints(self):
        for time, expected in (
            (2, self.baseline),
            (6, self.motion.raised),
            (10, self.motion.thumb),
            (12, self.motion.thumb),
            (16, self.baseline),
            (18, self.baseline),
        ):
            actions = self.motion.actions(torch.full((3,), float(time)))
            torch.testing.assert_close(actions[:, :-4], expected)
            self.assertEqual(actions.shape, (3, 79))
            self.assertTrue(torch.equal(actions[:, -4:], torch.zeros(3, 4)))

    def test_hand_amplitude_keeps_body_reference(self):
        from sharpa_d01.examples.motion import BODY_TARGETS, HAND_TARGETS
        from sharpa_d01.robot.joints import HAND_JOINTS

        half = WholeBodyTrajectory(self.baseline, hand_scale=0.5)
        for i, name in enumerate(POSITION_JOINTS):
            if name in HAND_JOINTS:
                self.assertAlmostEqual(float(self.motion.thumb[0, i]), HAND_TARGETS[name], places=6)
                self.assertAlmostEqual(float(half.thumb[0, i]), HAND_TARGETS[name] * 0.5, places=6)
            if name in BODY_TARGETS:
                self.assertAlmostEqual(float(half.thumb[0, i]), BODY_TARGETS[name], places=6)

    def test_default_gesture_matches_mujoco_whole_body_reference(self):
        # Named reference targets catch swapped joints, reversed signs and reduced default amplitude.
        expected_hand_degrees = {
            "thumb_CMC_FE": 8,
            "thumb_CMC_AA": -15,
            "thumb_MCP_FE": -17,
            "thumb_MCP_AA": -4,
            "thumb_IP": 12,
            "index_MCP_FE": 65,
            "index_MCP_AA": 0,
            "index_PIP": 75,
            "index_DIP": 55,
            "middle_MCP_FE": 70,
            "middle_MCP_AA": 0,
            "middle_PIP": 80,
            "middle_DIP": 60,
            "ring_MCP_FE": 70,
            "ring_MCP_AA": 0,
            "ring_PIP": 80,
            "ring_DIP": 60,
            "pinky_CMC": 5,
            "pinky_MCP_FE": 65,
            "pinky_MCP_AA": 0,
            "pinky_PIP": 75,
            "pinky_DIP": 55,
        }
        actions = self.motion.actions(torch.full((3,), 10.0))
        for side in ("left", "right"):
            for suffix, degrees in expected_hand_degrees.items():
                name = f"{side}_{suffix}"
                index = POSITION_JOINTS.index(name)
                with self.subTest(joint=name):
                    torch.testing.assert_close(actions[:, index], torch.full((3,), math.radians(degrees)))

    def test_independent_reset_and_repetition(self):
        before = self.motion.actions(torch.tensor([10.0, 10.0, 10.0]))
        after = self.motion.actions(torch.tensor([0.0, 10.0, 10.0]))
        torch.testing.assert_close(after[1:], before[1:])
        torch.testing.assert_close(after[0], torch.zeros(79))
        torch.testing.assert_close(self.motion.actions(torch.tensor([6.0, 22.0, 38.0]))[:, :-4], self.motion.raised)

    def test_stagger_delays_without_jumping(self):
        motion = WholeBodyTrajectory(self.baseline, stagger=True)
        self.assertTrue(torch.equal(motion.actions(torch.zeros(3)), torch.zeros(3, 79)))
        actions = motion.actions(torch.full((3,), 6.0))
        torch.testing.assert_close(actions[0, :-4], motion.raised[0])
        torch.testing.assert_close(actions[1:], torch.zeros(2, 79))


class DiagnosticTests(unittest.TestCase):
    def test_nonfinite_report_is_json_serializable(self):
        import json

        from sharpa_d01.benchmarks.diagnostics import json_finite

        value = {"health": {"passed": False, "error": float("nan")}, "positions": [[0.0, float("inf"), -float("inf")]]}
        encoded = json.dumps(json_finite(value), allow_nan=False)
        self.assertEqual(
            json.loads(encoded),
            {
                "health": {"passed": False, "error": None},
                "positions": [[0.0, None, None]],
            },
        )


if __name__ == "__main__":
    unittest.main()
