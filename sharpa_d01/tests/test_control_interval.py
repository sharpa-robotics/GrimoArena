# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""GPU simulation intervals, reference-path protection and environment-derived timing."""

import ctypes
import math
import time
import torch
import unittest
from pathlib import Path

from sharpa_d01.config import asset_path, load_robot_config
from sharpa_d01.control.model import read_model
from sharpa_d01.control.native_sdk.bindings import Config, Processor, load_config
from sharpa_d01.robot.joints import MOTION_JOINTS

DIRECTORY = Path(__file__).parents[1] / "control/native_sdk"


class ControlIntervalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = read_model(asset_path())
        config = load_robot_config()
        cls.seed = torch.tensor([[config.initial_state.joint_pos[n] for n in MOTION_JOINTS]], device="cuda:0")

    def processor(self, hz, optimized=True, count=1):
        result = Processor(
            DIRECTORY,
            self.model,
            count,
            1 / hz,
            "cuda:0",
            control_period=0.001,
            command_period=1 / hz,
            optimized=optimized,
            command_guard=True,
        )
        self.addCleanup(result.close)
        return result

    def tick(self, processor, feedback, target, frame, hz):
        mask = torch.ones(len(feedback), 5, dtype=torch.uint8, device=processor.device)
        root = torch.tensor([[0.0, 0.0, 0.0, 1.0]], device=processor.device).repeat(len(feedback), 1)
        return tuple(
            value.clone()
            for value in processor.step(
                target,
                mask,
                mask,
                feedback,
                torch.zeros_like(feedback),
                root,
                frame / hz,
            )
        )

    def test_only_input_timing_depends_on_environment_step(self):
        baseline = load_config(DIRECTORY / "ha12.json")
        for hz in (1, 5, 30, 60, 240):
            processor = self.processor(hz)
            actual = Config.from_buffer_copy(bytes(processor.config))
            for part, expected in zip(actual.parts, baseline.parts):
                self.assertAlmostEqual(part.interpolator.nominal_period, 1 / hz, places=6)
                self.assertGreaterEqual(part.interpolator.max_period, 1 / hz - 1e-7)
                part.interpolator.nominal_period = expected.interpolator.nominal_period
                part.interpolator.max_period = expected.interpolator.max_period
            self.assertEqual(bytes(actual), bytes(baseline))
            self.assertEqual(ctypes.sizeof(actual), ctypes.sizeof(baseline))
        self.assertEqual(list(baseline.parts[1].hold)[:7], [20, 20, 20, 20, 30, 30, 30])
        self.assertEqual(baseline.parts[1].interpolator.max_velocity, 10)
        self.assertEqual(baseline.parts[1].interpolator.max_acceleration, 30)
        self.assertTrue(all(value > 0 for value in baseline.arms[0].tracking_error))

    def test_smooth_reversal_and_pause_match_reference_on_gpu(self):
        for hz in (30, 60):
            fast, reference = self.processor(hz, count=16), self.processor(hz, False, count=16)
            feedback = self.seed.repeat(16, 1)
            target = feedback.clone()
            phases = torch.arange(16, device=feedback.device) / 16
            for frame in range(120):
                if frame < 50 or frame >= 90:
                    target[:, 8] = math.radians(2) * torch.sin(frame / hz * (1 + phases) * math.pi)
                    target[:, 2] = self.seed[0, 2] + math.radians(2) * math.sin(frame / hz)
                actual = self.tick(fast, feedback, target, frame, hz)
                expected = self.tick(reference, feedback, target, frame, hz)
                for a, b in zip(actual, expected):
                    torch.testing.assert_close(a, b, rtol=0, atol=0)
                self.assertTrue(torch.all(actual[3] == 0))

    def test_near_limit_ordinary_interpolation_matches_platform_without_fault(self):
        for hz in (30, 60):
            fast, reference = self.processor(hz), self.processor(hz, False)
            feedback = self.seed.clone()
            feedback[:, 14] = math.radians(20)
            target = feedback.clone()
            for frame in range(80):
                target[:, 14] = math.radians(min(20 + 1.5 * frame, 50) if frame < 22 else 45)
                target[:, 10] = math.radians(9 if frame >= 22 else 0)
                actual = self.tick(fast, feedback, target, frame, hz)
                expected = self.tick(reference, feedback, target, frame, hz)
                for a, b in zip(actual, expected):
                    torch.testing.assert_close(a, b, rtol=0, atol=0)
                self.assertTrue(torch.all(actual[3] == 0), (frame, actual[3]))

    def test_wall_clock_delays_do_not_change_simulated_motion(self):
        fast, delayed = self.processor(60), self.processor(60)
        target = self.seed.clone()
        target[:, 8] += math.radians(5)
        for frame in range(12):
            expected = self.tick(fast, self.seed, target, frame, 60)
            if frame % 3 == 0:
                time.sleep(0.02)
            actual = self.tick(delayed, self.seed, target, frame, 60)
            for a, b in zip(actual, expected):
                torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_continuous_arm_targets_during_catchup_do_not_trigger_hold(self):
        for hz in (30, 60):
            for optimized in (False, True):
                with self.subTest(hz=hz, optimized=optimized):
                    processor = self.processor(hz, optimized, count=2)
                    feedback = self.seed.repeat(2, 1)
                    target = feedback.clone()
                    for frame in range(2 * hz):
                        # Start catch-up below Hold, then move continuously at 60 degrees/s.
                        angle = math.radians(min(12 + 60 * frame / hz, 100))
                        target[0, 8] = angle
                        target[1, 15] = angle
                        position, _, _, status = self.tick(processor, feedback, target, frame, hz)
                        self.assertTrue(torch.all(status >= 0), (frame, status.tolist()))
                        self.assertTrue(torch.all((status & 0x1F) == 0), (frame, status.tolist()))
                        # Ideal tracking isolates command admission from physics and PD lag.
                        feedback = position

    def test_neck_catchup_uses_elapsed_simulation_time_between_arrivals(self):
        for hz, stride in ((30, 1), (30, 2), (60, 1), (60, 2)):
            for optimized in (False, True):
                with self.subTest(hz=hz, stride=stride, optimized=optimized):
                    processor = self.processor(hz, optimized)
                    feedback = self.seed.clone()
                    target = feedback.clone()
                    mask = torch.ones(1, 5, dtype=torch.uint8, device=processor.device)
                    root = torch.tensor([[0.0, 0.0, 0.0, 1.0]], device=processor.device)
                    held = False
                    for frame in range(hz):
                        target[:, 5] = math.radians(min(6 + 75 * frame / hz, 50))
                        position, _, _, status = processor.step(
                            target,
                            mask * int(frame % stride == 0),
                            mask,
                            feedback,
                            torch.zeros_like(feedback),
                            root,
                            frame / hz,
                        )
                        self.assertTrue(torch.all(status >= 0))
                        held |= bool(torch.any(status & 1))
                        feedback = position.clone()
                    self.assertEqual(held, not optimized and hz / stride < 50)

    def test_simulation_catchup_keeps_large_neck_jump_protection(self):
        for hz in (1, 30, 60):
            with self.subTest(hz=hz):
                processor = self.processor(hz)
                target = self.seed.clone()
                target[:, 5] = math.radians(20)
                _, _, _, status = self.tick(processor, self.seed, target, 0, hz)
                self.assertEqual(int(status[0]) & 1, 1)
                _, _, _, status = self.tick(processor, self.seed, self.seed, 1, hz)
                self.assertEqual(int(status[0]) & 1, 0)


if __name__ == "__main__":
    unittest.main()
