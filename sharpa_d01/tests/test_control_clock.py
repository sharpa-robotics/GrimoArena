# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Fixed native control ticks, simulation-time accumulation and interval isolation."""

import math
import torch
import unittest
from pathlib import Path

from sharpa_d01.config import asset_path, load_robot_config
from sharpa_d01.control.model import read_model
from sharpa_d01.control.native_sdk.bindings import Processor
from sharpa_d01.robot.joints import MOTION_JOINTS

DIRECTORY = Path(__file__).parents[1] / "control/native_sdk"


class ControlClockTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = read_model(asset_path())
        config = load_robot_config()
        cls.seed = torch.tensor([[config.initial_state.joint_pos[name] for name in MOTION_JOINTS]])

    def processor(self, period, device, count=1, fixed=True, optimized=True):
        processor = Processor(
            DIRECTORY,
            self.model,
            count,
            period,
            device,
            control_period=0.001 if fixed else None,
            optimized=optimized,
            command_guard=True,
        )
        self.addCleanup(processor.close)
        return processor

    def tick(self, processor, q, target, time, new=True):
        count = len(q)
        mask = torch.full((count, 5), int(new), dtype=torch.uint8, device=processor.device)
        result = processor.step(
            target.to(processor.device).contiguous(),
            mask,
            torch.ones_like(mask),
            q.to(processor.device).contiguous(),
            torch.zeros_like(q, device=processor.device),
            torch.tensor([[0.0, 0.0, 0.0, 1.0]], device=processor.device).repeat(count, 1),
            time,
        )
        return tuple(value.cpu().clone() for value in result)

    def test_intervals_match_individual_millisecond_ticks(self):
        # Feedback stays measured at the outer rate in both paths. At 60 Hz the
        # required native tick counts are 16, 17, 17, rather than 16 every frame.
        for device in ("cpu", "cuda:0"):
            for hz in (1, 5, 10, 20, 30, 60, 240):
                with self.subTest(device=device, hz=hz):
                    outer = self.processor(1 / hz, device)
                    reference = self.processor(0.001, device, fixed=False)
                    target = self.seed.clone()
                    target[0, 8] = math.radians(5)
                    target[0, 15] = math.radians(-3)
                    ticks = 0
                    for frame in range(min(hz, 12)):
                        actual = self.tick(outer, self.seed, target, frame / hz, new=frame == 0)
                        required = math.floor((frame + 1) / hz / 0.001 + 1e-8)
                        while ticks < required:
                            expected = self.tick(reference, self.seed, target, ticks * 0.001, new=ticks == 0)
                            ticks += 1
                        for a, b in zip(actual, expected):
                            torch.testing.assert_close(a, b, rtol=1e-5, atol=2e-6)
                    outer.close()
                    reference.close()

    def test_catch_up_arrival_is_not_repeated_for_each_substep(self):
        for device in ("cpu", "cuda:0"):
            for optimized in (False, True):
                with self.subTest(device=device, optimized=optimized):
                    processor = self.processor(0.2, device, optimized=optimized)
                    target = self.seed.clone()
                    target[0, 8] = math.radians(15)
                    actual = self.tick(processor, self.seed, target, 0)
                    if not optimized:
                        reference = self.processor(0.001, device, fixed=False)
                        for step in range(200):
                            expected = self.tick(reference, self.seed, target, step * 0.001, new=step == 0)
                        for a, b in zip(actual, expected):
                            torch.testing.assert_close(a, b, rtol=1e-5, atol=2e-6)
                    # Simulation earns 200 ms but remains bounded by the 10-degree
                    # per-arrival step limit. Reference earns only 20 ms (2.4 degrees).
                    accepted_deg = 10 if optimized else 2.4
                    for frame in range(1, 6):
                        actual = self.tick(processor, actual[0], target, frame * 0.2, new=False)
                        self.assertGreaterEqual(actual[3].item(), 0)
                        self.assertLessEqual(actual[0][0, 8].item(), math.radians(accepted_deg) + 1e-5)
                    self.assertEqual(actual[3].item() & 0x200, 0x200)
                    self.assertAlmostEqual(math.degrees(actual[0][0, 8].item()), accepted_deg, delta=0.01)

    def test_rejected_frames_survive_until_interval_output(self):
        for device in ("cpu", "cuda:0"):
            processor = self.processor(0.1, device)
            target = self.seed.clone()
            target[0, 0] = float("nan")
            target[0, 22] = float("nan")
            result = self.tick(processor, self.seed, target, 0)
            self.assertEqual(result[3].item(), (1 << 17) | (1 << 18))
            self.assertTrue(torch.isfinite(result[0]).all())
            self.assertEqual(self.tick(processor, self.seed, self.seed, 0.1, new=False)[3].item(), 0)

    def test_admission_uses_arrival_time_instead_of_rounded_tick_time(self):
        for device in ("cpu", "cuda:0"):
            processor = self.processor(1 / 60, device)
            self.tick(processor, self.seed, self.seed, 0)
            target = self.seed.clone()
            target[0, 8] = math.radians(15)
            self.tick(processor, self.seed, target, 1 / 60)
            for frame in range(2, 60):
                result = self.tick(processor, self.seed, target, frame / 60, new=False)
            # The second arrival is 16 2/3 ms after the first, so a 120 deg/s
            # catch-up rate credits 2 degrees, not the rounded 17 ms / 2.04 deg.
            self.assertAlmostEqual(math.degrees(result[0][0, 8]), 2.0, delta=0.001)

    def test_partial_reset_does_not_change_other_environment_clock(self):
        for device in ("cpu", "cuda:0"):
            processor = self.processor(1 / 60, device, count=2)
            reference = self.processor(1 / 60, device, count=2)
            q = self.seed.repeat(2, 1)
            target = q.clone()
            target[:, 8] = math.radians(5)
            for value in (processor, reference):
                self.tick(value, q, target, 0)
            processor.reset(
                torch.tensor([0], dtype=torch.int32, device=processor.device),
                q.to(processor.device),
                torch.zeros_like(q, device=processor.device),
            )
            actual = self.tick(processor, q, target, 1 / 60)
            expected = self.tick(reference, q, target, 1 / 60)
            for a, b in zip(actual, expected):
                torch.testing.assert_close(a[1], b[1], rtol=0, atol=0)
            self.assertLess(actual[0][0, 8], actual[0][1, 8])

    def test_fault_is_immediate_and_latched_across_interval(self):
        for device in ("cpu", "cuda:0"):
            processor = self.processor(0.2, device, count=2)
            q = self.seed.repeat(2, 1)
            target = q.clone()
            target[0, 8] = float("nan")
            target[1, 8] = math.radians(5)
            first = self.tick(processor, q, target, 0)
            self.assertLess(first[3][0], 0)
            self.assertEqual(first[3][1], 0)
            torch.testing.assert_close(first[0][0], q[0])
            self.assertTrue(torch.all(first[1][0] == 0))
            second = self.tick(processor, q, q, 0.2, new=False)
            self.assertLess(second[3][0], 0)
            self.assertEqual(second[3][1], 0)

    def test_intervals_must_be_contiguous_until_reset(self):
        for device in ("cpu", "cuda:0"):
            processor = self.processor(0.1, device)
            self.tick(processor, self.seed, self.seed, 2.0)
            result = self.tick(processor, self.seed, self.seed, 2.2)
            self.assertEqual(result[3].item() & 0xFFFFFFFF, 0x80000003)
            processor.reset(
                torch.tensor([0], dtype=torch.int32, device=processor.device),
                self.seed.to(processor.device),
                torch.zeros_like(self.seed, device=processor.device),
            )
            self.assertEqual(self.tick(processor, self.seed, self.seed, 10.0)[3].item(), 0)

    def test_invalid_interval_is_rejected(self):
        for period in (0, -0.01, 0.0005, 1.01, float("nan")):
            with self.subTest(period=period), self.assertRaisesRegex(ValueError, "control_period"):
                self.processor(period, "cpu")


if __name__ == "__main__":
    unittest.main()
