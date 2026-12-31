# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Command latency timing, packet consistency and episode isolation on CPU/CUDA."""

import torch
import unittest
from dataclasses import replace

from sharpa_d01.config import load_robot_config
from sharpa_d01.control.delay import JointCommandDelay


class CommandDelayTests(unittest.TestCase):
    def test_configuration_rejects_invalid_latency(self):
        control = load_robot_config().control
        for delays in (
            {"left_arm_joint_2": -0.1},
            {"left_arm_joint_2": float("nan")},
            {"left_arm_joint_2": True},
            {"left_arm_joint_2": 1.01},
            {"chassis_wheel_joint_1": 0.1},
            {"unknown": 0.1},
        ):
            with self.subTest(delays=delays), self.assertRaises(ValueError):
                replace(control, command_delay_s=delays)
        self.assertEqual(replace(control, command_delay_s={}).command_delay_s, {})

    def test_fractional_delay_packet_and_ring_wrap(self):
        for device in ("cpu", "cuda:0"):
            with self.subTest(device=device):
                seed = torch.tensor([[0.0] * 4, [100.0] * 4], device=device)
                delays = torch.tensor([[0.0, 0.01, 0.015, 0.04]] * 2, dtype=torch.float64)
                delay = JointCommandDelay(delays, 0.01, seed)
                for step in range(14):
                    change = torch.full_like(seed, (step + 1) * 10)
                    output = delay.compute(seed + change, change * 2, change * 3)
                    expected = ((step + 1) - delays.to(device) / 0.01).clamp_min(0).float() * 10
                    torch.testing.assert_close(output[0], seed + expected)
                    torch.testing.assert_close(output[1], expected * 2)
                    torch.testing.assert_close(output[2], expected * 3)

    def test_partial_reset_discards_history_without_advancing_others(self):
        for device in ("cpu", "cuda:0"):
            with self.subTest(device=device):
                seed = torch.zeros(2, 1, device=device)
                delay = JointCommandDelay([[0.02], [0.02]], 0.01, seed)
                reference = JointCommandDelay([[0.02], [0.02]], 0.01, seed)
                for step in range(6):
                    q = torch.full_like(seed, float(step))
                    delay.compute(q, q, q)
                    reference.compute(q, q, q)
                reset_position = seed.clone()
                reset_position[0] = 999
                delay.reset(torch.tensor([0], device=device), reset_position)
                for step in range(6, 10):
                    q = torch.full_like(seed, float(step))
                    actual = delay.compute(q, q, q)
                    other = reference.compute(q, q, q)
                    for a, b in zip(actual, other):
                        torch.testing.assert_close(a[1], b[1])
                    self.assertEqual(actual[0][0].item(), 999 if step < 8 else step - 2)
                    if step < 8:
                        self.assertEqual(actual[1][0].item(), 0)
                        self.assertEqual(actual[2][0].item(), 0)

    def test_zero_delay_returns_current_packet(self):
        q = torch.randn(2, 3)
        delay = JointCommandDelay(torch.zeros_like(q), 0.01, q)
        v, tau = q + 1, q + 2
        actual = delay.compute(q, v, tau)
        for a, b in zip(actual, (q, v, tau)):
            self.assertIs(a, b)

    def test_delay_seconds_survive_control_period_changes(self):
        for dt in (0.01, 0.005):
            with self.subTest(dt=dt):
                q = torch.zeros(1, 1)
                delay = JointCommandDelay([[0.015]], dt, q)
                for step in range(25):
                    t = step * dt
                    target = torch.full_like(q, t)
                    output, _, _ = delay.compute(target, q, q)
                    self.assertAlmostEqual(output.item(), max(0, t - 0.015), places=6)


if __name__ == "__main__":
    unittest.main()
