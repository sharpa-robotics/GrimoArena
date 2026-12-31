# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Batched, simulation-time whole-body demonstration trajectory."""

import math

from sharpa_d01.robot.joints import ARM_JOINTS, BODY_JOINTS, HAND_JOINTS, POSITION_JOINTS

BODY_DEG = [45, -75, 40, 0, 0, 0, 0, 0]
ARM_DEG = [45, -7, -5, 60, 0, 0, 0]
HAND_DEG = [8, -15, -17, -4, 12, 65, 0, 75, 55, 70, 0, 80, 60, 70, 0, 80, 60, 5, 65, 0, 75, 55]
BODY_TARGETS = dict(zip(BODY_JOINTS + ARM_JOINTS, map(math.radians, BODY_DEG + ARM_DEG * 2)))
HAND_TARGETS = dict(zip(HAND_JOINTS, map(math.radians, HAND_DEG * 2)))


class WholeBodyTrajectory:
    """66 moving joints, 9 parked positions, 4 zero wheel velocities; no per-env loop."""

    def __init__(self, baseline, *, transition=4.0, hold=2.0, settle=2.0, stagger=False, hand_scale=1.0):
        import torch

        if not all(math.isfinite(value) for value in (transition, hold, settle)):
            raise ValueError("Motion durations must be finite")
        if transition <= 0 or hold < 0 or settle < 0:
            raise ValueError("transition must be positive; hold and settle must be nonnegative")
        if not 0.0 <= hand_scale <= 1.0:
            raise ValueError("hand_scale must be in [0, 1]")
        assert baseline.ndim == 2 and baseline.shape[1] == len(POSITION_JOINTS), "Expected [num_envs, 75] defaults"
        self.baseline = baseline.clone()
        self.raised = baseline.clone()
        self.thumb = baseline.clone()
        for index, name in enumerate(POSITION_JOINTS):
            if name in BODY_TARGETS:
                self.raised[:, index] = BODY_TARGETS[name]
        self.thumb.copy_(self.raised)
        for index, name in enumerate(POSITION_JOINTS):
            if name in HAND_TARGETS:
                self.thumb[:, index] = baseline[:, index] + hand_scale * (HAND_TARGETS[name] - baseline[:, index])
        self.transition, self.hold, self.settle = transition, hold, settle
        self.period = 3 * transition + 2 * hold
        # Delay the first cycle instead of jumping different envs into mid-motion.
        n = baseline.shape[0]
        self.delay = (
            torch.arange(n, device=baseline.device) * self.period / n
            if stagger
            else torch.zeros(n, device=baseline.device)
        )

    def actions(self, times):
        import torch

        local = times - self.settle - self.delay
        phase = local.clamp_min(0).remainder(self.period)
        t, h = self.transition, self.hold

        def smooth(u):
            u = u.clamp(0, 1).unsqueeze(-1)
            return u**3 * (10 - 15 * u + 6 * u**2)

        # Each segment has zero velocity and acceleration at its endpoints.
        target = self.baseline + smooth(phase / t) * (self.raised - self.baseline)
        target += smooth((phase - t) / t) * (self.thumb - self.raised)
        target += smooth((phase - (2 * t + h)) / t) * (self.baseline - self.thumb)
        target = torch.where((local < 0).unsqueeze(-1), self.baseline, target)
        return torch.cat((target, torch.zeros_like(target[:, :4])), dim=-1)
