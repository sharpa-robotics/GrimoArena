# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Keep configured position targets inside joint limits before native trajectory processing."""

import math
import torch


def native_target_limits(limits, config):
    """Intersect USD limits with direct torso motor limits in motion-joint order.

    Args:
        limits: USD joint limits shaped (environments, 66, 2), in radians.
        config: Native SDK configuration with signed motor limits in degrees.
    Returns:
        Joint-space limits; coupled waist axes retain their USD limits.
    """
    bounds = limits.clone()
    for index in (0, 1, 4, 5, 6, 7):
        sign = config.body_signs[index]
        a = math.radians(config.body_lower[index] / sign)
        b = math.radians(config.body_upper[index] / sign)
        bounds[:, index, 0].clamp_(min=min(a, b))
        bounds[:, index, 1].clamp_(max=max(a, b))
    return bounds


class JointTargetMargin:
    """Inset selected target ranges without changing feedback or hiding nonfinite commands."""

    def __init__(self, names, limits, margins_deg):
        """Build per-environment target bounds from joint limits in radians.

        Args:
            names: Joint names in the target tensor's column order.
            limits: Joint limits shaped (environments, joints, 2), in radians.
            margins_deg: Nonnegative inset per selected joint, in degrees.
        """
        assert limits.shape[1:] == (len(names), 2), "Joint limits must match target columns"
        self.lower = torch.full_like(limits[..., 0], -torch.inf)
        self.upper = torch.full_like(limits[..., 1], torch.inf)
        for name, degrees in margins_deg.items():
            assert name in names, f"Unknown target-margin joint: {name}"
            assert math.isfinite(degrees) and degrees >= 0, "Target margins must be finite and nonnegative"
            if degrees == 0:
                continue
            index = names.index(name)
            margin = math.radians(degrees)
            lower = limits[:, index, 0] + margin
            upper = limits[:, index, 1] - margin
            assert torch.all(lower < upper), f"Target margin consumes the range of {name}"
            self.lower[:, index] = lower
            self.upper[:, index] = upper

    def apply(self, targets):
        """Return bounded targets while preserving nonfinite values for native validation."""
        bounded = torch.clamp(targets, min=self.lower, max=self.upper)
        return torch.where(torch.isfinite(targets), bounded, targets)
