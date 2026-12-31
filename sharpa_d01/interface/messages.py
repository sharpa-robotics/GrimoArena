# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Robot actions and states exchanged with a local agent."""

from __future__ import annotations

import math
import numpy as np
from collections.abc import Sequence
from dataclasses import dataclass

from .kinematics import PART_JOINTS


@dataclass
class RobotAction:
    """Absolute joint positions in SDK order (radians) and body-frame chassis (vx, vy, vtheta)."""

    torso: Sequence[float] | None = None
    left_arm: Sequence[float] | None = None
    right_arm: Sequence[float] | None = None
    left_hand: Sequence[float] | None = None
    right_hand: Sequence[float] | None = None
    chassis: Sequence[float] | None = None


@dataclass
class RobotState:
    """Latest independent SDK samples, RGB arrays and optional chassis-relative link poses."""

    parts: dict
    """Six native SDK states, including chassis velocity, wheel feedback and original headers."""
    positions: dict[str, list[float]]
    velocities: dict[str, list[float]]
    images: dict[str, np.ndarray]
    image_stamp_ns: dict[str, int]
    """Original header stamp for each camera, in the source clock."""
    link_poses: dict


def checked_targets(action: RobotAction) -> dict[str, tuple[float, ...]]:
    """Return the supplied parts of an action, rejecting incomplete parts and non-finite values."""
    sizes = {name: len(joints) for name, joints in PART_JOINTS.items()} | {"chassis": 3}
    targets = {}
    for name, size in sizes.items():
        values = getattr(action, name)
        if values is None:
            continue
        values = tuple(float(value) for value in values)
        if len(values) != size:
            raise ValueError(f"{name} requires {size} values in device order, got {len(values)}")
        if not all(map(math.isfinite, values)):
            raise ValueError(f"Non-finite {name} target")
        targets[name] = values
    if not targets:
        raise ValueError("Empty action")
    return targets
