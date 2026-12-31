# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""D01 Home pose and the joint speed limits used to move there."""

import json
import math
from pathlib import Path

from sharpa_d01.robot.joints import ARM_JOINTS, BODY_JOINTS, HAND_JOINTS, HAND_SUFFIXES

HOME_CONFIG = Path(__file__).with_name("home.json")
"""Home targets in degrees and speed limits in rad/s, matching the robot's own Home task."""


def home_task_config() -> dict:
    """Return the Home targets and speed limits."""
    return json.loads(HOME_CONFIG.read_text(encoding="utf-8"))


def home_joint_positions(config: dict | None = None) -> dict[str, float]:
    """Return the Home target of every body, arm and hand joint, in radians.

    Args:
        config: Home targets and speed limits; defaults to home_task_config().
    """
    config = home_task_config() if config is None else config
    groups = [(BODY_JOINTS, config["torso_target_deg"])]
    for side in ("left", "right"):
        groups.append(([name for name in ARM_JOINTS if name.startswith(side)], config[f"{side}_arm_target_deg"]))
        groups.append(([f"{side}_{suffix}" for suffix in HAND_SUFFIXES], config[f"{side}_hand_target_deg"]))
    positions = {}
    for names, degrees in groups:
        assert len(names) == len(degrees), f"Home target has {len(degrees)} values for {len(names)} joints"
        positions.update(zip(names, map(math.radians, degrees)))
    return positions


def home_joint_speeds(config: dict | None = None) -> dict[str, float]:
    """Return the Home task's speed limit of every body, arm and hand joint, in rad/s.

    Args:
        config: Home targets and speed limits; defaults to home_task_config().
    """
    config = home_task_config() if config is None else config
    speeds = dict.fromkeys(BODY_JOINTS, config["torso_vmax_rad_s"])
    speeds.update(dict.fromkeys(ARM_JOINTS, config["arm_vmax_rad_s"]))
    speeds.update(dict.fromkeys(HAND_JOINTS, config["hand_vmax_rad_s"]))
    return speeds
