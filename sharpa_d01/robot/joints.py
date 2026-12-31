# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Stable D01 joint ordering; position units are radians except sliders in meters."""

HAND_SUFFIXES = (
    "thumb_CMC_FE",
    "thumb_CMC_AA",
    "thumb_MCP_FE",
    "thumb_MCP_AA",
    "thumb_IP",
    "index_MCP_FE",
    "index_MCP_AA",
    "index_PIP",
    "index_DIP",
    "middle_MCP_FE",
    "middle_MCP_AA",
    "middle_PIP",
    "middle_DIP",
    "ring_MCP_FE",
    "ring_MCP_AA",
    "ring_PIP",
    "ring_DIP",
    "pinky_CMC",
    "pinky_MCP_FE",
    "pinky_MCP_AA",
    "pinky_PIP",
    "pinky_DIP",
)
BODY_JOINTS = [f"lower_body_joint_{i}" for i in range(1, 6)] + [f"neck_joint_{i}" for i in range(1, 4)]
ARM_JOINTS = [f"{side}_arm_joint_{i}" for side in ("left", "right") for i in range(1, 8)]
HAND_JOINTS = [f"{side}_{name}" for side in ("left", "right") for name in HAND_SUFFIXES]
MOTION_JOINTS = BODY_JOINTS + ARM_JOINTS + HAND_JOINTS
PARK_JOINTS = (
    [f"chassis_steer_joint_{i}" for i in range(1, 5)]
    + [f"chassis_slider_joint_{i}" for i in range(1, 5)]
    + ["JT16_steer_joint"]
)
POSITION_JOINTS = MOTION_JOINTS + PARK_JOINTS
WHEEL_JOINTS = [f"chassis_wheel_joint_{i}" for i in range(1, 5)]
ALL_JOINTS = POSITION_JOINTS + WHEEL_JOINTS

ACTION_NAMES = tuple(POSITION_JOINTS + WHEEL_JOINTS)
ACTION_UNITS = tuple("m" if "slider_joint" in name else "rad" for name in POSITION_JOINTS) + ("rad/s",) * 4
OBSERVATION_NAMES = tuple(f"position/{name}" for name in ALL_JOINTS) + tuple(f"velocity/{name}" for name in ALL_JOINTS)
OBSERVATION_UNITS = tuple("m" if "slider_joint" in name else "rad" for name in ALL_JOINTS) + tuple(
    "m/s" if "slider_joint" in name else "rad/s" for name in ALL_JOINTS
)
