# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Calibration files of the D01 head and wrist cameras."""

import json
from pathlib import Path


def camera_config(group: str, size=None) -> dict:
    """Read the calibration of the head or wrist cameras, optionally replacing its output size."""
    if group not in ("head", "wrist"):
        raise ValueError("Expected head or wrist")
    value = json.loads(Path(__file__).with_name(f"{group}_camera.json").read_text())
    if size is not None:
        if len(size) != 2 or any(type(v) is not int or v <= 0 or v % 2 for v in size):
            raise ValueError("Camera size must contain two positive even integers")
        value["image_size"] = list(size)
    return value
