# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Explicit Arena registration after native runtime startup."""

from importlib import import_module


def register_components() -> None:
    """Register the D01 embodiment, foundation environment and example policies once."""
    for module in (
        "sharpa_d01.robot.embodiment",
        "sharpa_d01.environment",
        "sharpa_d01.examples.policy",
        "sharpa_d01.preview.joint_panel",
    ):
        import_module(module)
