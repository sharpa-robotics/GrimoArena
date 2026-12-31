# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Offline camera settings importable before the native rendering runtime starts."""

import json
from pathlib import Path

from isaaclab.utils import configclass
from isaaclab_ov.renderers import OVRTXRendererCfg

from scene_builder.config import PROJECTS_DIR

EXPORT_CONFIG = PROJECTS_DIR / "grimo/export.json"


@configclass
class ReplayOVRTXRendererCfg(OVRTXRendererCfg):
    class_type = "sharpa_d01.recording.renderer:ReplayOVRTXRenderer"
    async_rendering = False
    max_bounces: int = 4
    """RT2 maximum light path bounces per camera product."""
    dlss_mode: str = "quality"
    """DLSS execution mode for these products."""


def export_renderer_cfg(path: Path = EXPORT_CONFIG) -> ReplayOVRTXRendererCfg:
    """Return the camera renderer of a replay export profile, so live cameras render like exported recordings.

    The profile's ``render.passes`` is not applied: repeated renders of one pose leave the exported image unchanged.

    Args:
        path: Export profile JSON.
    """
    from sharpa_d01.recording.config import validate_render_settings

    render = validate_render_settings(json.loads(path.read_text()))
    return ReplayOVRTXRendererCfg(log_level="warn", max_bounces=render["max_bounces"], dlss_mode=render["dlss_mode"])
