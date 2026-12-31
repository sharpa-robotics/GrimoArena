# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Rendering settings shared by evaluation cameras and exported recordings."""


def validate_render_settings(cfg: dict) -> dict:
    """Apply the replay renderer defaults and return the validated settings."""
    render = cfg.setdefault("render", {})
    if not isinstance(render, dict) or set(render) - {
        "max_bounces",
        "dlss_mode",
        "passes",
    }:
        raise ValueError("render accepts max_bounces, dlss_mode and passes")
    render.setdefault("max_bounces", 4)
    render.setdefault("dlss_mode", "quality")
    render.setdefault("passes", 4)
    for name in ("max_bounces", "passes"):
        if type(render[name]) is not int or not 1 <= render[name] <= 64:
            raise ValueError(f"render.{name} must be an integer between 1 and 64")
    if render["dlss_mode"] not in ("quality", "balanced", "performance"):
        raise ValueError("render.dlss_mode must be quality, balanced or performance")
    return render
