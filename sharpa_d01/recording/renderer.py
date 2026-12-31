# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Configurable synchronous RT2 camera products for offline state replay."""

from dataclasses import replace

from isaaclab_ov.renderers.ovrtx_renderer import OVRTXRenderer
from isaaclab_ov.renderers.ovrtx_renderer_cfg import OVRTXBackendCfg


def reset_replay_camera_history(sim):
    """Start a new synchronous replay with a fresh render history and sensor clock."""
    backends = sim.get_backends(OVRTXBackendCfg)
    if not backends:
        raise RuntimeError("No OVRTX backend available to reset replay camera history")
    # Isaac Lab's camera reset invalidates output buffers. OVRTX retains temporal
    # history across frames until the native engine is reset once for all its products.
    for backend in backends:
        backend.renderer.reset()


class ReplayOVRTXRenderer(OVRTXRenderer):
    """Apply export quality settings to explicitly selected replay cameras only."""

    def create_render_data(self, spec):
        assert not self.cfg.async_rendering, "Offline export requires synchronous camera poses"
        settings = {
            **spec.cfg.render_settings,
            "omni:rtx:rtpt:maxBounces": ("UInt", self.cfg.max_bounces),
            "omni:rtx:post:dlss:execMode": ("Token", self.cfg.dlss_mode),
            # Disable cached light sampling to reduce temporal shadow blotches.
            "omni:rtx:rtpt:lightcache:cached:enabled": ("Bool", False),
        }
        return super().create_render_data(replace(spec, cfg=spec.cfg.replace(render_settings=settings)))
