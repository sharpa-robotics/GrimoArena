# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Limit fingertip contact-force magnitude the same way in live simulation, replay and exported data."""

import math

FORCE_CLIP_MODE = "magnitude: F <- F * min(1, max_n / |F|) on force6d[..., :3]; direction and torque unchanged"


def validate_force_clip(max_n):
    """Return None (no clip) or a positive finite float limit in newtons."""
    if max_n is None:
        return None
    if isinstance(max_n, bool) or not isinstance(max_n, (int, float)) or not math.isfinite(max_n) or max_n <= 0:
        raise ValueError(f"force_clip_n must be null or a positive finite number of newtons, got {max_n!r}")
    return float(max_n)


def clip_force6d(force6d, max_n):
    """Scale each three-axis force to at most max_n newtons, keeping its direction and the torque.

    Accepts a torch tensor or NumPy array whose last axis holds Fx, Fy, Fz followed by optional torque terms.
    Returns a new array of the same type, dtype and shape; max_n=None returns the input unchanged.
    """
    if max_n is None:
        return force6d
    force = force6d[..., :3]
    if hasattr(force6d, "clone"):
        import torch

        magnitude = torch.linalg.vector_norm(force, dim=-1, keepdim=True)
        scale = torch.clamp(max_n / torch.clamp(magnitude, min=1e-12), max=1.0)
        out = force6d.clone()
        out[..., :3] = force * scale.to(force.dtype)
        return out
    import numpy as np

    magnitude = np.linalg.norm(force, axis=-1, keepdims=True)
    scale = np.minimum(1.0, max_n / np.maximum(magnitude, 1e-12))
    out = np.array(force6d, copy=True)
    out[..., :3] = (force * scale).astype(out.dtype)
    return out
