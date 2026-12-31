# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Normal indentation, per-sample contact mask, and the reference grayscale image."""

import numpy as np
import torch
import torch.nn.functional as F

import cv2
import warp as wp


def _gaussian_kernel(resolution_step, device):
    """Build OpenCV's bit-exact uint8 Gaussian coefficients on the sensor device."""
    size = max(1, 9 // resolution_step)
    size += size % 2 == 0
    weights = cv2.getGaussianKernel(size, 1.5).ravel()
    # OpenCV's bit-exact 8-bit Gaussian path rounds symmetric coefficients with error diffusion.
    fixed = np.zeros(size, dtype=np.float32)
    error = 0.0
    for i in range(size // 2):
        value = weights[i] * 256 + error
        fixed[i] = fixed[-i - 1] = round(value)
        error = value - fixed[i]
    fixed[size // 2] = 256 - 2 * fixed[: size // 2].sum()
    return torch.as_tensor(np.outer(fixed, fixed), device=device).reshape(1, 1, size, size)


def _depth_image(distance_m, valid, kernel):
    """Quantize before GaussianBlur, with OpenCV's uint8 fixed-point kernel and REFLECT_101 edges."""
    mm = distance_m * 1000.0
    pixels = torch.where(mm < 0.5, mm / 0.005, (mm - 0.5) / 0.03 + 100).clamp(0, 255).to(torch.uint8)
    size = kernel.shape[-1]
    h, w = pixels.shape[-2:]
    padded = F.pad(pixels.reshape(-1, 1, h, w).float(), (size // 2,) * 4, mode="reflect")
    with torch.backends.cudnn.flags(allow_tf32=False):
        blurred = ((F.conv2d(padded, kernel) + 32768) / 65536).floor().to(torch.uint8).reshape_as(pixels)
    return blurred.masked_fill(~valid, 0)


class NormalDistance:
    """Convert ray exits to depth and grayscale maps on the calibrated taxel grid."""

    def __init__(self, valid_mask, resolution_step):
        self.valid_mask = valid_mask
        self.image_kernel = _gaussian_kernel(resolution_step, valid_mask.device)

    def compute(self, hits):
        """Return owned depth, image and contact-mask tensors for this sample."""
        raw = wp.to_torch(hits.distance_m).reshape(-1, *self.valid_mask.shape[1:])
        mask = torch.isfinite(raw) if hits.target is None else raw > 0
        distance_m = raw.masked_fill(~mask, 0)
        return {
            "normal_distance_m": distance_m,
            "surface_contact_mask": mask,
            "image": _depth_image(distance_m, self.valid_mask, self.image_kernel),
        }
