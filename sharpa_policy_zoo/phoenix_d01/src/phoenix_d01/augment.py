# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Train-only RGB augmentation of the official Phoenix RoboTwin post-training recipe.

One parameter set is drawn per training window and shared by every frame. Per view, the order
matches upstream ``DomainAugmentedRobotVideoDataset`` with ``latent_horizontal`` views: head-camera
crop and illumination at the 240x320 view resolution, then the smallest-side 256 resize and 256 center
crop, then color jitter.
"""

import torch

from phoenix_d01.contract import CAMERA_LAYOUT

ROBOTWIN_AUGMENTATION = "phoenix-robotwin-rgb-v1"
"""Recipe value selecting this augmentation."""

ROBOTWIN_PARAMETERS = dict(
    color=dict(brightness=0.2, contrast=0.2, saturation=0.25, gamma=0.1),
    domain=dict(
        rgb_prob=0.7,
        rgb_gain_range=(0.8, 1.2),
        shadow_prob=0.7,
        shadow_depth_range=(0.15, 0.35),
        shadow_sigma_range=(0.25, 0.6),
    ),
    camera=dict(prob=0.5, scale_min=0.95, scale_max=1.0, views=(CAMERA_LAYOUT[0],)),
)
"""Values of upstream ``configs/data/robotwin.yaml`` (image_color/domain/camera_jitter); sensor noise is off."""


def _uniform(generator, low, high):
    return float(torch.empty(()).uniform_(low, high, generator=generator))


def _chance(generator):
    return float(torch.rand((), generator=generator))


def sample_augmentation(generator, parameters=ROBOTWIN_PARAMETERS):
    """Draw one window's augmentation parameters from ``generator``.

    Returns:
        Dict with ``color`` factors and optional ``crop``, ``rgb`` and ``shadows`` (one per camera).
    """
    color = {
        name: _uniform(generator, max(0.0, 1 - amount), 1 + amount) if amount > 0 else 1.0
        for name, amount in parameters["color"].items()
    }
    result = dict(color=color)
    camera = parameters["camera"]
    if _chance(generator) < camera["prob"]:
        result["crop"] = dict(
            scale=_uniform(generator, camera["scale_min"], camera["scale_max"]),
            offset_x=_chance(generator),
            offset_y=_chance(generator),
            views=tuple(camera["views"]),
        )
    domain = parameters["domain"]
    if _chance(generator) < domain["rgb_prob"]:
        gains = [_uniform(generator, *domain["rgb_gain_range"]) for _ in range(3)]
        mean = sum(gains) / 3
        result["rgb"] = [gain / mean for gain in gains]
    if _chance(generator) < domain["shadow_prob"]:
        result["shadows"] = {
            key: dict(
                x=_chance(generator),
                y=_chance(generator),
                sigma=_uniform(generator, *domain["shadow_sigma_range"]),
                depth=_uniform(generator, *domain["shadow_depth_range"]),
            )
            for key in CAMERA_LAYOUT
        }
    return result


def crop_view(frames, crop):
    """Crop ``frames`` [T,3,H,W] in [0,1] by ``crop`` and resize back to H,W (upstream random_crop)."""
    from torchvision.transforms import InterpolationMode
    from torchvision.transforms.functional import resized_crop

    height, width = frames.shape[-2:]
    scale = min(max(crop["scale"], 0.5), 1.0)
    crop_h = max(1, min(height, int(round(height * scale))))
    crop_w = max(1, min(width, int(round(width * scale))))
    top = int(round(crop["offset_y"] * max(0, height - crop_h)))
    left = int(round(crop["offset_x"] * max(0, width - crop_w)))
    if (crop_h, crop_w, top, left) == (height, width, 0, 0):
        return frames
    return resized_crop(
        frames, top, left, crop_h, crop_w, [height, width], interpolation=InterpolationMode.BILINEAR, antialias=True
    )


def illuminate_view(frames, rgb, shadow):
    """Apply an illuminant color gain and one stable Gaussian shadow to ``frames`` [T,3,H,W] in [0,1]."""
    if rgb is None and shadow is None:
        return frames
    if rgb is not None:
        frames = frames * frames.new_tensor(rgb).view(1, 3, 1, 1)
    if shadow is not None:
        height, width = frames.shape[-2:]
        ys = torch.linspace(0, 1, height, dtype=frames.dtype).view(height, 1)
        xs = torch.linspace(0, 1, width, dtype=frames.dtype).view(1, width)
        distance = (xs - shadow["x"]).square() + (ys - shadow["y"]).square()
        frames = frames * (1 - shadow["depth"] * torch.exp(-distance / (2 * shadow["sigma"] ** 2)))
    return frames.clamp(0, 1)


def color_jitter(frames, color):
    """Apply brightness, per-image contrast, saturation and gamma factors to ``frames`` [T,3,H,W]."""
    if all(value == 1.0 for value in color.values()):
        return frames
    frames = frames.clone()
    if color["brightness"] != 1.0:
        frames.mul_(color["brightness"])
    if color["contrast"] != 1.0:
        mean = frames.mean(dim=(-3, -2, -1), keepdim=True)
        frames.sub_(mean).mul_(color["contrast"]).add_(mean)
    if color["saturation"] != 1.0:
        gray = (frames * frames.new_tensor([0.2989, 0.5870, 0.1140]).view(1, 3, 1, 1)).sum(dim=1, keepdim=True)
        frames.sub_(gray).mul_(color["saturation"]).add_(gray)
    if color["gamma"] != 1.0:
        frames.clamp_(0.0, 1.0).pow_(color["gamma"])
    return frames.clamp_(0.0, 1.0)


def augment_source_view(frames, key, params):
    """View-resolution (240x320) stage for camera ``key``: crop (selected views only), then illumination."""
    if params is None:
        return frames
    crop = params.get("crop")
    if crop is not None and key in crop["views"]:
        frames = crop_view(frames, crop)
    shadows = params.get("shadows")
    return illuminate_view(frames, params.get("rgb"), shadows[key] if shadows else None)


def augment_resized_view(frames, params):
    """Post-resize stage: color jitter of ``frames`` [T,3,256,256] in [0,1]."""
    return frames if params is None else color_jitter(frames, params["color"])


def window_generator(seed, *cursor):
    """Return a CPU generator seeded by the recipe seed and a sampler cursor (step, micro, rank, slot)."""
    value = 0
    for part in (seed, *cursor):
        assert type(part) is int and part >= 0, "Augmentation seeds use non-negative integer cursors"
        value = (value * 1_000_003 + part) % (2**63 - 1)
    return torch.Generator().manual_seed(value)
