# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Feed cached clean video latents into the pinned FastWAM training objective."""

import torch
from types import MethodType

LATENT_SHAPE = (48, 3, 24, 20)


def cached_build_inputs(model, sample, tiled=False):
    """Keep native context, proprioception and target preparation while skipping frozen VAE encoding."""
    if "input_latents" not in sample:
        return model._rgb_build_inputs(sample, tiled=tiled)
    if tiled:
        raise ValueError("The D01 VAE cache uses untiled encoding")
    latents = sample["input_latents"]
    if latents.ndim != 5 or tuple(latents.shape[1:]) != LATENT_SHAPE or latents.dtype != torch.bfloat16:
        raise ValueError("Expected cached BF16 video latents shaped B x 48 x 3 x 24 x 20")
    batch = len(latents)
    action = sample["action"]
    if action.ndim != 3 or action.shape[:2] != (batch, 32) or action.shape[2] != model.proprio_dim:
        raise ValueError("Cached training requires B x 32 x D01-dimension actions")
    context, mask = sample.get("context"), sample.get("context_mask")
    if context is None and mask is None:
        context, mask = model.encode_prompt(sample["prompt"])
    elif context is None or mask is None:
        raise ValueError("context and context_mask must both be present")
    if context.ndim != 3 or context.shape[0] != batch or mask.shape != context.shape[:2]:
        raise ValueError("Invalid cached context/mask dimensions")
    for key, value in (("input_latents", latents), ("action", action), ("context", context)):
        if not torch.isfinite(value).all():
            raise ValueError(f"Nonfinite cached training input: {key}")
    context = context.to(device=model.device, dtype=model.torch_dtype, non_blocking=True)
    mask = mask.to(device=model.device, dtype=torch.bool, non_blocking=True)
    if model.proprio_encoder is not None:
        proprio = sample["proprio"]
        if proprio.shape != (batch, 32, model.proprio_dim) or not torch.isfinite(proprio).all():
            raise ValueError("Invalid cached proprioception")
        context, mask = model._append_proprio_to_context(
            context=context,
            context_mask=mask,
            proprio=proprio[:, 0].to(device=model.device, dtype=model.torch_dtype),
        )
    padding = {}
    for key, steps in (("action_is_pad", 32), ("image_is_pad", 9)):
        value = sample.get(key)
        if value is not None and value.shape != (batch, steps):
            raise ValueError(f"Invalid cached padding mask: {key}")
        padding[key] = value.to(device=model.device, dtype=torch.bool, non_blocking=True) if value is not None else None
    latents = latents.to(device=model.device, dtype=model.torch_dtype, non_blocking=True)
    fuse = bool(getattr(model.video_expert, "fuse_vae_embedding_in_latents", False))
    return {
        "context": context,
        "context_mask": mask,
        "input_latents": latents,
        "first_frame_latents": latents[:, :, :1] if fuse else None,
        "fuse_vae_embedding_in_latents": fuse,
        "action": action.to(device=model.device, dtype=model.torch_dtype, non_blocking=True),
        **padding,
    }


def enable_cached_inputs(model):
    """Install the cached training path, retaining native RGB preparation for validation."""
    if hasattr(model, "_rgb_build_inputs"):
        raise ValueError("Cached training inputs are already enabled")
    model._rgb_build_inputs = model.build_inputs
    model.build_inputs = MethodType(cached_build_inputs, model)
