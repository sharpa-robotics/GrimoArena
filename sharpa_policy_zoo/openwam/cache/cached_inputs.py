# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Bridge batched D01 cache samples to the Wan 2.2 TI2V Foundation training loss."""

from __future__ import annotations

import torch

from sharpa_policy_protocol.spec import D01
from sharpa_policy_zoo.openwam.contract import policy_interface


def prepare_cached_inputs(model, batch: dict, track="core") -> dict:
    """Prepare one default-collated CachedOpenWAMDataset batch for model.compute_loss(**inputs).

    All inputs originate in the frozen cache. State/context projection, flow noise, timestep
    sampling and the trainable video/action forward pass remain in the model.
    """
    from openwam.model.architectures.utils.common import downsample_video_mask_to_latent

    actions = batch["action"]
    proprio = batch["proprio"]
    joints = policy_interface(track).dim(D01)
    if actions.ndim != 3 or actions.shape[-1] != joints or proprio.shape != (actions.shape[0], 1, joints):
        raise ValueError(f"Expected collated (B,H,{joints}) actions and (B,1,{joints}) proprio")
    action_mask, proprio_mask, video_mask = batch["action_mask"], batch["proprio_mask"], batch["video_mask"]
    if action_mask.shape != actions.shape or proprio_mask.shape != proprio.shape:
        raise ValueError("Cached joint masks must match their corresponding tensors")
    if any(mask.dtype != torch.bool for mask in (action_mask, proprio_mask, video_mask)):
        raise ValueError("Cached validity masks must be boolean")

    latents, first = batch["input_latents"], batch["first_frame_latents"]
    size = actions.shape[0]
    if latents.ndim != 5 or latents.shape[0] != size or first.shape != latents[:, :, :1].shape:
        raise ValueError("Expected a video latent (B,C,T,H,W) and one conditioning step per window")
    if video_mask.ndim != 2 or video_mask.shape[0] != size:
        raise ValueError("Expected a frame validity mask (B,T_pixel)")
    video_is_pad = downsample_video_mask_to_latent(
        ~video_mask, temporal_factor=model.video_backbone.temporal_compression, skip_first=True
    )
    if video_is_pad.shape[1] != latents.shape[2] - 1:
        raise ValueError("Cached video frame count differs from the Foundation latent time dimension")

    device, dtype = model.device, model.dtype
    spatial_factor = model.video_backbone.vae.upsampling_factor
    from openwam.model.video_backbone.wan_backbone import _truncate_padded_context

    context = _truncate_padded_context(batch["context"], int(batch["seq_lens"].max()))
    return {
        "input_latents": latents.to(device=device, dtype=dtype, non_blocking=True),
        "first_frame_latents": first.to(device=device, dtype=dtype, non_blocking=True),
        "context": context.to(device=device, dtype=dtype, non_blocking=True),
        "seq_lens": batch["seq_lens"].to(device=device, non_blocking=True),
        "actions": actions.to(device=device, dtype=dtype, non_blocking=True),
        "proprio": proprio[:, 0].to(device=device, dtype=dtype, non_blocking=True),
        "proprio_mask": proprio_mask.to(device=device, non_blocking=True),
        "action_is_pad": (~action_mask).to(device=device, non_blocking=True),
        "video_is_pad": video_is_pad.to(device=device, non_blocking=True),
        "num_frames": video_mask.shape[1],
        "height": latents.shape[-2] * spatial_factor,
        "width": latents.shape[-1] * spatial_factor,
        "fuse_vae_embedding_in_latents": True,
        "num_clean_prefix_frames": 0,
        "vace_context": None,
        "clip_feature": None,
        "y": None,
        "latents": None,
        "cfg_scale": 1,
        "cfg_merge": False,
        "tiled": False,
        "use_gradient_checkpointing": model._use_gradient_checkpointing,
        "use_gradient_checkpointing_offload": model._use_gradient_checkpointing_offload,
        "max_timestep_boundary": model._max_timestep_boundary,
        "min_timestep_boundary": model._min_timestep_boundary,
    }
