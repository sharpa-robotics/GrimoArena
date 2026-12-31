# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Optional performance settings; importing this module never imports Torch."""

DEFAULTS = {
    "vae_backend": "native",
    "fused_adam": False,
    "persistent_workers": False,
    "prefetch_factor": 2,
    "model_load_parallelism": 1,
    "expected_world_size": None,
}


def runtime_settings(config):
    options = dict(config.get("runtime", {}))
    unknown = set(options) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"Unknown training runtime options: {sorted(unknown)}")
    options = {**DEFAULTS, **options}
    if options["vae_backend"] not in ("native", "eager"):
        raise ValueError("vae_backend must be native or eager")
    for key in ("prefetch_factor", "model_load_parallelism"):
        if type(options[key]) is not int or options[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    for key in ("fused_adam", "persistent_workers"):
        if type(options[key]) is not bool:
            raise ValueError(f"{key} must be a boolean")
    world = options["expected_world_size"]
    if world is not None and (type(world) is not int or world < 1):
        raise ValueError("expected_world_size must be a positive integer")
    return options


def runtime_contract(config):
    options = runtime_settings(config)
    return {key: options[key] for key in ("vae_backend", "fused_adam", "expected_world_size")}


def loader_runtime_options(workers, options):
    if workers < 0:
        raise ValueError("workers cannot be negative")
    return (
        {
            "persistent_workers": options["persistent_workers"],
            "prefetch_factor": options["prefetch_factor"],
        }
        if workers
        else {}
    )


def eager_vae_encoder(model):
    """The same frozen encode call verified against native CUDA Graph outputs."""
    import torch

    @torch.no_grad()
    def encode(video_tensor, tiled=False, tile_size=None, tile_stride=None):
        if tiled:
            raise NotImplementedError("Batched VAE encoding does not support tiling")
        return model.vae.model.encode(video_tensor.to(model.device), model.vae.scale)

    return encode


def fused_adam_from_fresh_optimizer(optimizer):
    """Replace only a fresh optimizer, before scheduler/DeepSpeed construction."""
    import torch

    if optimizer.state:
        raise ValueError("Cannot replace an optimizer with initialized state")
    groups = [dict(group, fused=True, foreach=False) for group in optimizer.param_groups]
    import inspect

    # Torch2.7 stores inherited Adam-only fields in AdamW.defaults.
    # Pass only public AdamW constructor options, preserving every param group.
    accepted = inspect.signature(torch.optim.AdamW).parameters
    defaults = {k: v for k, v in optimizer.defaults.items() if k in accepted}
    defaults.update(fused=True, foreach=False)
    return torch.optim.AdamW(groups, **defaults)
