# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Build the OpenWAM Alpha joint policy for D01 core absolute joint targets."""

import fcntl
import gc
import numpy as np
import os
import torch
from contextlib import contextmanager, nullcontext
from pathlib import Path

from omegaconf import OmegaConf
from openwam.train.utils.checkpointing import find_latest_weights
from openwam.train.utils.ckpt_model_loader import build_architecture_from_ckpt_dir
from safetensors.torch import load_file

from sharpa_policy_protocol.spec import D01
from sharpa_policy_zoo.openwam.contract import policy_interface, validate_bounds, vector_names


def joint_names(track="core") -> list[str]:
    """Return D01 joint names in the order used by the core action and state vectors."""
    return vector_names(track)


def joint_bounds(stats: dict, track="core") -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Validate exported D01 normalization and return state and action bounds."""
    return validate_bounds(stats, track)


@contextmanager
def model_load_slot():
    """Serialize CPU model loading on a memory-limited node when a lock is configured."""
    name = os.environ.get("OPENWAM_MODEL_LOAD_LOCK")
    if not name:
        yield
        return
    slots = int(os.environ.get("OPENWAM_MODEL_LOAD_SLOTS", "1"))
    if slots < 1:
        raise ValueError("OPENWAM_MODEL_LOAD_SLOTS must be positive")
    name = name.format(host=os.uname().nodename, slot=int(os.environ.get("LOCAL_RANK", "0")) % slots)
    path = Path(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            yield
        finally:
            gc.collect()
            # Return temporary CPU construction buffers before the next rank loads.
            import ctypes

            ctypes.CDLL(None).malloc_trim(0)
            fcntl.flock(lock, fcntl.LOCK_UN)


def build_d01_policy(weights_dir, *, device="cuda", dtype=torch.bfloat16, seed=42, track="core", tactile=None):
    with model_load_slot():
        return _build_d01_policy(weights_dir, device=device, dtype=dtype, seed=seed, track=track, tactile=tactile)


@contextmanager
def _empty_parameters():
    """Leave buffers/constants real while avoiding random initialization of checkpointed parameters."""
    register = torch.nn.Module.register_parameter

    def on_meta(module, name, param):
        register(module, name, param)
        if param is not None:
            module._parameters[name] = torch.nn.Parameter(param.to(device="meta"), requires_grad=param.requires_grad)

    torch.nn.Module.register_parameter = on_meta
    try:
        yield
    finally:
        torch.nn.Module.register_parameter = register


def _build_d01_policy(
    weights_dir: str | Path,
    *,
    device: str | torch.device = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    seed: int = 42,
    track: str = "core",
    tactile: dict | None = None,
):
    """Return the native architecture, its reconstructible model config, and a tensor load report.

    ``tactile`` (an export's ``tactile`` spec, with ``lingbot_source`` and ``lingbot_bundle`` for ``cnn_lingbot``)
    attaches the deform3 encoder before the strict load, for exports that contain ``tactile_context.*`` tensors.

    Foundation (80-D) initialization keeps all shape-compatible tensors, including
    the input projection biases. An adapted D01 source strictly restores every
    tensor. The model consumes normalized joints; dataset normalization belongs
    to the run's cache. A directory selects its latest numbered checkpoint.
    """
    path = Path(weights_dir)
    weights = Path(find_latest_weights(str(path))) if path.is_dir() else path
    source_cfg = OmegaConf.load(weights.parent / "config.yaml")
    arch = source_cfg.model.architecture
    joint_dim = policy_interface(track).dim(D01)
    source_dim = int(arch.action_dim)
    if (
        arch.framework != "dual_system"
        or arch.variant != "joint_self_attn"
        or source_cfg.model.video_backbone.name != "wan22_ti2v_5b"
        or not arch.use_proprioception
        or int(arch.state_dim) != source_dim
        or source_dim not in (80, joint_dim)
    ):
        raise ValueError(f"Expected an Alpha Foundation or D01 joint checkpoint: {weights}")

    # Upstream merges these overrides with the saved component and tokenizer specs.
    # Keep the config model-only: the Foundation's mixture and normalization are not D01's.
    cfg = OmegaConf.create({"model": {"architecture": {"action_dim": joint_dim, "state_dim": joint_dim}}})
    empty_init = os.environ.get("OPENWAM_EMPTY_INIT") == "1"
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(seed)
        with _empty_parameters() if empty_init else nullcontext():
            _, model, _ = build_architecture_from_ckpt_dir(
                str(weights.parent), weights_required=False, override_cfg=cfg
            )
        if empty_init and source_dim != joint_dim:
            # Only these three Linear modules contain the four changed joint axes.
            # All other parameters are filled from the Foundation without allocating
            # and randomly initializing billions of throwaway CPU values first.
            for name in ("action_backbone.action_encoder", "action_backbone.action_decoder", "proprio_encoder"):
                layer = model.get_submodule(name)
                layer.to_empty(device="cpu")
                layer.reset_parameters()

    if tactile is not None:
        from sharpa_policy_zoo.openwam.tactile import attach_tactile

        attach_tactile(
            model,
            tactile["encoder"],
            seed=seed,
            lingbot_source=tactile.get("lingbot_source"),
            lingbot_bundle=tactile.get("lingbot_bundle"),
            lingbot_sha256=tactile.get("lingbot_sha256"),
        )
    target = model.state_dict()
    state = load_file(str(weights), device="cpu")
    if state.keys() != target.keys():
        missing = sorted(target.keys() - state.keys())
        extra = sorted(state.keys() - target.keys())
        raise ValueError(f"Checkpoint tensor keys differ: missing={missing}, unexpected={extra}")

    # Only the semantic joint axes of these tensors change. Reuse the official
    # constructor's initialization, and reject unexpected backbone/config drift.
    joint_axes = {
        "action_backbone.action_encoder.weight": 1,
        "action_backbone.action_decoder.weight": 0,
        "action_backbone.action_decoder.bias": 0,
        "proprio_encoder.weight": 1,
    }
    reinitialized = {}
    for name, tensor in target.items():
        source_shape = list(state[name].shape)
        target_shape = list(tensor.shape)
        expected_shape = target_shape.copy()
        if name in joint_axes:
            expected_shape[joint_axes[name]] = source_dim
        if source_shape != expected_shape:
            raise ValueError(f"{name}: expected checkpoint shape {expected_shape}, found {source_shape}")
        if source_shape != target_shape:
            state[name] = tensor
            reinitialized[name] = {"source_shape": source_shape, "target_shape": target_shape}
    report = dict(
        source=str(weights),
        source_dim=source_dim,
        target_dim=joint_dim,
        seed=seed,
        reused_count=len(state) - len(reinitialized),
        reinitialized=reinitialized,
    )
    model.load_state_dict(state, strict=True, assign=True)
    if any(p.is_meta for p in model.parameters()):
        raise ValueError("Checkpoint did not fill every parameter in the empty skeleton")
    del state, target
    model.set_dtype_device(dtype, torch.device(device))
    if tactile is not None:
        model.tactile_context.to(dtype=dtype, device=torch.device(device))
    model.freeze_modules(list(cfg.model.freeze))
    model.init_training_schedulers(1000)
    training = source_cfg.get("training", {})
    model.set_training_runtime(
        use_gradient_checkpointing=bool(training.get("use_gradient_checkpointing", False)),
        use_gradient_checkpointing_offload=bool(training.get("use_gradient_checkpointing_offload", False)),
        min_timestep_boundary=float(training.get("min_timestep_boundary", 0.0)),
        max_timestep_boundary=float(training.get("max_timestep_boundary", 1.0)),
    )
    return model, cfg, report
