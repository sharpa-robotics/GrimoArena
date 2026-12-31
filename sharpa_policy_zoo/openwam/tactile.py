# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Fingertip deformation (deform3) tokens appended to OpenWAM's text context.

Both encoders map the ten current-frame deform3 maps ``(B, 10, 60, 60, 3) uint8`` (D01 sensor order:
left thumb..little, right thumb..little) to ten 256-d tokens. A per-model LayerNorm + zero-initialized
Linear lifts them to the context width; the tokens are appended after the proprio token, so the video
and action branches both attend to them.

* ``cnn``: one small CNN shared by all fingers, trained from scratch with the policy.
* ``cnn_lingbot``: the same CNN plus a per-finger residual from frozen LingBot-Touch Tiny, added before
  the CNN's LayerNorm; the residual readout ends in a zero-initialized Linear, so it starts equal to ``cnn``.

The LingBot branch is ``lingbot_residual.LingBotResidual``: LingBot reads the
indentation-depth gray rebuilt from deform3 (displacement along the calibrated pad normal / normal gain, then the
simulator's gray rule), not the Z channel. The frozen encoder lives outside the module tree and the checkpoint.
"""

from __future__ import annotations

import numpy as np
import torch
import types
from torch import nn

TACTILE_KINDS = ("cnn", "cnn_lingbot")
NUM_FINGERTIPS = 10
MAP_SHAPE = (60, 60, 3)
TOKEN_DIM = 256
# TacMap code of zero displacement per XYZ channel; codes are sign(d) * sqrt(|d| / 0.00022 mm) around it.
ZERO_CODE = (128.0, 128.0, 64.0)
CODE_SCALE = 64.0
DEFORM3_MM_PER_CODE_SQUARED = 0.00022
SITE_KINDS = ("TH", "4F", "4F", "4F", "4F", "TH", "4F", "4F", "4F", "4F")
"""Calibration map (thumb or four-finger) of each fingertip in sensor order."""
# H5 locations of the lossless deform3 maps; row 0 is the initial physics sample.
DEFORM3_INITIAL = "simulation/trajectory/demo_0/initial_physics/tactile/deform3"
DEFORM3_ROWS = "simulation/trajectory/demo_0/physics/tactile/deform3"
LINGBOT_GAIN = 1.0
"""Gray intensity factor of LingBot's input; 1.0 keeps the simulator's gray scale, which matches real Sharpa gray."""


def read_deform3(reader, row: int) -> np.ndarray:
    """Return the ten deform3 maps recorded at ``row`` of an EpisodeReader, ``(10, 60, 60, 3) uint8``."""
    import h5py

    if reader._file is None:
        reader._file = h5py.File(reader.path, "r")
    file = reader._file
    if row == 0:
        maps = file[DEFORM3_INITIAL][0]
    else:
        dataset = file[DEFORM3_ROWS]
        assert dataset.shape[1:] == (NUM_FINGERTIPS, *MAP_SHAPE), f"{reader.path} deform3 has shape {dataset.shape}"
        assert row - 1 < dataset.shape[0], f"{reader.path} has no deform3 for row {row}"
        maps = dataset[row - 1]
    assert maps.shape == (NUM_FINGERTIPS, *MAP_SHAPE) and maps.dtype == np.uint8, f"{reader.path} deform3 row {row}"
    return maps


def normalize_deform3(maps: torch.Tensor) -> torch.Tensor:
    """``(..., 60, 60, 3)`` codes -> ``(..., 3, 60, 60)`` float: 0 without contact, |x| < 1 in practice."""
    zero = maps.new_tensor(ZERO_CODE, dtype=torch.float32)
    x = (maps.float() - zero) / CODE_SCALE
    return x.movedim(-1, -3)


def decode_deform3_mm(maps: torch.Tensor) -> torch.Tensor:
    """uint8 ``[..., 3]`` codes -> signed displacement in the sensor frame, millimetres, float32."""
    signed = maps.float() - maps.new_tensor(ZERO_CODE, dtype=torch.float32)
    return torch.sign(signed) * signed * signed * DEFORM3_MM_PER_CODE_SQUARED


def _conv(cin, cout, kernel, stride):
    return [nn.Conv2d(cin, cout, kernel, stride, kernel // 2), nn.GroupNorm(8, cout), nn.SiLU()]


class TactileCNN(nn.Module):
    """Shared per-finger CNN: 3x60x60 -> 4x4x128 -> 256, plus a learned embedding per fingertip."""

    def __init__(self, dim: int = TOKEN_DIM):
        super().__init__()
        self.net = nn.Sequential(
            *_conv(3, 32, 5, 2),
            *_conv(32, 64, 3, 2),
            *_conv(64, 128, 3, 2),
            *_conv(128, 128, 3, 1),
            nn.AdaptiveAvgPool2d(4),
            nn.Flatten(),
            nn.Linear(128 * 16, dim),
        )
        self.finger = nn.Parameter(torch.zeros(NUM_FINGERTIPS, dim))
        nn.init.normal_(self.finger, std=0.02)
        self.norm = nn.LayerNorm(dim)

    def forward(self, maps: torch.Tensor, residual: torch.Tensor | None = None) -> torch.Tensor:
        """``(B, 10, 60, 60, 3)`` codes -> ``(B, 10, 256)``; ``residual`` (same shape) is added before the norm."""
        batch = maps.shape[0]
        dtype = self.finger.dtype
        x = normalize_deform3(maps).to(dtype).flatten(0, 1)
        tokens = self.net(x).view(batch, NUM_FINGERTIPS, -1) + self.finger
        if residual is not None:
            tokens = tokens + residual.to(tokens.dtype)
        return self.norm(tokens)


class TactileContext(nn.Module):
    """Encoder tokens -> LayerNorm -> zero-initialized Linear to the context width."""

    def __init__(self, kind: str, context_dim: int, *, lingbot_source=None, lingbot_bundle=None, lingbot_sha256=None):
        """Build the CNN modules; ``cnn_lingbot`` then adds the LingBot readout in its own RNG branch.

        Args:
            kind: One of ``TACTILE_KINDS``.
            context_dim: Width of the policy's text context.
            lingbot_source: lingbot-touch checkout (commit dec8025), for ``cnn_lingbot``.
            lingbot_bundle: LingBot-Touch Tiny directory holding ``encoder.pt``, for ``cnn_lingbot``.
            lingbot_sha256: Expected sha256 of ``encoder.pt``, checked when the encoder loads.
        """
        super().__init__()
        if kind not in TACTILE_KINDS:
            raise ValueError(f"Unknown tactile encoder {kind!r}; expected one of {TACTILE_KINDS}")
        self.kind = kind
        self.encoder = TactileCNN()
        self.norm = nn.LayerNorm(TOKEN_DIM)
        self.proj = nn.Linear(TOKEN_DIM, context_dim)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)
        self.lingbot = None
        if kind == "cnn_lingbot":
            if not lingbot_source or not lingbot_bundle:
                raise ValueError("The cnn_lingbot tactile encoder needs the lingbot-touch source and the Tiny bundle")
            from sharpa_policy_zoo.openwam.lingbot_residual import LingBotResidual

            # A forked RNG keeps the main stream untouched, so both encoders build the same shared modules.
            with torch.random.fork_rng(devices=[]):
                self.lingbot = LingBotResidual(
                    str(lingbot_source), str(lingbot_bundle), lingbot_sha256, gain=LINGBOT_GAIN, width=TOKEN_DIM
                )

    def forward(self, maps: torch.Tensor) -> torch.Tensor:
        assert maps.dtype == torch.uint8 and tuple(maps.shape[1:]) == (NUM_FINGERTIPS, *MAP_SHAPE), tuple(maps.shape)
        residual = None if self.lingbot is None else self.lingbot(maps)
        return self.proj(self.norm(self.encoder(maps, residual=residual)))


def attach_tactile(
    architecture, kind: str, *, seed: int = 42, lingbot_source=None, lingbot_bundle=None, lingbot_sha256=None
):
    """Register ``architecture.tactile_context`` and append its ten tokens after the proprio token.

    Each forward takes ``_tactile_deform3`` ``(B, 10, 60, 60, 3) uint8`` from the pipeline inputs, or else from
    ``architecture.tactile_deform3_current`` (set around ``generate``).
    """
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed + 7919)
        module = TactileContext(
            kind,
            int(architecture.context_dim),
            lingbot_source=lingbot_source,
            lingbot_bundle=lingbot_bundle,
            lingbot_sha256=lingbot_sha256,
        )
    dtype = getattr(architecture, "_dtype", None) or torch.float32
    device = getattr(architecture, "_device", None) or torch.device("cpu")
    architecture.tactile_context = module.to(dtype=dtype, device=device)
    architecture.tactile_deform3_current = None
    original = architecture._append_proprio_context_token

    def append_with_tactile(self, pipeline_inputs, proprio):
        pipeline_inputs = dict(pipeline_inputs)
        maps = pipeline_inputs.pop("_tactile_deform3", None)
        if maps is None:
            maps = self.tactile_deform3_current
        updated = original(pipeline_inputs, proprio)
        if maps is None:
            raise ValueError("This tactile policy requires _tactile_deform3 in every forward")
        context = updated["context"]
        maps = torch.as_tensor(maps).to(device=context.device, non_blocking=True)
        if maps.ndim == 4:
            maps = maps.unsqueeze(0)
        tokens = self.tactile_context(maps).to(dtype=context.dtype)
        if tokens.shape[0] != context.shape[0]:
            if tokens.shape[0] == 1:
                tokens = tokens.expand(context.shape[0], -1, -1)
            else:
                raise ValueError(f"Batch mismatch between context and tactile: {context.shape[0]} vs {tokens.shape[0]}")
        mask = updated.get("context_mask")
        if mask is None:
            mask = torch.ones(context.shape[:2], dtype=torch.bool, device=context.device)
        updated["context"] = torch.cat([context, tokens], dim=1)
        updated["context_mask"] = torch.cat(
            [mask, torch.ones(tokens.shape[:2], dtype=torch.bool, device=context.device)], dim=1
        )
        return updated

    architecture._append_proprio_context_token = types.MethodType(append_with_tactile, architecture)
    return architecture.tactile_context


def tactile_spec(architecture) -> dict | None:
    """Return the export metadata of an attached tactile encoder; None without one."""
    module = getattr(architecture, "tactile_context", None)
    if module is None:
        return None
    spec = dict(encoder=module.kind, input="deform3", token_dim=TOKEN_DIM, tokens=NUM_FINGERTIPS)
    spec.update(zero_code=list(ZERO_CODE), code_scale=CODE_SCALE)
    if module.lingbot is not None:
        from sharpa_policy_zoo.openwam import lingbot_residual

        source, bundle, sha256 = module.lingbot._spec
        spec.update(
            lingbot_source=source,
            lingbot_bundle=bundle,
            lingbot_sha256=sha256,
            lingbot_gain=module.lingbot.input.gain,
            lingbot_layout=lingbot_residual.LINGBOT_LAYOUT,
            lingbot_points=lingbot_residual.LINGBOT_POINTS,
            lingbot_input="indentation_gray_v1",
        )
    return spec
