# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Frozen LingBot-Touch Tiny branch of the ``cnn_lingbot`` tactile encoder.

The path is deform3 -> indentation gray -> LingBot tokens -> per-finger residual.

LingBot-Touch (https://github.com/Robbyant/lingbot-touch, Apache-2.0) is not vendored: ``lingbot_src`` points at a
checkout of commit dec8025 and ``lingbot_bundle`` at the Tiny weights, whose sha256 is checked on load. The encoder
is held outside the module tree, so it is never optimised, averaged, saved in checkpoints or loaded from them.

The fingertip geometry is ``assets/deform3_geometry_v1.npz`` (md5 637dff194852a2b4693bb9921fd791a7). ``LingBotInput``
is also held outside the module tree, so it stays float32 when DeepSpeed casts the policy to bf16 (bf16 normals and
sampling weights would break the exact gray). The frozen latents are cast to the readout's dtype (bf16 in training)
before the first Linear.

Input path, identical in training and serving:

1. deform3 codes -> displacement in mm -> normal value ``d . n_S`` (per-pixel inward pad normal) -> indentation
   depth ``normal value / normal_gain``. This is the simulator's ``normal_distance`` up to code quantisation.
2. Depth -> the simulator's TacMap grayscale (``sharpa_d01/tactile/normal_distance.py``: 5 um per level below
   0.5 mm, 30 um above, uint8, OpenCV-exact 3x3 Gaussian), masked to valid taxels, times ``gain`` (1.0).
   LingBot was pretrained on real Sharpa decoded gray, whose value scale this matches (median finger peak 113 vs
   116 real); the normal value itself would sit about 2.3x lower.
3. Per hand, the 60x60 gray goes onto LingBot's own 240x240 Sharpa grid (exact bilinear back-projection), the left
   hand is flipped to canonical right, and LingBot's fixed ``visuotactile_deformation240_canonical_right_v1`` map
   samples 200 points per finger. Steps 3 are one fixed linear map per hand, precomputed here.
4. Signal ``[2B, T=2, 5, 200, 3]`` with X = Y = 0 and Z = gray / 255 (the current frame twice: Tiny's tubelet is 2).
"""

from __future__ import annotations

import hashlib
import json
import math
import numpy as np
import sys
import torch
import torch.nn.functional as F
from pathlib import Path
from torch import nn

from sharpa_policy_zoo.openwam.tactile import SITE_KINDS, decode_deform3_mm

LINGBOT_LAYOUT = "visuotactile_deformation240_canonical_right_v1"
LINGBOT_POINTS = 200
LINGBOT_WIDTH = 768
GEOMETRY_ASSET = Path(__file__).parent / "assets" / "deform3_geometry_v1.npz"


def _import_lingbot(lingbot_src: str | Path) -> None:
    source = str(Path(lingbot_src).resolve())
    assert (Path(source) / "tactile_jepa_inference").is_dir(), f"{source} is not a lingbot-touch checkout"
    if source not in sys.path:
        sys.path.insert(0, source)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def gray_kernel() -> torch.Tensor:
    """The simulator's 3x3 uint8 fixed-point Gaussian (OpenCV ``getGaussianKernel(3, 1.5)``), summing to 65536."""
    size, sigma = 3, 1.5
    raw = [math.exp(-((i - (size - 1) / 2) ** 2) / (2 * sigma * sigma)) for i in range(size)]
    weights = [w / sum(raw) for w in raw]
    fixed = [0.0] * size
    error = 0.0
    for i in range(size // 2):
        value = weights[i] * 256 + error
        fixed[i] = fixed[-i - 1] = round(value)
        error = value - fixed[i]
    fixed[size // 2] = 256 - 2 * sum(fixed[: size // 2])
    kernel = torch.tensor(np.outer(fixed, fixed), dtype=torch.float32)
    assert float(kernel.sum()) == 65536.0
    return kernel


def back_projection_rows() -> np.ndarray:
    """``[240, 60]`` bilinear weights placing the 60-grid (240-pixels 0, 4, ..., 236) back on the 240 grid."""
    pos = np.arange(240) / 4.0
    i0 = np.minimum(np.floor(pos).astype(int), 59)
    i1 = np.minimum(i0 + 1, 59)
    w1 = pos - i0
    w1[i0 == 59] = 0
    rows = np.zeros((240, 60), np.float64)
    rows[np.arange(240), i0] += 1 - w1
    rows[np.arange(240), i1] += w1
    return rows


def sampling_matrices(lingbot_src: str | Path) -> np.ndarray:
    """``[2 (left, right), 5, 200, 3600]``: 60x60 gray of one finger -> LingBot's 200 points, as LingBot samples them."""
    _import_lingbot(lingbot_src)
    from data_interfaces import pretraining_sampling as sampling

    payload = (Path(sampling.__file__).parent / "data" / "pretraining_sampling_maps_v1.json").read_bytes()
    assert hashlib.sha256(payload).hexdigest() == sampling._MAP_SHA256, "LingBot sampling map checksum mismatch"
    entry = json.loads(payload)["layouts"][LINGBOT_LAYOUT]["entries"][str(LINGBOT_POINTS)]
    indices = np.asarray(entry["indices"], np.int64)
    weights = np.asarray(entry["weights"], np.float64)
    assert indices.shape[:2] == (5, LINGBOT_POINTS) and weights.shape == indices.shape
    rows = back_projection_rows()
    out = np.zeros((2, 5, LINGBOT_POINTS, 60 * 60), np.float64)
    for side, flip in ((0, True), (1, False)):
        for f in range(5):
            for m in range(LINGBOT_POINTS):
                for idx, w in zip(indices[f, m], weights[f, m]):
                    r, c = divmod(int(idx), 240)
                    r = 239 - r if flip else r
                    out[side, f, m] += w * np.outer(rows[r], rows[c]).ravel()
    return out.astype(np.float32)


def load_lingbot_encoder(lingbot_src: str | Path, bundle: str | Path, sha256: str | None, device) -> nn.Module:
    """Load LingBot-Touch Tiny frozen in eval mode, after checking the weights' sha256."""
    _import_lingbot(lingbot_src)
    from tactile_jepa_inference import load_encoder

    weights = Path(bundle) / "encoder.pt"
    if sha256 is not None:
        assert sha256_file(weights) == sha256, f"{weights} sha256 differs from the run config"
    encoder = load_encoder(str(bundle), device=str(device))
    encoder.requires_grad_(False)
    return encoder.eval()


class LingBotInput(nn.Module):
    """deform3 codes ``[B, 10, 60, 60, 3]`` -> LingBot signal ``[2B, 2, 5, 200, 3]`` (left hands first), no parameters."""

    def __init__(self, lingbot_src: str | Path, gain: float = 1.0, geometry: Path = GEOMETRY_ASSET):
        super().__init__()
        with np.load(geometry) as asset:
            kinds = [str(k) for k in asset["kinds"]]
            site = [kinds.index(kind) for kind in SITE_KINDS]
            normals = asset["normals"][site]
            valid = asset["valid"][site]
            gains = asset["normal_gain"][site]
        self.gain = float(gain)
        # torch.tensor (not from_numpy) so the buffers follow a surrounding torch.device context.
        self.register_buffer("normals", torch.tensor(normals, dtype=torch.float32), persistent=False)
        self.register_buffer("valid", torch.tensor(valid, dtype=torch.bool), persistent=False)
        self.register_buffer("inv_gain", torch.tensor(1.0 / gains, dtype=torch.float32), persistent=False)
        self.register_buffer("kernel", gray_kernel()[None, None], persistent=False)
        self.register_buffer("sampling", torch.tensor(sampling_matrices(lingbot_src)), persistent=False)
        _import_lingbot(lingbot_src)
        from data_interfaces.sampling import load_reference_geometry

        reference = load_reference_geometry("visuotactile", LINGBOT_POINTS)
        self.register_buffer(
            "pos_xyz", torch.tensor(reference["pos_xyz"].numpy(), dtype=torch.float32), persistent=False
        )
        self.register_buffer(
            "coverage", torch.tensor(reference["coverage_mask"].numpy(), dtype=torch.bool), persistent=False
        )

    def depth_mm(self, codes: torch.Tensor) -> torch.Tensor:
        """Indentation depth per taxel, ``[B, 10, 60, 60]`` mm (the simulator's ``normal_distance``)."""
        normal_value = (decode_deform3_mm(codes) * self.normals).sum(-1)
        return (normal_value * self.inv_gain[:, None, None]).clamp_min(0.0)

    def gray(self, codes: torch.Tensor) -> torch.Tensor:
        """TacMap grayscale per taxel, ``[B, 10, 60, 60]`` float in 0..255, times ``gain``."""
        mm = self.depth_mm(codes)
        pixels = torch.where(mm < 0.5, mm / 0.005, (mm - 0.5) / 0.03 + 100).clamp(0, 255).floor()
        h, w = pixels.shape[-2:]
        padded = F.pad(pixels.reshape(-1, 1, h, w), (1, 1, 1, 1), mode="reflect")
        blurred = ((F.conv2d(padded, self.kernel) + 32768) / 65536).floor().reshape_as(pixels)
        blurred = blurred.masked_fill(~self.valid, 0)
        return (blurred * self.gain).clamp(0, 255)

    def forward(self, codes: torch.Tensor) -> torch.Tensor:
        gray = self.gray(codes).reshape(codes.shape[0], 2, 5, 60 * 60)
        sampled = torch.einsum("bsfp,sfmp->sbfm", gray, self.sampling)  # [2 (left, right), B, 5, 200]
        z = (sampled.reshape(-1, 5, LINGBOT_POINTS) / 255.0).clamp(0, 1)
        signal = torch.zeros(z.shape[0], 2, 5, LINGBOT_POINTS, 3, dtype=torch.float32, device=z.device)
        signal[..., 2] = z[:, None]
        return signal


class LingBotResidual(nn.Module):
    """Per-finger residual from frozen LingBot-Touch Tiny tokens, ``[B, 10, 256]``; zero at initialisation.

    Each hand's 1000 tokens (5 fingers x 200 points, one tubelet) are read by 5 learnable queries (one per finger)
    through one cross-attention block, as LingBot's README recommends for downstream use.
    """

    def __init__(
        self, lingbot_src: str, bundle: str, sha256: str | None, gain: float = 1.0, width: int = 256, heads: int = 4
    ):
        super().__init__()
        self.kv_proj = nn.Linear(LINGBOT_WIDTH, width)
        self.pos_proj = nn.Linear(3, width)
        self.finger_embed = nn.Embedding(5, width)
        self.queries = nn.Parameter(torch.randn(2, 5, width) * 0.02)
        self.q_norm = nn.LayerNorm(width)
        self.kv_norm = nn.LayerNorm(width)
        self.attn = nn.MultiheadAttention(width, heads, batch_first=True)
        self.mlp_norm = nn.LayerNorm(width)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))
        self.out = nn.Linear(width, width)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        # Held outside the module tree: not a parameter, buffer or submodule, so never trained, averaged or saved.
        object.__setattr__(self, "_spec", (lingbot_src, bundle, sha256))
        object.__setattr__(self, "_encoder", None)
        # Parameter-free and float32 whatever the policy dtype; moved to the input's device on first use.
        object.__setattr__(self, "_input", LingBotInput(lingbot_src, gain))

    @property
    def input(self) -> LingBotInput:
        return self._input

    def encoder(self, device: torch.device) -> nn.Module:
        encoder = self._encoder
        if encoder is None or next(encoder.parameters()).device != device:
            encoder = load_lingbot_encoder(*self._spec, device=device)
            object.__setattr__(self, "_encoder", encoder)
        return encoder

    @torch.no_grad()
    def tokens(self, codes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Frozen LingBot latents ``[2B, 1000, 768]`` with each token's finger id ``[1000]`` and position ``[2B, 1000, 3]``."""
        if self._input.pos_xyz.device != codes.device:
            object.__setattr__(self, "_input", self._input.to(codes.device))
        signal = self.input(codes)
        encoder = self.encoder(codes.device)
        with torch.autocast(codes.device.type, dtype=torch.bfloat16, enabled=codes.device.type == "cuda"):
            out = encoder.encode(signal, self.input.pos_xyz, self.input.coverage, modality="visuotactile")
        return out.latent.float(), out.address.finger_id, out.address.pos_xyz.float()

    def forward(self, codes: torch.Tensor) -> torch.Tensor:
        batch = codes.shape[0]
        latent, finger_id, pos = self.tokens(codes)
        dtype = self.kv_proj.weight.dtype
        latent, pos = latent.to(dtype), pos.to(dtype)
        kv = self.kv_norm(self.kv_proj(latent) + self.finger_embed(finger_id)[None] + self.pos_proj(pos))
        q = self.queries[:, None].expand(2, batch, *self.queries.shape[1:]).reshape(2 * batch, 5, -1)
        q = q + self.attn(self.q_norm(q), kv, kv, need_weights=False)[0]
        q = q + self.mlp(self.mlp_norm(q))
        residual = self.out(q).reshape(2, batch, 5, -1)  # [left/right, B, finger, width]
        return residual.permute(1, 0, 2, 3).reshape(batch, 10, -1)
