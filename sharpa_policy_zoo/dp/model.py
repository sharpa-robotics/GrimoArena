# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

# The 1D conditional UNet and the image encoder are ported from Diffusion Policy
# (https://github.com/real-stanford/diffusion_policy, MIT) via XPolicyLab; see NOTICE.md.
# Changes: explicit DPConfig instead of Hydra, the inpainting and local-condition paths removed, einops replaced
# by tensor ops, and a built-in DDPM scheduler instead of diffusers'.

"""Diffusion Policy: a 1D conditional UNet that denoises a chunk of action targets given recent observations."""

from __future__ import annotations

import math
import torch
import torchvision
from dataclasses import asdict, dataclass
from torch import nn
from torch.nn import functional as F


@dataclass
class DPConfig:
    """Diffusion Policy input, architecture and diffusion settings, saved with every checkpoint."""

    track: str
    """Benchmark track; ``mobile_tactile`` appends the fingertip force/torque vector to the state and ``mobile`` adds the
    base velocity to state and action."""

    state_dim: int
    """Length of the model state: the joints, then the measured base velocity on the mobile tracks, then the
    tactile vector on the tactile tracks."""

    action_dim: int
    """Length of each step of the horizon: a target for every joint, followed on the mobile tracks by the base
    velocity command."""

    camera_names: tuple[str, ...]
    action_mode: str = "absolute"
    """``absolute``: the joint targets are positions; ``delta``: they are offsets from the current joint state.
    Base velocity commands are absolute in both modes."""

    n_obs_steps: int = 3
    """Number of past control steps, ending at the current one, that condition the prediction."""

    horizon: int = 16
    """Length of the denoised sequence; it starts at the oldest observed step."""

    n_action_steps: int = 8
    """Number of predicted targets after the current step that are executed before the next prediction."""

    image_height: int = 240
    image_width: int = 320
    """Images are resized to this size without padding."""

    down_dims: tuple[int, ...] = (256, 512, 1024)
    kernel_size: int = 5
    n_groups: int = 8
    diffusion_step_embed_dim: int = 128
    num_train_timesteps: int = 100
    num_inference_steps: int = 100
    tactile_clip: float | None = 5.0
    """Bound on the normalized tactile values, in standard deviations; None disables clipping."""

    full_chunks_only: bool = False
    """Train only on rows whose executed targets all lie inside the episode. Off, every row is used and targets past
    the episode end repeat the last one, as the original's padding of ``n_action_steps - 1`` steps does."""

    signed_images: bool = True
    """Images in [0, 1] are mapped to [-1, 1] before the ImageNet normalization, as in the original."""

    def __post_init__(self):
        assert self.n_obs_steps - 1 + self.n_action_steps <= self.horizon, "Executed steps must fit in the horizon"
        assert self.action_mode in ("absolute", "delta"), f"Unknown action_mode {self.action_mode}"

    def to_dict(self) -> dict:
        return {**asdict(self), "camera_names": list(self.camera_names), "down_dims": list(self.down_dims)}

    @classmethod
    def from_dict(cls, values: dict) -> DPConfig:
        # Runs saved before action_mode existed predicted deltas; runs saved before signed_images normalized [0, 1].
        values = {"action_mode": "delta", "signed_images": False, **values}
        return cls(**{**values, "camera_names": tuple(values["camera_names"]), "down_dims": tuple(values["down_dims"])})


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        half_dim = self.dim // 2
        scale = math.log(10000) / (half_dim - 1)
        freqs = torch.exp(torch.arange(half_dim, device=x.device) * -scale)
        angles = x[:, None].float() * freqs[None, :]
        return torch.cat((angles.sin(), angles.cos()), dim=-1)


class Conv1dBlock(nn.Module):
    """Conv1d, GroupNorm, Mish."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, n_groups: int = 8):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size, padding=kernel_size // 2),
            nn.GroupNorm(n_groups, out_channels),
            nn.Mish(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ConditionalResidualBlock1D(nn.Module):
    """Two Conv1d blocks with FiLM conditioning (per-channel scale and bias) between them."""

    def __init__(self, in_channels: int, out_channels: int, cond_dim: int, kernel_size: int, n_groups: int):
        super().__init__()
        self.blocks = nn.ModuleList([
            Conv1dBlock(in_channels, out_channels, kernel_size, n_groups),
            Conv1dBlock(out_channels, out_channels, kernel_size, n_groups),
        ])
        self.out_channels = out_channels
        self.cond_encoder = nn.Sequential(nn.Mish(), nn.Linear(cond_dim, out_channels * 2))
        self.residual_conv = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        out = self.blocks[0](x)
        scale, bias = self.cond_encoder(cond).reshape(len(cond), 2, self.out_channels, 1).unbind(1)
        out = self.blocks[1](scale * out + bias)
        return out + self.residual_conv(x)


class ConditionalUnet1D(nn.Module):
    """Predict the noise in a (batch, horizon, input_dim) sequence from the diffusion step and a global condition."""

    def __init__(self, input_dim: int, global_cond_dim: int, config: DPConfig):
        super().__init__()
        all_dims = [input_dim, *config.down_dims]
        in_out = list(zip(all_dims[:-1], all_dims[1:]))
        dsed = config.diffusion_step_embed_dim
        cond_dim = dsed + global_cond_dim
        kernel_size, n_groups = config.kernel_size, config.n_groups

        def block(dim_in: int, dim_out: int) -> ConditionalResidualBlock1D:
            return ConditionalResidualBlock1D(dim_in, dim_out, cond_dim, kernel_size, n_groups)

        self.diffusion_step_encoder = nn.Sequential(
            SinusoidalPosEmb(dsed), nn.Linear(dsed, dsed * 4), nn.Mish(), nn.Linear(dsed * 4, dsed)
        )
        self.down_modules = nn.ModuleList()
        for index, (dim_in, dim_out) in enumerate(in_out):
            is_last = index == len(in_out) - 1
            downsample = nn.Identity() if is_last else nn.Conv1d(dim_out, dim_out, 3, 2, 1)
            self.down_modules.append(nn.ModuleList([block(dim_in, dim_out), block(dim_out, dim_out), downsample]))
        mid_dim = all_dims[-1]
        self.mid_modules = nn.ModuleList([block(mid_dim, mid_dim), block(mid_dim, mid_dim)])
        self.up_modules = nn.ModuleList()
        for index, (dim_in, dim_out) in enumerate(reversed(in_out[1:])):
            is_last = index == len(in_out) - 1
            upsample = nn.Identity() if is_last else nn.ConvTranspose1d(dim_in, dim_in, 4, 2, 1)
            self.up_modules.append(nn.ModuleList([block(dim_out * 2, dim_in), block(dim_in, dim_in), upsample]))
        start_dim = config.down_dims[0]
        self.final_conv = nn.Sequential(
            Conv1dBlock(start_dim, start_dim, kernel_size, n_groups), nn.Conv1d(start_dim, input_dim, 1)
        )

    def forward(self, sample: torch.Tensor, timesteps: torch.Tensor, global_cond: torch.Tensor) -> torch.Tensor:
        """Return the predicted noise for ``sample`` (B, T, D) at diffusion ``timesteps`` (B,)."""
        x = sample.transpose(1, 2)
        cond = torch.cat([self.diffusion_step_encoder(timesteps), global_cond], dim=-1)
        skips = []
        for resnet, resnet2, downsample in self.down_modules:
            x = resnet2(resnet(x, cond), cond)
            skips.append(x)
            x = downsample(x)
        for mid in self.mid_modules:
            x = mid(x, cond)
        for resnet, resnet2, upsample in self.up_modules:
            x = torch.cat((x, skips.pop()), dim=1)
            x = upsample(resnet2(resnet(x, cond), cond))
        return self.final_conv(x).transpose(1, 2)


def resnet18_group_norm() -> nn.Module:
    """Return a randomly initialized ResNet18 trunk with GroupNorm (16 channels per group); outputs 512 features."""
    resnet = torchvision.models.resnet18(
        weights=None, norm_layer=lambda channels: nn.GroupNorm(channels // 16, channels)
    )
    resnet.fc = nn.Identity()
    return resnet


class MultiCameraEncoder(nn.Module):
    """One ResNet18 per camera; returns the concatenated image features followed by the normalized state."""

    feature_dim = 512
    """Features per camera."""

    def __init__(self, num_cameras: int, signed_images: bool = True):
        super().__init__()
        self.signed_images = signed_images
        self.backbones = nn.ModuleList([resnet18_group_norm() for _ in range(num_cameras)])
        self.register_buffer("image_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("image_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)

    def forward(self, images: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        """Encode ``images`` (N, cameras, 3, H, W) in [0, 1] and ``state`` (N, state_dim) into (N, features)."""
        if self.signed_images:
            images = images * 2 - 1
        features = [
            backbone((images[:, index] - self.image_mean) / self.image_std)
            for index, backbone in enumerate(self.backbones)
        ]
        return torch.cat([*features, state], dim=-1)


class DDPMScheduler:
    """DDPM with the squared-cosine beta schedule, epsilon prediction, sample clipping and fixed-small variance.

    It matches diffusers' ``DDPMScheduler`` with ``beta_schedule="squaredcos_cap_v2"``, ``clip_sample=True`` and
    ``variance_type="fixed_small"`` when every training timestep is used for sampling.
    """

    def __init__(self, num_train_timesteps: int, max_beta: float = 0.999):
        def alpha_bar(t: float) -> float:
            return math.cos((t + 0.008) / 1.008 * math.pi / 2) ** 2

        steps = num_train_timesteps
        betas = [min(1 - alpha_bar((i + 1) / steps) / alpha_bar(i / steps), max_beta) for i in range(steps)]
        self.num_train_timesteps = steps
        self.betas = torch.tensor(betas, dtype=torch.float32)
        self.alphas_cumprod = torch.cumprod(1.0 - self.betas, dim=0)

    def add_noise(self, sample: torch.Tensor, noise: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        """Return ``sample`` diffused to ``timesteps`` (B,) with ``noise``."""
        alpha_bar = self.alphas_cumprod.to(sample.device)[timesteps].view(-1, *[1] * (sample.dim() - 1))
        return alpha_bar.sqrt() * sample + (1 - alpha_bar).sqrt() * noise

    def step(self, eps: torch.Tensor, t: int, sample: torch.Tensor, generator: torch.Generator | None = None):
        """Return the sample at step ``t - 1`` given the predicted noise ``eps`` at step ``t``."""
        alpha_bar = self.alphas_cumprod[t].item()
        alpha_bar_prev = self.alphas_cumprod[t - 1].item() if t > 0 else 1.0
        beta = 1 - alpha_bar / alpha_bar_prev
        original = ((sample - math.sqrt(1 - alpha_bar) * eps) / math.sqrt(alpha_bar)).clamp(-1, 1)
        mean = (math.sqrt(alpha_bar_prev) * beta / (1 - alpha_bar)) * original + (
            math.sqrt(1 - beta) * (1 - alpha_bar_prev) / (1 - alpha_bar)
        ) * sample
        if t == 0:
            return mean
        variance = max((1 - alpha_bar_prev) / (1 - alpha_bar) * beta, 1e-20)
        noise = torch.randn(sample.shape, generator=generator, device=sample.device, dtype=sample.dtype)
        return mean + math.sqrt(variance) * noise


class DiffusionPolicy(nn.Module):
    """Diffusion Policy with an image-and-state global condition (``obs_as_global_cond`` in the original)."""

    def __init__(self, config: DPConfig):
        super().__init__()
        self.config = config
        self.obs_encoder = MultiCameraEncoder(len(config.camera_names), config.signed_images)
        obs_feature_dim = MultiCameraEncoder.feature_dim * len(config.camera_names) + config.state_dim
        self.model = ConditionalUnet1D(config.action_dim, obs_feature_dim * config.n_obs_steps, config)
        self.scheduler = DDPMScheduler(config.num_train_timesteps)

    def global_cond(self, images: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        """Encode ``images`` (B, To, cameras, 3, H, W) and ``state`` (B, To, state_dim) into (B, To * features)."""
        batch, n_obs = state.shape[:2]
        features = self.obs_encoder(images.flatten(0, 1), state.flatten(0, 1))
        return features.reshape(batch, n_obs * features.shape[-1])

    def compute_loss(self, images: torch.Tensor, state: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """Return the noise-prediction MSE for normalized ``actions`` (B, horizon, action_dim) in [-1, 1]."""
        cond = self.global_cond(images, state)
        noise = torch.randn_like(actions)
        timesteps = torch.randint(0, self.scheduler.num_train_timesteps, (len(actions),), device=actions.device)
        predicted = self.model(self.scheduler.add_noise(actions, noise, timesteps), timesteps, cond)
        return F.mse_loss(predicted.float(), noise)

    def forward(self, images: torch.Tensor, state: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """Return the training loss; see ``compute_loss``."""
        return self.compute_loss(images, state, actions)

    @torch.no_grad()
    def sample(self, images: torch.Tensor, state: torch.Tensor, generator: torch.Generator | None = None):
        """Return normalized actions (B, horizon, action_dim) denoised from Gaussian noise."""
        cond = self.global_cond(images, state)
        shape = (len(state), self.config.horizon, self.config.action_dim)
        trajectory = torch.randn(shape, generator=generator, device=state.device)
        stride = self.scheduler.num_train_timesteps // self.config.num_inference_steps
        assert stride == 1, "Only full-length DDPM sampling is implemented"
        for t in reversed(range(self.scheduler.num_train_timesteps)):
            timesteps = torch.full((shape[0],), t, device=state.device, dtype=torch.long)
            eps = self.model(trajectory, timesteps, cond).float()
            trajectory = self.scheduler.step(eps, t, trajectory, generator)
        return trajectory
