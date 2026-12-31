# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
# Ported from ACT (https://github.com/tonyzhaozh/act, MIT) via XPolicyLab; DETR code is Apache-2.0.
# Changes: explicit ACTConfig instead of argparse/environment variables, torchvision weights API,
# image normalization and the CVAE loss folded into ACTModel, separate state and action widths, and the
# padding head, which the loss never used, removed.

"""ACT: a CVAE transformer that predicts a chunk of joint targets from the robot state and camera images."""

from __future__ import annotations

import numpy as np
import torch
import torchvision
from dataclasses import asdict, dataclass, fields
from torch import nn
from torch.nn import functional as F
from torchvision.models._utils import IntermediateLayerGetter

from sharpa_policy_zoo.act.detr.position_encoding import build_position_encoding
from sharpa_policy_zoo.act.detr.transformer import TransformerEncoder, TransformerEncoderLayer, build_transformer


@dataclass
class ACTConfig:
    """ACT input, architecture and loss settings, saved with every checkpoint."""

    track: str
    """Benchmark track; ``mobile_tactile`` appends the fingertip force/torque vector to the state and ``mobile`` adds the
    base velocity to state and action."""

    state_dim: int
    """Length of the model state: the joints, then the measured base velocity on the mobile tracks, then the
    tactile vector on the tactile tracks."""

    action_dim: int
    """Length of each step of a chunk: joint targets, followed on the mobile tracks by the base velocity command."""

    camera_names: tuple[str, ...]
    delta_actions: bool = False
    """Joint targets are deltas from the observed joint state rather than absolute positions. Base velocity commands
    are absolute either way."""

    chunk_size: int = 50
    hidden_dim: int = 512
    dim_feedforward: int = 3200
    enc_layers: int = 4
    dec_layers: int = 7
    nheads: int = 8
    dropout: float = 0.1
    pre_norm: bool = False
    latent_dim: int = 32
    backbone: str = "resnet18"
    kl_weight: float = 10.0
    image_height: int = 480
    image_width: int = 640
    """Images are stretched to this size without padding."""

    tactile_clip: float | None = 5.0
    """Bound on the normalized tactile values, in standard deviations; None disables clipping."""

    def to_dict(self) -> dict:
        return {**asdict(self), "camera_names": list(self.camera_names)}

    @classmethod
    def from_dict(cls, values: dict) -> ACTConfig:
        """Return the config saved by ``to_dict``; configs saved before ``delta_actions`` existed used deltas."""
        names = {field.name for field in fields(cls)}
        values = {"delta_actions": True, **{key: value for key, value in values.items() if key in names}}
        return cls(**{**values, "camera_names": tuple(values["camera_names"])})


class FrozenBatchNorm2d(nn.Module):
    """BatchNorm2d with fixed statistics and affine parameters."""

    def __init__(self, n):
        super().__init__()
        self.register_buffer("weight", torch.ones(n))
        self.register_buffer("bias", torch.zeros(n))
        self.register_buffer("running_mean", torch.zeros(n))
        self.register_buffer("running_var", torch.ones(n))

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        state_dict.pop(prefix + "num_batches_tracked", None)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def forward(self, x):
        scale = self.weight.reshape(1, -1, 1, 1) * (self.running_var.reshape(1, -1, 1, 1) + 1e-5).rsqrt()
        bias = self.bias.reshape(1, -1, 1, 1) - self.running_mean.reshape(1, -1, 1, 1) * scale
        return x * scale + bias


class Backbone(nn.Module):
    """ResNet feature extractor returning the last layer and its sine position embedding."""

    def __init__(self, name: str, hidden_dim: int, pretrained: bool):
        super().__init__()
        weights = "IMAGENET1K_V1" if pretrained else None
        resnet = getattr(torchvision.models, name)(weights=weights, norm_layer=FrozenBatchNorm2d)
        self.body = IntermediateLayerGetter(resnet, return_layers={"layer4": "0"})
        self.position_embedding = build_position_encoding(hidden_dim)
        self.num_channels = 512 if name in ("resnet18", "resnet34") else 2048

    def forward(self, image):
        features = self.body(image)["0"]
        return features, self.position_embedding(features).to(features.dtype)


def reparametrize(mu, logvar):
    std = logvar.div(2).exp()
    return mu + std * torch.randn_like(std)


def get_sinusoid_encoding_table(n_position, d_hid):
    def get_position_angle_vec(position):
        return [position / np.power(10000, 2 * (hid_j // 2) / d_hid) for hid_j in range(d_hid)]

    sinusoid_table = np.array([get_position_angle_vec(pos_i) for pos_i in range(n_position)])
    sinusoid_table[:, 0::2] = np.sin(sinusoid_table[:, 0::2])
    sinusoid_table[:, 1::2] = np.cos(sinusoid_table[:, 1::2])
    return torch.FloatTensor(sinusoid_table).unsqueeze(0)


class DETRVAE(nn.Module):
    """CVAE whose encoder embeds the target chunk and whose transformer decoder predicts it."""

    def __init__(self, config: ACTConfig, pretrained_backbone: bool):
        super().__init__()
        hidden_dim = config.hidden_dim
        self.config = config
        self.transformer = build_transformer(config)
        encoder_layer = TransformerEncoderLayer(
            hidden_dim, config.nheads, config.dim_feedforward, config.dropout, "relu", config.pre_norm
        )
        self.encoder = TransformerEncoder(
            encoder_layer, config.enc_layers, nn.LayerNorm(hidden_dim) if config.pre_norm else None
        )
        self.action_head = nn.Linear(hidden_dim, config.action_dim)
        self.query_embed = nn.Embedding(config.chunk_size, hidden_dim)
        # One backbone shared by every camera, as in the reference implementation.
        self.backbone = Backbone(config.backbone, hidden_dim, pretrained_backbone)
        self.input_proj = nn.Conv2d(self.backbone.num_channels, hidden_dim, kernel_size=1)
        self.input_proj_robot_state = nn.Linear(config.state_dim, hidden_dim)

        self.latent_dim = config.latent_dim
        self.cls_embed = nn.Embedding(1, hidden_dim)
        self.encoder_action_proj = nn.Linear(config.action_dim, hidden_dim)
        self.encoder_joint_proj = nn.Linear(config.state_dim, hidden_dim)
        self.latent_proj = nn.Linear(hidden_dim, self.latent_dim * 2)
        self.register_buffer("pos_table", get_sinusoid_encoding_table(1 + 1 + config.chunk_size, hidden_dim))
        self.latent_out_proj = nn.Linear(self.latent_dim, hidden_dim)
        self.additional_pos_embed = nn.Embedding(2, hidden_dim)

    def forward(self, qpos, image, actions=None, is_pad=None):
        """Predict a chunk; with ``actions`` the latent comes from the CVAE encoder, otherwise it is zero.

        Args:
            qpos: Normalized model state, ``(B, state_dim)``.
            image: Normalized images, ``(B, num_cameras, 3, H, W)``.
            actions: Normalized target chunk, ``(B, chunk_size, action_dim)``, during training.
            is_pad: Padding mask of the target chunk, ``(B, chunk_size)``, during training.

        Returns:
            ``(a_hat, (mu, logvar))``.
        """
        bs = qpos.shape[0]
        if actions is not None:
            action_embed = self.encoder_action_proj(actions)
            qpos_embed = self.encoder_joint_proj(qpos).unsqueeze(1)
            cls_embed = self.cls_embed.weight.unsqueeze(0).repeat(bs, 1, 1)
            encoder_input = torch.cat([cls_embed, qpos_embed, action_embed], dim=1).permute(1, 0, 2)
            cls_joint_is_pad = torch.zeros((bs, 2), dtype=torch.bool, device=qpos.device)
            encoder_is_pad = torch.cat([cls_joint_is_pad, is_pad], dim=1)
            pos_embed = self.pos_table.clone().detach().permute(1, 0, 2)
            encoder_output = self.encoder(encoder_input, pos=pos_embed, src_key_padding_mask=encoder_is_pad)[0]
            latent_info = self.latent_proj(encoder_output)
            mu = latent_info[:, : self.latent_dim]
            logvar = latent_info[:, self.latent_dim :]
            latent_input = self.latent_out_proj(reparametrize(mu, logvar))
        else:
            mu = logvar = None
            latent_input = self.latent_out_proj(torch.zeros((bs, self.latent_dim), device=qpos.device))

        all_cam_features = []
        all_cam_pos = []
        for cam_id in range(image.shape[1]):
            features, pos = self.backbone(image[:, cam_id])
            all_cam_features.append(self.input_proj(features))
            all_cam_pos.append(pos)
        proprio_input = self.input_proj_robot_state(qpos)
        # Fold the camera dimension into the width dimension.
        src = torch.cat(all_cam_features, dim=3)
        pos = torch.cat(all_cam_pos, dim=3)
        hs = self.transformer(
            src, None, self.query_embed.weight, pos, latent_input, proprio_input, self.additional_pos_embed.weight
        )[0]
        return self.action_head(hs), (mu, logvar)


class ACTModel(nn.Module):
    """DETRVAE with ImageNet image normalization and the L1 + KL training loss."""

    def __init__(self, config: ACTConfig, pretrained_backbone: bool = False):
        super().__init__()
        self.config = config
        self.model = DETRVAE(config, pretrained_backbone)
        self.register_buffer("image_mean", torch.tensor([0.485, 0.456, 0.406]).reshape(1, 1, 3, 1, 1))
        self.register_buffer("image_std", torch.tensor([0.229, 0.224, 0.225]).reshape(1, 1, 3, 1, 1))

    def forward(self, qpos, image, actions=None, is_pad=None):
        """Return the loss dict when ``actions`` is given, otherwise the predicted normalized chunk.

        Args:
            qpos: Normalized model state, ``(B, state_dim)``.
            image: Images in ``[0, 1]``, ``(B, num_cameras, 3, H, W)``.
            actions: Normalized target chunk for training.
            is_pad: Padding mask of the target chunk for training.

        Returns:
            ``{"l1", "kl", "loss"}`` during training, or ``(B, chunk_size, action_dim)`` at inference.
        """
        image = (image - self.image_mean) / self.image_std
        if actions is None:
            return self.model(qpos, image)[0]
        a_hat, (mu, logvar) = self.model(qpos, image, actions, is_pad)
        l1 = (F.l1_loss(actions, a_hat, reduction="none") * ~is_pad.unsqueeze(-1)).mean()
        kl = (-0.5 * (1 + logvar - mu.pow(2) - logvar.exp())).sum(1).mean()
        return {"l1": l1, "kl": kl, "loss": l1 + self.config.kl_weight * kl}
