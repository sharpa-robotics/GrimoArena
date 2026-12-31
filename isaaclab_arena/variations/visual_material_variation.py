# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Reset-time numeric visual material variations using Isaac Lab's renderer writer."""

import torch
from dataclasses import field

from isaaclab.assets import VisualMaterial
from isaaclab.managers import EventTermCfg
from isaaclab.utils import configclass

from isaaclab_arena.variations.choice_sampler import ChoiceSampler
from isaaclab_arena.variations.uniform_sampler import UniformSamplerCfg
from isaaclab_arena.variations.variation_base import RunTimeVariationBase, VariationBaseCfg


@configclass
class VisualMaterialVariationCfg(VariationBaseCfg):
    """A numeric channel sampled independently for each resetting environment."""

    sampler_cfg: UniformSamplerCfg = field(default_factory=UniformSamplerCfg)
    choices: list = field(default_factory=list)
    """Nonempty palette when using ChoiceSamplerCfg; otherwise use the configured continuous sampler."""


class VisualMaterialVariation(RunTimeVariationBase):
    """Attach a writable material channel to the normal variation lifecycle."""

    def __init__(self, material_name, channel, cfg):
        super().__init__(cfg, name=f"material_{channel}")
        self.material_name = material_name
        self.channel = channel

    def build_event_cfg(self):
        return f"{self.material_name}_{self.channel}", EventTermCfg(
            func=apply_material_sample,
            mode="reset",
            params={
                "material_name": self.material_name,
                "channel": self.channel,
                "sampler": self.sampler,
                "choices": self.cfg.choices,
            },
        )


def apply_material_sample(env, env_ids, material_name, channel, sampler, choices):
    """Write one sample per selected environment through the active render context."""
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.int32)
    else:
        env_ids = torch.as_tensor(env_ids, device=env.device, dtype=torch.int32)
    kwargs = {"choices": choices} if isinstance(sampler, ChoiceSampler) else {}
    values = torch.as_tensor(sampler.sample(len(env_ids), env_ids=env_ids, **kwargs), device=env.device)
    if channel != "color":
        values = values.reshape(len(env_ids))
    VisualMaterial.write_channels([env.scene[material_name]], {channel: values.unsqueeze(0)}, env_ids)
