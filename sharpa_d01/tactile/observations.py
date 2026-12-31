# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Arena tensor observations sharing the environment's tactile manager."""

import torch

from sharpa_d01.tactile.config import DEFORM3_ZERO_CODE


def make_initial_tactile_tensor(name, tactile_cfg, num_envs, device):
    """Allocate one output from configuration alone for shape probing and initial manager buffers."""
    image_shape = (num_envs, len(tactile_cfg.sites), tactile_cfg.map_size, tactile_cfg.map_size)
    if name == "deform3":
        neutral = torch.tensor(DEFORM3_ZERO_CODE, dtype=torch.uint8, device=device)
        return neutral.expand(*image_shape, 3).clone()
    specs = {
        "image": (image_shape, torch.uint8, 0),
        "normal_distance_m": (image_shape, torch.float32, 0),
        "surface_contact_mask": (image_shape, torch.bool, False),
        "force6d": ((*image_shape[:2], 6), torch.float32, 0),
        "geometry_time_s": ((num_envs, 1), torch.float64, -1),
        "force_time_s": ((num_envs, 1), torch.float64, -1),
    }
    shape, dtype, initial_value = specs[name]
    return torch.full(shape, initial_value, dtype=dtype, device=device)


def tactile_observation(env, name, tactile_cfg):
    """Probe shapes before startup; otherwise update and read the explicitly initialized manager."""
    if not hasattr(env, "observation_manager"):
        return make_initial_tactile_tensor(name, tactile_cfg, env.num_envs, env.device)

    assert hasattr(env, "d01_tactile_manager"), "Tactile startup initialization has not run"
    return env.d01_tactile_manager.update(env.common_step_counter)[name]
