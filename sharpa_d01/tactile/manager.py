# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Environment-owned D01 tactile sampling state and reset handling."""

import math
import torch

from sharpa_d01.tactile.config import DEFORM3_ZERO_CODE, TactileCfg
from sharpa_d01.tactile.force_clip import clip_force6d
from sharpa_d01.tactile.observations import make_initial_tactile_tensor
from sharpa_d01.tactile.sensor import TactileSensor


def reset_tactile(env, env_ids):
    """Reset the environment's tactile manager after the robot reset event."""
    env.d01_tactile_manager.reset(env_ids, time_s=env.common_step_counter * env.step_dt)


class TactileManager:
    """Own one environment's tactile sensor, sampling schedule and published tensors."""

    def __init__(self, tactile_cfg: TactileCfg, env):
        self.tactile_cfg = tactile_cfg
        self.sensor = TactileSensor.from_env(tactile_cfg, env, aggregate_forces=tactile_cfg.aggregate_forces)
        self.names = self.sensor.names
        self.step_dt = env.step_dt
        device = self.sensor.device
        self.data = {
            name: make_initial_tactile_tensor(name, tactile_cfg, env.num_envs, device)
            for name in tactile_cfg.observation_fields
        }
        self.dirty = torch.ones(env.num_envs, dtype=torch.bool, device=device)
        self._all_envs = torch.ones_like(self.dirty)
        self.last_slot, self.last_step = -1, None
        self.reset_time_s = torch.full((env.num_envs, 1), -1.0, dtype=torch.float64, device=device)
        self.capture_count = 0
        self.frame = None

    @property
    def metadata(self):
        """Describe calibration, coordinate frames, queried geometry and material settings."""
        return self.sensor.metadata

    def _capture_if_due(self, time_s):
        """Publish a reference geometry frame at a deadline or after reset; otherwise return None."""
        if not self.tactile_cfg.deform_enabled:
            return None
        slot = math.floor(time_s * self.tactile_cfg.frequency_hz + 1e-9)
        due = slot != self.last_slot
        if not due and not self.dirty.any().item():
            return None
        active = self._all_envs if due else self.dirty.clone()
        geometry = self.sensor.sample_maps(active)
        if due:
            # sample_maps returns new tensors; older snapshots keep their original storage.
            self.data.update(geometry)
            self.data["geometry_time_s"] = torch.full_like(self.reset_time_s, time_s)
        else:
            for key, value in geometry.items():
                select = active.view((-1,) + (1,) * (value.ndim - 1))
                self.data[key] = torch.where(select, value, self.data[key])
            times = self.data["geometry_time_s"].clone()
            times[active] = time_s
            self.data["geometry_time_s"] = times
        self.last_slot = slot
        self.dirty.zero_()
        self.capture_count += 1
        self.frame = self.sensor.to_reference_frame(time_s, self.data)
        return self.frame

    def update(self, step):
        """Advance geometry sampling and contact force once per control step and return data."""
        if step != self.last_step:
            time_s = step * self.step_dt
            self._capture_if_due(time_s)
            self.data["force6d"] = clip_force6d(self.sensor.read_force6d(), self.tactile_cfg.force_clip_n)
            fresh = time_s > self.reset_time_s
            self.data["force6d"].masked_fill_(~fresh[:, :, None], 0)
            self.data["force_time_s"] = torch.full_like(self.reset_time_s, time_s).masked_fill(~fresh, -1.0)
            self.last_step = step
        return self.data

    def reset(self, env_ids=None, *, time_s):
        """Invalidate selected environments at the current simulation time, preserving other environments.

        Args:
            env_ids: Environments to reset; None selects all environments.
            time_s: Current control-step time, independent of the last tactile update.
        """
        if env_ids is None:
            env_ids = slice(None)
        for key, value in self.data.items():
            value = value.clone()
            if key == "deform3":
                value[env_ids] = value.new_tensor(DEFORM3_ZERO_CODE)
            else:
                value[env_ids] = -1 if key.endswith("time_s") else 0
            self.data[key] = value
        self.reset_time_s[env_ids] = time_s
        self.dirty[env_ids] = True
        self.last_step = None
        self.sensor.reset(env_ids)
        if self.frame is not None:
            self.frame = self.sensor.to_reference_frame(self.frame["time_s"], self.data)

    def get_fingertip(self, obs, name):
        """Select one fingertip's observation tensors using this manager's configured ordering."""
        index = self.names.index(name)
        return {key: value if key.endswith("time_s") else value[:, index] for key, value in obs["tactile"].items()}

    def get_surface(self, name):
        """Return aligned points_DP, inward normals_DP, valid_mask and per-environment T_W_DP."""
        return self.sensor.get_surface(name)
