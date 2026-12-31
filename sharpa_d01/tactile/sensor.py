# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Device-resident tactile depth, XYZ deformation and contact forces."""

import torch

import warp as wp

from sharpa_d01.tactile.config import DEFORM3_MODEL
from sharpa_d01.tactile.contact import PadContactForces, pad_wrenches_in_sensor_frame, read_tactile_force6d
from sharpa_d01.tactile.deform3 import Deform3
from sharpa_d01.tactile.force_clip import FORCE_CLIP_MODE
from sharpa_d01.tactile.normal_distance import NormalDistance
from sharpa_d01.tactile.raycast import RaycastTargets
from sharpa_d01.tactile.taxel_surface import TaxelSurface


class TactileMaps:
    """Sample calibrated fingertip maps from body poses and track one trajectory's contact history."""

    def __init__(self, surface: TaxelSurface, raycast: RaycastTargets, tactile_cfg):
        self.surface = surface
        self.raycast = raycast
        self.normal_distance = NormalDistance(surface.valid_mask, tactile_cfg.resolution_step)
        self.deform3 = Deform3(surface, raycast, tactile_cfg) if tactile_cfg.deform3_enabled else None

    def compute(self, body_q, active):
        """Sample all enabled maps at the supplied poses with one raycast."""
        rays = self.surface.world_rays(body_q, active)
        hits = self.raycast.query(rays, body_q, with_contact_details=self.deform3 is not None)
        maps = self.normal_distance.compute(hits)
        if self.deform3 is not None:
            maps["deform3"] = self.deform3.compute(hits, body_q, active)
        return maps


class TactileSensor(TactileMaps):
    """Sample the live Newton state and read fingertip contact forces."""

    def __init__(self, model, get_state, scene, tactile_cfg, num_envs):
        self.tactile_cfg, self.model, self.get_state, self.scene = tactile_cfg, model, get_state, scene
        self.num_envs, self.names = num_envs, tuple(tactile_cfg.sites)
        self.pad_contacts = None
        surface = TaxelSurface(model, tactile_cfg, num_envs)
        super().__init__(surface, RaycastTargets(model, tactile_cfg, surface.ray_shape), tactile_cfg)
        self.height = tactile_cfg.map_size
        device = wp.device_to_torch(model.device)
        self.device = device
        self.pad_body_ids = surface.pad_body_ids
        self.q_DP_S = torch.tensor(
            [tactile_cfg.sites[name]["q_DP_S"] for name in self.names], device=device, dtype=torch.float32
        )
        self.metadata = {
            "sensor_type": "TacMap geometric penetration",
            "not_force_calibrated": True,
            "calibration_sha256": self.surface.calibration_sha256,
            "clearance_model": self.surface.clearance_model,
            "geometry_source": "Ray exit from the connected union of Newton collision parts containing the pixel",
            "pad_surface": "aligned Newton elastomer collisions with reference pixel clearance",
            "compute_device": str(model.device),
            "frequency_hz": tactile_cfg.frequency_hz,
            "resolution_step": tactile_cfg.resolution_step,
            "native_resolution": 240,
            "max_distance_m": tactile_cfg.max_distance_m,
            "image_tip_direction": "left",
            "fingertips": self.names,
            "torque_modeled": False,
            "force_clip_n": tactile_cfg.force_clip_n,
            "compliance": tactile_cfg.compliance,
            "target_force_space": (
                bool(tactile_cfg.compliance["sites"]) and tactile_cfg.compliance["target_force_space"]
            ),
            "force_frame": "calibrated elastomer S; T_W_S = T_W_DP * T_DP_S",
            "target_shapes": self.raycast.shape_labels,
            "surface_valid_pixels": wp.to_torch(self.surface.valid).sum(dim=1).tolist(),
            "excludes": "robot shapes, other environments, implicit global ground",
        }
        if tactile_cfg.force_clip_n is not None:
            self.metadata["force_clip_mode"] = FORCE_CLIP_MODE
        if self.deform3 is not None:
            self.metadata.update(
                calibrated_profiles=tactile_cfg.calibrated_profiles,
                deform3_model=DEFORM3_MODEL,
                deform3_encoding="signed XYZ in S: round(sign(mm) * sqrt(abs(mm) / 0.00022)) + [128,128,64]",
            )

    @classmethod
    def from_env(cls, tactile_cfg, env, *, aggregate_forces=False):
        """Bind geometry to Newton and optionally register the live pad force reduction."""
        backend = env.sim.backend_manager.backend
        sensor = cls(backend.model, lambda: backend.state_0, env.scene, tactile_cfg, env.num_envs)
        if aggregate_forces:
            sensor.pad_contacts = PadContactForces(backend, sensor.surface, tactile_cfg.target_shape_expr)
        return sensor

    def sample_maps(self, active):
        """Sample the enabled maps at the current simulation poses."""
        return self.compute(self.get_state().body_q, active)

    def to_reference_frame(self, time_s, data):
        """Wrap supplied geometry tensors in the reference format without copying or computing."""
        frame = {"time_s": time_s, "sites": {}, "metadata": self.metadata}
        for i, name in enumerate(self.names):
            frame["sites"][name] = {"frame_id": self.tactile_cfg.sites[name]["frame_id"]}
            for key in self.tactile_cfg.geometry_fields:
                frame["sites"][name][key] = data[key][:, i]
        return frame

    def compute_frame(self, time_s):
        """Compute one geometry frame immediately, independently of the manager's sampling schedule."""
        active = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        return self.to_reference_frame(time_s, self.sample_maps(active))

    def read_force6d(self):
        """Return current contact forces in S with zero, unmodeled torque components."""
        if self.pad_contacts is not None:
            forces_W = wp.to_torch(self.pad_contacts.forces_W)[self.pad_body_ids]
            return pad_wrenches_in_sensor_frame(forces_W, self.get_state().body_q, self.pad_body_ids, self.q_DP_S)
        return read_tactile_force6d(
            self.scene, self.tactile_cfg, self.pad_body_ids, self.get_state().body_q, q_DP_S=self.q_DP_S
        )

    def reset(self, env_ids):
        """Clear the selected environments' force readings and first-contact poses."""
        self.reset_forces(env_ids)
        if self.deform3 is not None:
            self.deform3.reset(env_ids)

    def reset_forces(self, env_ids):
        """Clear the selected pads' contact readings at the reset boundary."""
        if self.pad_contacts is not None:
            wp.to_torch(self.pad_contacts.forces_W)[self.pad_body_ids[env_ids]] = 0
        else:
            for name in self.names:
                self.scene[f"tactile_{name}"].reset(env_ids)

    def get_surface(self, name):
        """Return device tensor views of one pad's surface in DP and its current T_W_DP per environment."""
        index = self.names.index(name)
        body_ids = self.pad_body_ids[:, index]
        return {
            "points_DP": wp.to_torch(self.surface.points)[index].reshape(self.height, self.height, 3),
            "normals_DP": wp.to_torch(self.surface.normals)[index].reshape(self.height, self.height, 3),
            "valid_mask": self.surface.valid_mask[0, index],
            "T_W_DP": wp.to_torch(self.get_state().body_q)[body_ids],
        }
