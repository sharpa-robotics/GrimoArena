# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Shape-level Newton forces and JSON-owned compliance applied before MJWarp compilation."""

import numpy as np
import re
import torch

import warp as wp

from sharpa_d01.tactile.config import make_tactile_pad_shape_pattern


def configure_tactile_contact_materials(model, tactile_cfg):
    """Apply pad gains to the in-memory Newton model without editing USD files or stages."""
    if not tactile_cfg.compliance["sites"]:
        return []

    from newton._src.solvers.mujoco.constants import SOLREF_MODE_FORCE_SPACE

    selected = []
    for name in tactile_cfg.compliance["sites"]:
        pattern = re.compile(
            make_tactile_pad_shape_pattern(tactile_cfg.sites[name]).replace("{ENV_REGEX_NS}", r"/World/envs/env_\d+")
        )
        ids = [i for i, label in enumerate(model.shape_label) if pattern.fullmatch(label)]
        assert ids, f"Compliance matched no pad shapes: {name}"
        selected.extend(ids)
    # Both partners need FORCE_SPACE for Newton's effective-mass conversion.
    # Preserving target modes keeps their existing interactions with each other.
    if tactile_cfg.compliance["target_force_space"]:
        target_pattern = re.compile(tactile_cfg.target_shape_expr.replace("{ENV_REGEX_NS}", r"/World/envs/env_\d+"))
        modes = model.mujoco.solref_mode.numpy()
        for i, label in enumerate(model.shape_label):
            if target_pattern.fullmatch(label):
                modes[i] = SOLREF_MODE_FORCE_SPACE
        model.mujoco.solref_mode.assign(modes)
    ke, kd = tactile_cfg.compliance["stiffness_n_m"], tactile_cfg.compliance["damping_ns_m"]
    for array, value in (
        (model.shape_material_ke, ke),
        (model.shape_material_kd, kd),
        (model.mujoco.solref_mode, SOLREF_MODE_FORCE_SPACE),
        (model.mujoco.geom_priority, 1),
    ):
        values = array.numpy()
        values[selected] = value
        array.assign(values)
    return selected


@wp.kernel
def _sum_pad_contacts(
    count: wp.array[int],
    shape0: wp.array[int],
    shape1: wp.array[int],
    contact_f: wp.array[wp.spatial_vector],
    pad_body: wp.array[int],
    target: wp.array[bool],
    forces_W: wp.array[wp.vec3],
):
    i = wp.tid()
    if i >= count[0]:
        return
    a, b = shape0[i], shape1[i]
    if a < 0 or b < 0:
        return
    force_W = wp.spatial_top(contact_f[i])
    if pad_body[a] >= 0 and target[b]:
        wp.atomic_add(forces_W, pad_body[a], force_W)
    if pad_body[b] >= 0 and target[a]:
        wp.atomic_add(forces_W, pad_body[b], -force_W)


class PadContactForces:
    """Sum Newton's filtered normal and friction forces on the calibrated elastomer shapes."""

    def __init__(self, backend, surface, target_shape_expr):
        from newton.sensors import SensorContact

        model = backend.model
        pad_body = np.full(model.shape_count, -1, dtype=np.int32)
        pad_body[surface.pad_ids] = model.shape_body.numpy()[surface.pad_ids]
        pattern = re.compile(target_shape_expr.replace("{ENV_REGEX_NS}", r"/World/envs/env_\d+"))
        targets = [bool(pattern.fullmatch(label)) for label in model.shape_label]
        assert any(targets), f"No tactile contact targets match {target_shape_expr}"
        self.pad_body = wp.array(pad_body, dtype=int, device=model.device)
        self.target = wp.array(targets, dtype=bool, device=model.device)
        self.forces_W = wp.zeros(model.body_count, dtype=wp.vec3, device=model.device)

        # MJWarp has already allocated its contact buffer at scene startup. Share the
        # solver's CONTACT_F export and its end-of-step sensor update with other consumers.
        key = ("d01_pad_contact_forces",)
        assert key not in backend.contact_sensors
        if backend.contact_observables is None:
            backend.contact_observables = backend.solver.observables(
                SensorContact.solver_observable_kinds, contacts=backend.contacts
            )
        backend.contact_sensors[key] = self
        backend.invalidate_graph()

    def update(self, state, contacts, *, observables):
        """Reduce the contact forces exported by the just-completed physics step."""
        self.forces_W.zero_()
        wp.launch(
            _sum_pad_contacts,
            dim=contacts.rigid_contact_max,
            inputs=[
                contacts.rigid_contact_count,
                contacts.rigid_contact_shape0,
                contacts.rigid_contact_shape1,
                observables.contact_f,
                self.pad_body,
                self.target,
            ],
            outputs=[self.forces_W],
            device=self.forces_W.device,
        )


def read_tactile_force6d(scene, tactile_cfg, body_ids, body_q, *, q_DP_S=None):
    """Sum each pad's filtered world forces and rotate all pads into their calibrated sensor frames."""
    contact_sensors = (scene[f"tactile_{name}"] for name in tactile_cfg.sites)
    # Each pad may match a different number of shapes. Reduce its contacts before batching the rotations.
    forces_W = torch.stack([sensor.data.force_matrix_w.torch.sum(dim=(1, 2)) for sensor in contact_sensors], dim=1)
    if q_DP_S is None:
        q_DP_S = forces_W.new_tensor([site["q_DP_S"] for site in tactile_cfg.sites.values()])
    if not isinstance(body_ids, torch.Tensor):
        body_ids = wp.to_torch(body_ids).long()
    return pad_wrenches_in_sensor_frame(forces_W, body_q, body_ids, q_DP_S)


def pad_wrenches_in_sensor_frame(forces_W, body_q, body_ids, q_DP_S):
    """Rotate each world force to its sensor frame and append the unmodeled zero torque."""
    from isaaclab.utils.math import quat_apply_inverse

    q_W_DP = wp.to_torch(body_q)[body_ids, 3:7]
    forces_DP = quat_apply_inverse(q_W_DP, forces_W)
    forces_S = quat_apply_inverse(q_DP_S, forces_DP)
    return torch.cat((forces_S, torch.zeros_like(forces_S)), dim=-1)
