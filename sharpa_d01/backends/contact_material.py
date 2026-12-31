# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Read shape-specific contacts on the physics stream and publish the resulting material states."""

import numpy as np
import torch

import warp as wp
from isaaclab.assets import VisualMaterial
from isaaclab_newton.physics.newton_manager import NewtonManager
from newton import ShapeFlags


@wp.kernel
def _mark_contacts(
    count: wp.array[int],
    pairs: wp.array[wp.vec2i],
    worlds: wp.array[int],
    distances: wp.array[float],
    margins: wp.array[float],
    roles: wp.array2d[int],
    hits: wp.array2d[int],
):
    i, rule = wp.tid()
    if i < count[0] and distances[i] <= margins[i]:
        a, b = pairs[i][0], pairs[i][1]
        if a >= 0 and b >= 0 and roles[rule, a] * roles[rule, b] == -1:
            wp.atomic_max(hits, worlds[i], rule, 1)


@wp.kernel
def _mark_points_in_cylinder(
    body_q: wp.array[wp.transform],
    body_ids: wp.array[wp.vec2i],
    point_B: wp.vec3,
    center_xy_C: wp.vec2,
    z_range_C: wp.vec2,
    radius: float,
    rule: int,
    hits: wp.array2d[int],
):
    world = wp.tid()
    bodies = body_ids[world]
    T_W_C = body_q[bodies[0]]
    T_W_B = body_q[bodies[1]]
    point_W = wp.transform_point(T_W_B, point_B)
    point_C = wp.quat_rotate_inv(wp.transform_get_rotation(T_W_C), point_W - wp.transform_get_translation(T_W_C))
    radial_C = wp.vec2(point_C[0], point_C[1]) - center_xy_C
    if wp.dot(radial_C, radial_C) <= radius * radius and z_range_C[0] <= point_C[2] and point_C[2] <= z_range_C[1]:
        hits[world, rule] = 1


@wp.kernel
def _update_contact_states(hits: wp.array2d[int], release: wp.array[int], remaining: wp.array2d[int]):
    world, rule = wp.tid()
    if hits[world, rule]:
        remaining[world, rule] = wp.max(1, release[rule])
    elif release[rule] > 0:
        remaining[world, rule] = wp.max(0, remaining[world, rule] - 1)


def with_contact_materials(base_solver, rules, assets):
    """Read contact pairs and virtual volumes after each MJWarp substep, including in captured graphs."""

    def endpoint_path(endpoint):
        name, _, subpath = endpoint.partition("/")
        item = assets[name]
        path = f"{item['parent_id']}/{item['prim_path']}" if item["parent_id"] else name
        return f"{path}/{subpath}" if subpath else path

    def cylinder_inputs(model, solver, env_template, num_worlds):
        regions = [(i, rule) for i, rule in enumerate(rules.values()) if rule.get("point_in_cylinder") is not None]
        if not regions:
            return []
        body_index = {path: i for i, path in enumerate(model.body_label)}
        inputs = []
        for i, rule in regions:
            cylinder = rule["point_in_cylinder"]
            first = endpoint_path(rule["first"])
            second = endpoint_path(rule["second"])
            ids = []
            for world in range(num_worlds):
                prefix = env_template.format(world)
                ids.append((body_index[f"{prefix}/{first}"], body_index[f"{prefix}/{second}"]))
            inputs.append((
                wp.array(ids, dtype=wp.vec2i, device=solver.device),
                wp.vec3(*cylinder["point_xyz"]),
                wp.vec2(*cylinder["center_xy"]),
                wp.vec2(*cylinder["z_range"]),
                cylinder["radius"],
                i,
            ))
        return inputs

    def collider_roles(model, solver, env_template):
        pairs = [(i, rule) for i, rule in enumerate(rules.values()) if rule.get("point_in_cylinder") is None]
        if not pairs:
            return None
        # MJWarp contacts share the geom topology. Each contact's worldid selects its environment.
        shape_ids = solver.mjc_geom_to_newton_shape.numpy()[0]
        flags = model.shape_flags.numpy()
        labels = []
        for shape in shape_ids:
            label = ""
            if shape >= 0 and flags[shape] & ShapeFlags.COLLIDE_SHAPES:
                label = str(model.shape_label[shape])
            labels.append(label)
        roles = np.zeros((len(rules), len(labels)), dtype=np.int32)
        for r, rule in pairs:
            for side, key in ((1, "first"), (-1, "second")):
                path = f"{env_template.format(0)}/{endpoint_path(rule[key])}"
                indices = [i for i, label in enumerate(labels) if label == path or label.startswith(path + "/")]
                if not indices or np.any(roles[r, indices]):
                    raise ValueError(f"Expected non-overlapping collider selections for {path}")
                roles[r, indices] = side
        return wp.array(roles, dtype=int, device=solver.device)

    class ContactMaterialSolver(base_solver):
        def build(self, model, mode, env_template):
            solver = super().build(model, mode, env_template)
            self._native = getattr(solver, "use_mujoco_cpu", False)
            self._data = solver.mj_data if self._native else solver.mjw_data
            self._world_data = getattr(solver, "world_data", (self._data,))
            self._num_worlds = len(self._world_data) if self._native else self._data.nworld
            self._roles = collider_roles(model, solver, env_template)
            self._host_roles = self._roles.numpy() if self._native and self._roles is not None else None
            self._cylinders = cylinder_inputs(model, solver, env_template, self._num_worlds)
            release = [rule["release_substeps"] or 0 for rule in rules.values()]
            self._release = wp.array(release, dtype=int, device=solver.device)
            self._hits = wp.zeros((self._num_worlds, len(rules)), dtype=int, device=solver.device)
            self.remaining = wp.zeros_like(self._hits)
            return solver

        def step(self, state_in, state_out, control, contacts, dt, *, observables=None):
            super().step(state_in, state_out, control, contacts, dt, observables=observables)
            data = self._data
            self._hits.zero_()
            if self._host_roles is not None:
                hits = np.zeros(self._hits.shape, dtype=np.int32)
                for slot, native in enumerate(self._world_data):
                    valid = native.contact.dist <= native.contact.includemargin
                    a, b = native.contact.geom[valid].T
                    hits[slot] = (self._host_roles[:, a] * self._host_roles[:, b] == -1).any(axis=1)
                self._hits.assign(hits)
            elif self._roles is not None:
                wp.launch(
                    _mark_contacts,
                    dim=(data.naconmax, len(rules)),
                    inputs=[
                        data.nacon,
                        data.contact.geom,
                        data.contact.worldid,
                        data.contact.dist,
                        data.contact.includemargin,
                        self._roles,
                        self._hits,
                    ],
                    device=self._hits.device,
                )
            for cylinder in self._cylinders:
                wp.launch(
                    _mark_points_in_cylinder,
                    dim=self._num_worlds,
                    inputs=[state_out.body_q, *cylinder, self._hits],
                    device=self._hits.device,
                )
            wp.launch(
                _update_contact_states,
                dim=self._hits.shape,
                inputs=[self._hits, self._release, self.remaining],
                device=self._hits.device,
            )

    return ContactMaterialSolver


class ContactMaterialPhysics(NewtonManager):
    """Publish completed GPU contact states before any viewer or sensor consumes this step."""

    contact_materials = None

    def step(self):
        super().step()
        if self.contact_materials is not None:
            self.contact_materials.publish()


class ContactMaterials:
    """Apply contact values or the authored defaults independently to each environment's material."""

    def __init__(self, env):
        physics = env.sim.backend_manager
        self.remaining = wp.to_torch(physics.backend.solver_ops.remaining)
        self.materials = []
        rules = env.cfg.d01_scene_metadata["scene"]["contact_materials"]
        self.names = tuple(rules)
        for name, rule in rules.items():
            material = env.scene[f"contact_material_{name}"]
            original = {key: material.data[key].clone() for key in rule["on_contact"]}
            active = {key: original[key].new_tensor(value) for key, value in rule["on_contact"].items()}
            self.materials.append((material, original, active))
        physics.contact_materials = self

    def recorded_states(self):
        """Return named per-environment switches at the current physics boundary."""
        return {name: self.remaining[:, i : i + 1] > 0 for i, name in enumerate(self.names)}

    def restore(self, states, env_id):
        """Apply a recorded boundary without advancing the replay physics."""
        if set(states) != set(self.names):
            raise ValueError("Recorded contact materials differ from the replay scene")
        for i, name in enumerate(self.names):
            self.remaining[env_id, i] = states[name].reshape(())
        self.publish(torch.tensor([env_id], device=self.remaining.device))

    def publish(self, env_ids=None):
        """Write the selected rows through the renderer's material buffers."""
        rows = slice(None) if env_ids is None else env_ids
        for i, (material, original, active) in enumerate(self.materials):
            enabled = self.remaining[rows, i] > 0
            values = {}
            for key, default in original.items():
                mask = enabled if default.ndim == 1 else enabled[:, None]
                values[key] = torch.where(mask, active[key], default[rows]).unsqueeze(0)
            VisualMaterial.write_channels([material], values, env_ids)


def reset_contact_materials(env, env_ids):
    """Clear contact history and restore material defaults for just the reset environments."""
    runtime = env.sim.backend_manager.contact_materials
    runtime.remaining[slice(None) if env_ids is None else env_ids] = 0
    runtime.publish(env_ids)
