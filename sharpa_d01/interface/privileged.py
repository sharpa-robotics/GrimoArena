# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Simulation-only scene measurements for one environment at its current control boundary."""


class PrivilegedObservations:
    def __init__(self, base):
        self.base = base
        self.geometry = None

    def read(self, slot, items):
        readers = {"scene_state": self._scene_state, "scene_geometry": self._geometry, "contact_report": self._contacts}
        if not isinstance(items, list) or not items or any(name not in readers for name in items):
            raise ValueError("Select from scene_state, scene_geometry and contact_report")
        return {name: readers[name](slot) for name in items}

    def _scene_state(self, slot):
        scene = self.base.scene
        origin = scene.env_origins[slot]
        objects = {}
        for name, asset in {**scene.rigid_objects, **scene.articulations}.items():
            if name == "robot":
                continue
            data = asset.data
            pose = data.root_pose_w.torch[slot].clone()
            pose[:3] -= origin
            state = {"root_pose": pose.tolist(), "root_velocity": data.root_vel_w.torch[slot].tolist()}
            if name in scene.articulations:
                poses = data.body_pose_w.torch[slot].clone()
                poses[:, :3] -= origin
                state.update(
                    body_names=list(asset.body_names),
                    body_poses=poses.tolist(),
                    body_velocities=data.body_vel_w.torch[slot].tolist(),
                )
            objects[name] = state
        return objects

    def _geometry(self, slot):
        import mujoco

        if self.geometry is not None:
            return self.geometry
        native = self.base.sim.backend_manager.backend.solver_ops.native
        model = native.mj_model
        geometries = []
        for i in range(model.ngeom):
            if model.geom_contype[i] == 0 and model.geom_conaffinity[i] == 0:
                continue
            kind = mujoco.mjtGeom(int(model.geom_type[i]))
            geom = {
                "name": model.geom(i).name,
                "body": model.body(int(model.geom_bodyid[i])).name,
                "type": kind.name,
                "size": model.geom_size[i].tolist(),
                "position": model.geom_pos[i].tolist(),
                "quaternion_wxyz": model.geom_quat[i].tolist(),
            }
            if kind == mujoco.mjtGeom.mjGEOM_MESH:
                mesh = model.mesh(int(model.geom_dataid[i]))
                v, n = int(mesh.vertadr[0]), int(mesh.vertnum[0])
                f, m = int(mesh.faceadr[0]), int(mesh.facenum[0])
                geom["vertices"] = model.mesh_vert[v : v + n].tolist()
                geom["faces"] = model.mesh_face[f : f + m].tolist()
            geometries.append(geom)
        self.geometry = geometries
        return geometries

    def _contacts(self, slot):
        native = self.base.sim.backend_manager.backend.solver_ops.native
        if not native.use_mujoco_cpu:
            raise ValueError("contact_report currently requires --physics-solver mujoco_cpu")
        model = native.mj_model
        origin = self.base.scene.env_origins[slot].cpu().numpy()
        reports = []
        for row in native_contact_rows(native):
            reports.append({
                "geom_a": model.geom(int(row[0])).name,
                "geom_b": model.geom(int(row[1])).name,
                "position": (row[2:5] - origin).tolist(),
                "normal": row[5:8].tolist(),
                "impulse": row[8:].tolist(),
            })
        return reports


def native_contact_rows(solver):
    """Sample solved contact pairs and impulses from the local CPU world."""
    import numpy as np

    import mujoco

    model, data = solver.mj_model, solver.mj_data
    rows = np.empty((data.ncon, 11), dtype="<f8")
    wrench = np.empty(6)
    count = 0
    for index, contact in enumerate(data.contact):
        if contact.efc_address < 0:
            continue
        mujoco.mj_contactForce(model, data, index, wrench)
        rows[count, :2] = (contact.geom1, contact.geom2)
        rows[count, 2:5] = contact.pos
        rows[count, 5:8] = contact.frame[:3]
        rows[count, 8:] = contact.frame.reshape(3, 3).T @ wrench[:3] * model.opt.timestep
        count += 1
    return rows[:count]
