# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Check exact contact pairs, whole-asset selection, restoration and per-world latching."""

import torch
from types import SimpleNamespace

import warp as wp
from newton import ShapeFlags

from sharpa_d01.backends.contact_material import ContactMaterials, reset_contact_materials, with_contact_materials


def test_contact_materials_use_only_matching_solver_contacts(monkeypatch):
    def array(values, dtype=int):
        return wp.array(values, dtype=dtype, device="cpu")

    paths = ["socket/tip", "socket/rim", "plug/tip", "hand"]
    model = SimpleNamespace(
        shape_label=["/Scene/world_0/" + path for path in paths],
        shape_flags=array([int(ShapeFlags.COLLIDE_SHAPES)] * len(paths)),
    )
    contact = SimpleNamespace(
        geom=array([[2, 0], [1, 2], [0, 3]], wp.vec2i),
        worldid=array([0, 1, 1]),
        dist=array([0.0001, -0.001, -0.001], float),
        includemargin=array([0.0002, 0.0, 0.0], float),
    )
    data = SimpleNamespace(nworld=2, naconmax=3, nacon=array([3]), contact=contact)

    class Solver:
        def build(self, model, mode, env_template):
            return SimpleNamespace(device="cpu", mjw_data=data, mjc_geom_to_newton_shape=array([[0, 1, 2, 3]]))

        def step(self, *args, **kwargs):
            pass

    pair = dict(first="socket/tip", second="plug/tip", on_contact={"roughness": 0.75}, release_substeps=2)
    rules = {"exact": pair, "whole": dict(pair, first="socket", second="plug", release_substeps=None)}
    assets = {name: {"parent_id": None} for name in ("socket", "plug")}
    solver = with_contact_materials(Solver, rules, assets)()
    solver.build(model, None, "/Scene/world_{}")
    physics = SimpleNamespace(backend=SimpleNamespace(solver_ops=solver))
    env = SimpleNamespace(
        sim=SimpleNamespace(backend_manager=physics),
        cfg=SimpleNamespace(d01_scene_metadata={"scene": {"contact_materials": rules}}),
        scene={
            f"contact_material_{name}": SimpleNamespace(data={"roughness": torch.full((2,), 0.25)}) for name in rules
        },
    )

    def write(materials, channels, env_ids):
        rows = slice(None) if env_ids is None else env_ids
        materials[0].data["roughness"][rows] = channels["roughness"][0]

    monkeypatch.setattr("sharpa_d01.backends.contact_material.VisualMaterial.write_channels", write)
    runtime = ContactMaterials(env)

    def step():
        solver.step(None, None, None, None, 0.01)
        runtime.publish()

    step()
    assert runtime.remaining.tolist() == [[2, 1], [0, 1]]
    assert env.scene["contact_material_exact"].data["roughness"].tolist() == [0.75, 0.25]
    data.nacon.zero_()
    step()
    assert runtime.remaining.tolist() == [[1, 1], [0, 1]]
    step()
    assert runtime.remaining.tolist() == [[0, 1], [0, 1]]
    assert env.scene["contact_material_exact"].data["roughness"].tolist() == [0.25, 0.25]
    reset_contact_materials(env, torch.tensor([1]))
    assert runtime.recorded_states()["whole"].flatten().tolist() == [True, False]
    runtime.restore({"exact": torch.tensor([True]), "whole": torch.tensor([False])}, 1)
    assert env.scene["contact_material_exact"].data["roughness"].tolist() == [0.25, 0.75]


def test_virtual_cylinder_uses_body_poses_without_solver_contacts():
    class Solver:
        def build(self, model, mode, env_template):
            return SimpleNamespace(device="cpu", mjw_data=SimpleNamespace(nworld=2))

        def step(self, *args, **kwargs):
            pass

    assets = {name: {"parent_id": None} for name in ("socket", "plug")}
    rule = {
        "first": "socket",
        "second": "plug",
        "point_in_cylinder": {"center_xy": [0.01, 0], "radius": 0.005, "z_range": [0, 0.08], "point_xyz": [0, 0.02, 0]},
        "release_substeps": 2,
    }
    # The cylinder's local Z axis is world X. The probe's local Y axis is world Z.
    q_W_C = wp.quat_from_axis_angle(wp.vec3(0, 1, 0), wp.pi / 2)
    q_W_B = wp.quat_from_axis_angle(wp.vec3(1, 0, 0), wp.pi / 2)
    labels = ["/world_1/plug", "/world_0/socket", "/world_1/socket", "/world_0/plug"]
    solver = with_contact_materials(Solver, {"lit": rule}, assets)()
    solver.build(SimpleNamespace(body_label=labels), None, "/world_{}")

    def probe_pose(x, y):
        return wp.transform(wp.vec3(x, y, -0.03), q_W_B)

    def step(depth):
        poses = [
            probe_pose(1 + depth, 0.01),
            wp.transform(wp.vec3(0, 0, 0), q_W_C),
            wp.transform(wp.vec3(1, 0, 0), q_W_C),
            probe_pose(depth, 0),
        ]
        state = SimpleNamespace(body_q=wp.array(poses, dtype=wp.transform, device="cpu"))
        solver.step(None, state, None, None, 0.01)
        return solver.remaining.numpy().ravel().tolist()

    assert step(0.081) == [0, 0]
    assert step(0.079) == [2, 0]
    assert step(0.040) == [2, 0]
    assert step(0.081) == [1, 0]
    assert step(0.081) == [0, 0]
