# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np
from types import SimpleNamespace

import newton
import pytest
import warp as wp

from sharpa_d01.tactile.raycast import RaycastTargets, WorldRays


@pytest.mark.parametrize("triangle_mesh", [False, True])
def test_rays_exit_connected_parts_and_stop_at_air(triangle_mesh):
    builder = newton.ModelBuilder()
    body = builder.add_body(mass=1.0, inertia=wp.mat33(np.eye(3)), lock_inertia=True)
    # Reverse traversal order. The first two parts overlap, the third shares a face,
    # and the last has a 1 mm air gap. Coordinates below are in millimetres.
    for i, (left, right) in enumerate([(5, 7), (2, 4), (0, 2), (-2, 1)]):
        xform = wp.transform(wp.vec3((right + left) * 0.0005, 0, 0), wp.quat_identity())
        hx = (right - left) * 0.0005
        label = f"/World/envs/env_0/target/part_{i}"
        if triangle_mesh:
            mesh = newton.Mesh.create_box(hx, 0.001, 0.001)
            builder.add_shape_mesh(body, mesh=mesh, xform=xform, label=label)
        else:
            builder.add_shape_box(body, hx=hx, hy=0.001, hz=0.001, xform=xform, label=label)
    model = builder.finalize(device="cpu")
    cfg = SimpleNamespace(target_shape_expr="{ENV_REGEX_NS}/target/.*", max_distance_m=0.004)
    targets = RaycastTargets(model, cfg, (1, 6))
    origins = np.zeros((1, 6, 3), dtype=np.float32)
    origins[0, :, 0] = np.array([-3, -1, 1, 4.5, 6, 0.5]) * 0.001
    directions = np.zeros_like(origins)
    directions[:, :, 0] = 1
    directions[0, -1, 0] = -1
    rays = WorldRays(
        wp.array(origins, dtype=wp.vec3, device="cpu"),
        wp.array(directions, dtype=wp.vec3, device="cpu"),
        wp.ones((1, 6), dtype=bool, device="cpu"),
    )
    body_q = model.state().body_q
    depths = targets.query(rays, body_q, with_contact_details=False)
    assert depths.target is None and depths.normal_W is None
    expected = depths.distance_m.numpy().copy()  # The next query reuses this buffer.
    # Origin -1 is embedded, but its exit at +4 is beyond the 4 mm sensor range.
    np.testing.assert_allclose(expected[0] * 1000, [np.inf, np.inf, 3, np.inf, 1, 2.5], atol=0.0003)
    hits = targets.query(rays, body_q, with_contact_details=True)
    contact = np.isfinite(expected)
    np.testing.assert_array_equal(hits.target.numpy() >= 0, contact)
    np.testing.assert_allclose(hits.distance_m.numpy()[contact], expected[contact])
    np.testing.assert_array_equal(hits.distance_m.numpy()[~contact], 0)
    np.testing.assert_allclose(np.abs(hits.normal_W.numpy()[contact, 0]), 1.0)
    depth_only = targets.query(rays, body_q, with_contact_details=False)
    assert depth_only.target is None and depth_only.normal_W is None
    np.testing.assert_array_equal(depth_only.distance_m.numpy(), expected)
