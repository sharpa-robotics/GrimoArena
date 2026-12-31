# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Check D01's Newton shape-pair exclusions in both MuJoCo-Warp broad phases."""

import numpy as np
from types import SimpleNamespace

import mujoco
import mujoco_warp as mjw
import newton
import warp as wp

from sharpa_d01.backends.newton import _apply_newton_contact_exclusions


def test_native_contact_exclusions_preserve_sensor_queries_and_explicit_pairs():
    bodies = "".join(f'<body><freejoint/><geom name="g{i}" size=".1"/></body>' for i in range(4))
    mj_model = mujoco.MjModel.from_xml_string(
        f"<mujoco><worldbody>{bodies}</worldbody>"
        '<sensor><distance geom1="g0" geom2="g2" cutoff="1"/></sensor>'
        '<contact><pair geom1="g0" geom2="g3"/></contact></mujoco>'
    )
    with wp.ScopedDevice("cpu"):
        builder = newton.ModelBuilder()
        for _ in range(4):
            builder.add_shape_sphere(builder.add_body(), radius=0.1)
        # MuJoCo geom 0 maps to Newton shape 2.
        for other in (0, 1, 3):
            builder.add_shape_collision_filter_pair(2, other)
        model = mjw.put_model(mj_model)
        solver = SimpleNamespace(
            model=builder.finalize(device="cpu"),
            mjc_geom_to_newton_shape=wp.array([[2, 0, 1, 3]], dtype=int),
            mj_model=mj_model,
            mjw_model=model,
            device="cpu",
        )
        _apply_newton_contact_exclusions(solver)

    pairs = model.nxn_geom_pair.numpy()
    ids = model.nxn_pairid.numpy()
    np.testing.assert_array_equal(pairs[:3], [[0, 1], [0, 2], [0, 3]])
    np.testing.assert_array_equal(ids[:3], [[-2, -1], [-2, 0], [0, -1]])
    np.testing.assert_array_equal(ids[3:, 0], -1)
    np.testing.assert_array_equal(model.nxn_geom_pair_filtered.numpy(), pairs[1:])
    np.testing.assert_array_equal(model.nxn_pairid_filtered.numpy(), ids[1:])
    assert sum(model.geom_pair_type_count) == 5
