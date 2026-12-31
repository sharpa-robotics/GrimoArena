# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Give scene objects every vertex of their declared convex colliders while the robot keeps its vertex cap."""

import re

ROBOT_SHAPE = re.compile(r"/World/envs/env_\d+/Robot(?:/.*)?")


def is_robot_shape(label: str) -> bool:
    """Return whether a collision shape belongs to the robot, from its full label."""
    return ROBOT_SHAPE.fullmatch(label) is not None


def with_full_object_hulls(base_solver: type) -> type:
    """Return a solver class whose non-robot convex colliders keep every source vertex in MuJoCo contacts.

    The robot, including the fingers whose tactile calibration matches the capped hulls, keeps the default
    vertex cap.

    Args:
        base_solver: D01 solver class to extend.
    """

    class NewtonD01ObjectHullMJWarpSolver(base_solver):
        """D01 solver with uncapped convex hulls on scene objects."""

        def build(self, model, mode, env_template):
            """Replace the mesh sources of non-robot convex shapes with uncapped copies before MJWarp compiles them."""
            from newton import GeoType

            copies = {}
            for shape, kind in enumerate(model.shape_type.numpy()):
                if kind != GeoType.CONVEX_MESH or is_robot_shape(model.shape_label[shape]):
                    continue
                source = model.shape_source[shape]
                if id(source) not in copies:
                    mesh = source.copy()
                    mesh.maxhullvert = -1
                    copies[id(source)] = mesh
                model.shape_source[shape] = copies[id(source)]
            return super().build(model, mode, env_template)

    return NewtonD01ObjectHullMJWarpSolver
