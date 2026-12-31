# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Give the D01 hands their own contact stiffness, independent of what they touch."""

import re

HAND_BODY = re.compile(r"(left|right)_((thumb|index|middle|ring|pinky)_\w+|hand_mount)")
HAND_SOLMIX = 1.0e6
"""MuJoCo mixing weight of hand shapes; others have 1. Unlike geom_priority it leaves the friction rule unchanged."""


def is_hand_body(label: str) -> bool:
    """Return whether a body is a finger segment or the palm, from its full label."""
    return HAND_BODY.fullmatch(label.rsplit("/", 1)[-1]) is not None


def with_hand_contacts(base_solver: type, contact_time_constant_s: float) -> type:
    """Return a solver class whose hands contact everything with this time constant.

    Hand shapes whose USD authors their own solref, such as the fingertip pads, keep their authored contacts.

    Args:
        base_solver: D01 solver class to extend.
        contact_time_constant_s: Time constant of every contact with a hand shape (MuJoCo's solref).
    """

    class NewtonD01HandContactMJWarpSolver(base_solver):
        """D01 solver with the configured hand contact stiffness."""

        def build(self, model, mode, env_template):
            """Set hand stiffness, damping and mixing weight before the solver copies them."""
            from newton._src.solvers.mujoco.constants import SOLREF_MODE_RAW

            bodies = model.shape_body.numpy()
            labels = list(model.body_label)
            authored = model.mujoco.solref_mode.numpy() == SOLREF_MODE_RAW
            hand_shapes = [i for i, body in enumerate(bodies) if body >= 0 and is_hand_body(labels[body])]
            shapes = [i for i in hand_shapes if not authored[i]]
            assert shapes, "The model has no hand shapes without an authored solref"
            for array, value in (
                (model.shape_material_ke, 1.0 / contact_time_constant_s**2),
                (model.shape_material_kd, 2.0 / contact_time_constant_s),
                (model.mujoco.geom_solmix, HAND_SOLMIX),
            ):
                values = array.numpy()
                values[shapes] = value
                array.assign(values)
            return super().build(model, mode, env_template)

    return NewtonD01HandContactMJWarpSolver
