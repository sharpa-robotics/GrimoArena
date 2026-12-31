# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Independent NumPy Lagrangian reference for USD arm FK and zero-acceleration feedforward."""

import numpy as np
from scipy.spatial.transform import Rotation


def frames(model, q, R_W_B=None):
    """Return body transforms and joint axes from static USD frames."""
    root = np.eye(4)
    if R_W_B is not None:
        root[:3, :3] = R_W_B
    transforms = []
    origins = []
    axes = []
    for i in range(22):
        link = model.links[i]
        T_W_P = root if link.parent < 0 else transforms[link.parent]
        T_W_J = T_W_P @ np.array(link.T_P_J).reshape(4, 4)
        rot = np.eye(4)
        rot[:3, :3] = Rotation.from_rotvec(np.array(link.axis_J) * q[i]).as_matrix()
        transforms.append(T_W_J @ rot @ np.array(link.T_J_C).reshape(4, 4))
        origins.append(T_W_J[:3, 3])
        axes.append(T_W_J[:3, :3] @ np.array(link.axis_J))
    return transforms, np.array(origins), np.array(axes)


def mass_and_potential(model, config, q, side, R_W_B=None):
    """Compute kinetic mass matrix and gravity potential directly at each COM."""
    transforms, origins, axes = frames(model, q, R_W_B)
    first = 8 + 7 * side
    mass = np.zeros((7, 7))
    potential = 0.0
    bodies = []
    for j in range(7):
        link = model.links[first + j]
        bodies.append(
            (j, transforms[first + j], link.mass, np.array(link.com_C), np.array(link.inertia_C).reshape(3, 3))
        )
    load = config.arms[side]
    bodies.append((
        6,
        transforms[first + 6] @ np.array(model.T_C_tool[side]).reshape(4, 4),
        load.load_mass,
        np.array(load.load_com),
        np.array(load.load_inertia).reshape(3, 3),
    ))
    for j, T_W_C, m, c_C, I_C in bodies:
        c_W = T_W_C[:3, :3] @ c_C + T_W_C[:3, 3]
        Jv = np.zeros((3, 7))
        Jw = np.zeros((3, 7))
        for k in range(j + 1):
            Jv[:, k] = np.cross(axes[first + k], c_W - origins[first + k])
            Jw[:, k] = axes[first + k]
        mass += m * Jv.T @ Jv + Jw.T @ T_W_C[:3, :3] @ I_C @ T_W_C[:3, :3].T @ Jw
        potential -= m * np.dot(model.gravity_W, c_W)
    return mass, potential


def feedforward(model, config, q, dq, side, R_W_B=None):
    """Compute gravity and Christoffel velocity terms using independent finite differences."""
    first = 8 + 7 * side
    h = 2e-5
    grad_mass = np.zeros((7, 7, 7))
    gravity = np.zeros(7)
    for j in range(7):
        plus = q.copy()
        minus = q.copy()
        plus[first + j] += h
        minus[first + j] -= h
        Mp, Up = mass_and_potential(model, config, plus, side, R_W_B)
        Mm, Um = mass_and_potential(model, config, minus, side, R_W_B)
        grad_mass[:, :, j] = (Mp - Mm) / (2 * h)
        gravity[j] = (Up - Um) / (2 * h)
    velocity = dq[first : first + 7]
    result = gravity.copy()
    for i in range(7):
        for j in range(7):
            for k in range(7):
                result[i] += (
                    0.5 * (grad_mass[i, j, k] + grad_mass[i, k, j] - grad_mass[j, k, i]) * velocity[j] * velocity[k]
                )
    return result
