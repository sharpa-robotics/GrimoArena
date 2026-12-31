# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Project contact motion onto the calibrated fingertip surface.

S and S0 are the current and first-contact sensor frames, DP is the distal
phalanx, and O is the contacted object. Static objects use the world frame W.
"""

import torch

import warp as wp

from sharpa_d01.tactile.config import DEFORM3_MM_PER_CODE_SQUARED, DEFORM3_ZERO_CODE, MAX_TANGENTIAL_DISPLACEMENT_M
from sharpa_d01.tactile.raycast import RayHits


@wp.struct
class _ContactPatches:
    """One contact interval per fingertip and object. Each object belongs to a single environment."""

    in_contact: wp.array2d(dtype=bool)
    T_O_S0: wp.array2d(dtype=wp.transform)
    T_S0_S: wp.array2d(dtype=wp.transform)
    axes_S: wp.array2d(dtype=wp.vec3)


@wp.func
def _relative_pose(T_W_A: wp.transform, T_W_B: wp.transform):
    """Compute T_A_B, subtracting translations before rotation to preserve small displacements."""
    q_A_W = wp.quat_inverse(wp.transform_get_rotation(T_W_A))
    t_A_B = wp.quat_rotate(q_A_W, wp.transform_get_translation(T_W_B) - wp.transform_get_translation(T_W_A))
    return wp.transform(t_A_B, q_A_W * wp.transform_get_rotation(T_W_B))


@wp.func
def _principal_contact_axis(normal_covariance_W: wp.mat33):
    """Return the principal direction of the sign-independent normal covariance."""
    basis_W, eigenvalues = wp.eig3(normal_covariance_W)
    principal = int(0)
    if eigenvalues[1] > eigenvalues[principal]:
        principal = 1
    if eigenvalues[2] > eigenvalues[principal]:
        principal = 2
    return wp.vec3(basis_W[0, principal], basis_W[1, principal], basis_W[2, principal])


@wp.kernel
def _update_contact_patches(
    active: wp.array(dtype=bool),
    target_envs: wp.array(dtype=int),
    target_bodies: wp.array(dtype=int),
    pad_bodies: wp.array2d(dtype=int),
    body_q: wp.array(dtype=wp.transform),
    T_DP_S: wp.array(dtype=wp.transform),
    hits: RayHits,
    pixels_per_site: int,
    patches: _ContactPatches,
):
    site, target = wp.tid()
    env = target_envs[target]
    if not active[env]:
        return

    covariance_W = wp.mat33(0.0)
    count = float(0.0)
    start = site * pixels_per_site
    for index in range(start, start + pixels_per_site):
        if hits.target[env, index] == target:
            normal_W = hits.normal_W[env, index]
            covariance_W += wp.outer(normal_W, normal_W)
            count += 1.0
    if count == 0.0:
        patches.in_contact[site, target] = False
        return

    T_W_S = body_q[pad_bodies[env, site]] * T_DP_S[site]
    T_W_O = wp.transform_identity()
    if target_bodies[target] >= 0:
        T_W_O = body_q[target_bodies[target]]
    T_O_S = _relative_pose(T_W_O, T_W_S)
    if not wp.isfinite(wp.transform_get_translation(T_O_S)) or not wp.isfinite(wp.transform_get_rotation(T_O_S)):
        patches.in_contact[site, target] = False
        return

    axis_W = _principal_contact_axis(covariance_W / count)
    patches.axes_S[site, target] = wp.normalize(wp.quat_rotate_inv(wp.transform_get_rotation(T_W_S), axis_W))
    if not patches.in_contact[site, target]:
        patches.T_O_S0[site, target] = T_O_S
        patches.in_contact[site, target] = True
    # Express each hit in S0 without transforming every pixel through the world origin.
    patches.T_S0_S[site, target] = _relative_pose(patches.T_O_S0[site, target], T_O_S)


@wp.kernel
def _compute_taxel_displacements(
    active: wp.array(dtype=bool),
    T_DP_S: wp.array(dtype=wp.transform),
    points_DP: wp.array2d(dtype=wp.vec3),
    normals_DP: wp.array2d(dtype=wp.vec3),
    hits: RayHits,
    patches: _ContactPatches,
    gains: wp.array(dtype=wp.vec3),
    displacement_S: wp.array2d(dtype=wp.vec3),
):
    env, site, pixel = wp.tid()
    if not active[env]:
        return
    index = site * normals_DP.shape[1] + pixel
    target = hits.target[env, index]
    if target < 0:
        displacement_S[env, index] = wp.vec3(0.0)
        return
    if not patches.in_contact[site, target]:
        displacement_S[env, index] = wp.vec3(0.0)
        return

    depth_m = hits.distance_m[env, index]
    T_S_DP = wp.transform_inverse(T_DP_S[site])
    normal_S = wp.normalize(wp.transform_vector(T_S_DP, normals_DP[site, pixel]))
    hit_S = wp.transform_point(T_S_DP, points_DP[site, pixel]) + depth_m * normal_S
    delta_S = hit_S - wp.transform_point(patches.T_S0_S[site, target], hit_S)

    # Remove motion along the object normal, then project shear onto the local pad tangent.
    axis_S = patches.axes_S[site, target]
    shear_S = delta_S - wp.dot(delta_S, axis_S) * axis_S
    patch_S = shear_S - wp.dot(shear_S, normal_S) * normal_S
    alignment = wp.dot(normal_S, axis_S)
    geometry_S = depth_m * alignment * (axis_S - alignment * normal_S)
    tangent_S = gains[site][0] * patch_S + gains[site][1] * geometry_S
    length_m = wp.length(tangent_S)
    if length_m > MAX_TANGENTIAL_DISPLACEMENT_M:
        tangent_S *= MAX_TANGENTIAL_DISPLACEMENT_M / length_m
    displacement_S[env, index] = gains[site][2] * depth_m * normal_S + tangent_S


class Deform3:
    """Track first contact and compute calibrated TacMap XYZ codes on the sensor device."""

    def __init__(self, surface, raycast, tactile_cfg):
        self.surface = surface
        self.target_envs = raycast.envs
        self.target_bodies = raycast.bodies
        device = surface.points.device
        sites = tactile_cfg.sites.values()
        self.T_DP_S = wp.array(
            [wp.transform(site["t_DP_S"], site["q_DP_S"]) for site in sites], dtype=wp.transform, device=device
        )
        self.gains = wp.array(
            [tactile_cfg.deform3_gains(site["map_kind"]) for site in sites], dtype=wp.vec3, device=device
        )
        shape = (len(sites), len(self.target_bodies))
        self.patches = _ContactPatches()
        self.patches.in_contact = wp.zeros(shape, dtype=bool, device=device)
        self.patches.T_O_S0 = wp.empty(shape, dtype=wp.transform, device=device)
        self.patches.T_S0_S = wp.empty(shape, dtype=wp.transform, device=device)
        self.patches.axes_S = wp.empty(shape, dtype=wp.vec3, device=device)
        self.displacement_S = wp.zeros(surface.ray_shape, dtype=wp.vec3, device=device)
        self.zero_code = torch.tensor(DEFORM3_ZERO_CODE, device=wp.device_to_torch(device), dtype=torch.float32)

    def reset(self, env_ids):
        """Clear only the selected environments' first-contact references."""
        wp.to_torch(self.displacement_S)[env_ids] = 0
        if len(self.target_envs):
            target_envs = wp.to_torch(self.target_envs).long()
            selected = torch.zeros(self.surface.map_shape[0], dtype=torch.bool, device=target_envs.device)
            selected[env_ids] = True
            wp.to_torch(self.patches.in_contact)[:, selected[target_envs]] = False

    def compute(self, hits: RayHits, body_q, active) -> torch.Tensor:
        """Advance active contact intervals and return a new uint8 XYZ map per fingertip."""
        if len(self.target_bodies):
            active_wp = wp.from_torch(active)
            pixels = self.surface.points.shape[1]
            wp.launch(
                _update_contact_patches,
                self.patches.in_contact.shape,
                [
                    active_wp,
                    self.target_envs,
                    self.target_bodies,
                    self.surface.body_ids,
                    body_q,
                    self.T_DP_S,
                    hits,
                    pixels,
                    self.patches,
                ],
                device=body_q.device,
            )
            wp.launch(
                _compute_taxel_displacements,
                (*self.surface.body_ids.shape, pixels),
                [
                    active_wp,
                    self.T_DP_S,
                    self.surface.points,
                    self.surface.normals,
                    hits,
                    self.patches,
                    self.gains,
                    self.displacement_S,
                ],
                device=body_q.device,
            )
        xyz_m = wp.to_torch(self.displacement_S).reshape(*self.surface.map_shape, 3)
        codes = torch.round(torch.sign(xyz_m) * torch.sqrt(xyz_m.abs() * (1000 / DEFORM3_MM_PER_CODE_SQUARED)))
        return (codes + self.zero_code).clamp(0, 255).to(torch.uint8)
