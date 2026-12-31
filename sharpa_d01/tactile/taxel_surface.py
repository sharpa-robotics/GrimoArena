# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Calibrated virtual skin aligned along its inward normals to Newton's finger pads."""

import hashlib
import json
import numpy as np
import re
from pathlib import Path

import warp as wp

from sharpa_d01.tactile.config import make_tactile_pad_shape_pattern
from sharpa_d01.tactile.raycast import WorldRays, make_tactile_body_mesh


def load_tactile_surface_maps(tactile_cfg):
    """Read hashed TH/4F calibration maps in metres and inward unit normals."""
    directory = Path(tactile_cfg.calibration_directory)
    manifest_bytes = (directory / "calibration.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    assert manifest["schema"] == "sharpa.tactile-calibration.v2"
    assert manifest["point_scale_m"] == 0.001 and manifest["flip_normals"] is True
    maps = {}
    for kind in {site["map_kind"] for site in tactile_cfg.sites.values()}:
        arrays = []
        for field in ("point", "normal", "clearance"):
            path = directory / f"tactileSensor_map_{kind}_{field}.npy"
            assert hashlib.sha256(path.read_bytes()).hexdigest() == manifest["sha256"][path.name]
            value = np.load(path, allow_pickle=False)
            assert value.shape == ((240, 240) if field == "clearance" else (240, 240, 3))
            assert np.isfinite(value).all()
            sampled = value[:: tactile_cfg.resolution_step, :: tactile_cfg.resolution_step].astype(np.float32)
            arrays.append(sampled.reshape(-1) if field == "clearance" else sampled.reshape(-1, 3))
        points, normals, clearance = arrays
        lengths = np.linalg.norm(normals, axis=-1)
        # TH/4F maps store zero when the inward ray has no forward entry into the reference hull.
        valid = (lengths > 1e-8) & (clearance > 0)
        assert valid.any() and np.all((clearance >= 0) & (clearance < tactile_cfg.max_distance_m))
        normals[valid] /= -lengths[valid, None]
        maps[kind] = points * 0.001, normals, valid, clearance
    return maps, hashlib.sha256(manifest_bytes).hexdigest(), manifest["clearance_model"]


@wp.kernel
def align_tactile_surface(
    mesh: wp.uint64,
    T_DP_S: wp.transform,
    points_S: wp.array(dtype=wp.vec3),
    normals_S: wp.array(dtype=wp.vec3),
    clearance: wp.array(dtype=float),
    span: float,
    valid: wp.array(dtype=bool),
    points_DP: wp.array(dtype=wp.vec3),
    normals_DP: wp.array(dtype=wp.vec3),
):
    pixel = wp.tid()
    if valid[pixel]:
        n_DP = wp.transform_vector(T_DP_S, normals_S[pixel])
        start_DP = wp.transform_point(T_DP_S, points_S[pixel]) - span * n_DP
        hit = wp.mesh_query_ray(mesh, start_DP, n_DP, 2.0 * span)
        valid[pixel] = hit.result and hit.sign > 0.0
        if valid[pixel]:
            points_DP[pixel] = start_DP + (hit.t - clearance[pixel]) * n_DP
            normals_DP[pixel] = n_DP


@wp.kernel
def _build_world_rays(
    body_ids: wp.array2d(dtype=int),
    body_q: wp.array(dtype=wp.transform),
    points_DP: wp.array2d(dtype=wp.vec3),
    normals_DP: wp.array2d(dtype=wp.vec3),
    valid_local: wp.array2d(dtype=bool),
    active: wp.array(dtype=bool),
    points_W: wp.array2d(dtype=wp.vec3),
    normals_W: wp.array2d(dtype=wp.vec3),
    valid: wp.array2d(dtype=bool),
):
    env, site, pixel = wp.tid()
    index = site * points_DP.shape[1] + pixel
    T_W_DP = body_q[body_ids[env, site]]
    points_W[env, index] = wp.transform_point(T_W_DP, points_DP[site, pixel])
    normals_W[env, index] = wp.transform_vector(T_W_DP, normals_DP[site, pixel])
    valid[env, index] = valid_local[site, pixel] and active[env]


class TaxelSurface:
    """Bind homogeneous D01 DP bodies and align one local calibration per fingertip."""

    def __init__(self, model, tactile_cfg, num_envs):
        maps, self.calibration_sha256, self.clearance_model = load_tactile_surface_maps(tactile_cfg)
        self.meshes = []
        points, normals, masks, body_ids, pad_ids = [], [], [], [], []
        shape_bodies = model.shape_body.numpy()
        for name, site in tactile_cfg.sites.items():
            ids = []
            for env in range(num_envs):
                pattern = re.compile(
                    make_tactile_pad_shape_pattern(site).replace("{ENV_REGEX_NS}", f"/World/envs/env_{env}")
                )
                shapes = [i for i, label in enumerate(model.shape_label) if pattern.fullmatch(label)]
                assert shapes, f"No Newton pad shapes for {name}, env {env}"
                bodies = {int(shape_bodies[i]) for i in shapes}
                assert len(bodies) == 1 and next(iter(bodies)) >= 0
                ids.append(next(iter(bodies)))
                pad_ids.extend(shapes)
                if env == 0:
                    mesh = make_tactile_body_mesh(model, shapes, model.device)
                    self.meshes.append(mesh)
            body_ids.append(ids)
            p, n, v, c = maps[site["map_kind"]]
            p_out = wp.zeros(len(p), dtype=wp.vec3, device=model.device)
            n_out = wp.zeros_like(p_out)
            valid = wp.array(v, dtype=bool, device=model.device)
            wp.launch(
                align_tactile_surface,
                len(p),
                [
                    mesh.id,
                    wp.transform(site["t_DP_S"], site["q_DP_S"]),
                    wp.array(p, dtype=wp.vec3, device=model.device),
                    wp.array(n, dtype=wp.vec3, device=model.device),
                    wp.array(c, dtype=float, device=model.device),
                    tactile_cfg.alignment_span_m,
                    valid,
                    p_out,
                    n_out,
                ],
                device=model.device,
            )
            coverage = valid.numpy().sum() / v.sum()
            assert coverage > 0.5, f"Check T_DP_S for {name}: only {coverage:.1%} calibration coverage"
            points.append(p_out.numpy())
            normals.append(n_out.numpy())
            masks.append(valid.numpy())
        self.body_ids = wp.array(np.asarray(body_ids).T.copy(), dtype=int, device=model.device)
        self.points = wp.array(np.asarray(points), dtype=wp.vec3, device=model.device)
        self.normals = wp.array(np.asarray(normals), dtype=wp.vec3, device=model.device)
        self.valid = wp.array(np.asarray(masks), dtype=bool, device=model.device)
        self.pad_ids = pad_ids
        height = tactile_cfg.map_size
        self.map_shape = (num_envs, len(points), height, height)
        self.valid_mask = wp.to_torch(self.valid).reshape(1, len(points), height, height)
        self.pad_body_ids = wp.to_torch(self.body_ids).long()
        self.ray_shape = (num_envs, self.points.size)
        self._rays = WorldRays(
            wp.empty(self.ray_shape, dtype=wp.vec3, device=model.device),
            wp.empty(self.ray_shape, dtype=wp.vec3, device=model.device),
            wp.empty(self.ray_shape, dtype=bool, device=model.device),
        )

    def world_rays(self, body_q, active) -> WorldRays:
        """Return world-space taxel rays in buffers reused on the next sample."""
        wp.launch(
            _build_world_rays,
            (*self.body_ids.shape, self.points.shape[1]),
            [self.body_ids, body_q, self.points, self.normals, self.valid, wp.from_torch(active), *self._rays],
            device=body_q.device,
        )
        return self._rays
