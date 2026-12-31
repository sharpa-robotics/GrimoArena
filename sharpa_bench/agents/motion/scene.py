# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Visible surfaces in D01 north coordinates, from the current public stereo estimate only."""

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


class MissingGeometry(ValueError):
    pass


def balls(base, model):
    centers, radii, links = [], [], []
    for name, group in model["spheres"].items():
        t = base[name]
        for item in group:
            centers.append(t[:3, :3] @ item["center"] + t[:3, 3])
            radii.append(item["radius"])
            links.append(name)
    return np.array(centers), np.array(radii), links


def visible_cloud(depth, K, D, base, model):
    import cv2

    if depth.ndim != 2 or K.shape != (3, 3) or D.shape != (5,) or not np.isfinite(K).all() or not np.isfinite(D).all():
        raise MissingGeometry("invalid calibration")
    mount = base["neck_link_3"]
    rotation = mount[:3, :3] @ Rotation.from_quat(model["xyzw"]).as_matrix()
    translation = mount[:3, :3] @ model["translation"] + mount[:3, 3]
    z = depth[::3, ::3]
    v, u = np.where(np.isfinite(z) & (z >= 0.08) & (z <= 4.0))
    if len(v) < 100:
        raise MissingGeometry("insufficient disparity")
    xy = cv2.undistortPoints((np.column_stack((u, v)) * 3.0).reshape(-1, 1, 2), K, D).reshape(-1, 2)
    points = (np.c_[xy, np.ones(len(v))] * z[v, u, None]) @ rotation.T + translation
    points = points[(np.abs(points) < 2.6).all(axis=1)]
    centers, radii, _ = balls(base, model)
    keep = np.ones(len(points), bool)
    for indices in cKDTree(points).query_ball_point(centers, radii + 0.012):
        keep[indices] = False
    points = points[keep]
    if len(points) < 100:
        raise MissingGeometry("insufficient external surface")
    # Occupied 3 cm cells. No ray clearing and no inferred objects behind occlusions.
    return (np.unique(np.floor(points / 0.03), axis=0) + 0.5) * 0.03


def surface_mesh(points):
    # One closed cube per occupied cell, with outward winding.
    corners = np.array(
        [
            [-1, -1, -1],
            [1, -1, -1],
            [1, 1, -1],
            [-1, 1, -1],
            [-1, -1, 1],
            [1, -1, 1],
            [1, 1, 1],
            [-1, 1, 1],
        ],
        np.float32,
    )
    faces = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [1, 2, 6],
            [1, 6, 5],
            [2, 3, 7],
            [2, 7, 6],
            [3, 0, 4],
            [3, 4, 7],
        ],
        np.int32,
    )
    vertices = (points[:, None, :] + corners[None] * 0.015).reshape(-1, 3).astype(np.float32)
    triangles = (faces[None] + 8 * np.arange(len(points), dtype=np.int32)[:, None, None]).reshape(-1, 3)
    return vertices, triangles
