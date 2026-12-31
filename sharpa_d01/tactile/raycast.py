# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Warp exit distances through the union of a target's collision shapes."""

import numpy as np
import re
from typing import NamedTuple

import warp as wp
from newton import Axis, GeoType, Mesh, ShapeFlags


class WorldRays(NamedTuple):
    """World-space origins, inward directions and active calibrated taxels."""

    origins_W: wp.array
    directions_W: wp.array
    valid: wp.array


@wp.struct
class RayHits:
    """Borrowed ray exits. Misses have infinite depth for depth-only queries, or zero depth and target ID -1."""

    distance_m: wp.array2d(dtype=float)
    target: wp.array2d(dtype=int)
    normal_W: wp.array2d(dtype=wp.vec3)


@wp.struct
class TactileShape:
    lower: wp.vec3
    upper: wp.vec3
    plane_start: int
    plane_end: int
    triangle_mesh: wp.uint64


@wp.struct
class TactileTargetGeometry:
    offsets: wp.array(dtype=int)
    lower: wp.array(dtype=wp.vec3)
    upper: wp.array(dtype=wp.vec3)
    shapes: wp.array(dtype=TactileShape)
    planes: wp.array(dtype=wp.vec4)


# Only join boundaries within 0.1 micrometre, after finding a shape containing the origin.
_SEAM_TOLERANCE_M = 1.0e-7


@wp.func
def _within_bounds(point: wp.vec3, lower: wp.vec3, upper: wp.vec3, tolerance: float):
    for axis in range(3):  # noqa: SIM111 - Warp kernels require an explicit loop.
        if point[axis] < lower[axis] - tolerance or point[axis] > upper[axis] + tolerance:
            return False
    return True


@wp.func
def _connected_exit(
    shape: TactileShape, planes: wp.array(dtype=wp.vec4), origin: wp.vec3, direction: wp.vec3, depth: float
):
    tolerance = float(0.0)
    if depth > 0.0:
        tolerance = _SEAM_TOLERANCE_M
    point = origin + depth * direction
    if not _within_bounds(point, shape.lower, shape.upper, tolerance):
        return depth, wp.vec3(0.0)

    if shape.triangle_mesh != wp.uint64(0):
        # A general triangle mesh can contain cavities. Follow only the solid interval
        # containing the current point, using the mesh's oriented surface.
        start = depth + tolerance
        hit = wp.mesh_query_ray(shape.triangle_mesh, origin + start * direction, direction, 1.0e30)
        if hit.result and hit.sign < 0.0:
            return start + hit.t, hit.normal
        return depth, wp.vec3(0.0)

    # Clip the line against the outward face planes of this convex shape.
    enter = float(-1.0e30)
    leave = float(1.0e30)
    exit_normal = wp.vec3(0.0)
    for i in range(shape.plane_start, shape.plane_end):
        plane = planes[i]
        normal = wp.vec3(plane[0], plane[1], plane[2])
        distance = wp.dot(normal, origin) + plane[3]
        slope = wp.dot(normal, direction)
        if slope < -1.0e-9:
            enter = wp.max(enter, -distance / slope)
        elif slope > 1.0e-9:
            t = -distance / slope
            if t < leave:
                leave = t
                exit_normal = normal
        elif distance > 0.0:
            return depth, wp.vec3(0.0)
    if enter <= depth + tolerance and enter < leave and leave > depth:
        return leave, exit_normal
    return depth, wp.vec3(0.0)


@wp.func
def _target_exit_depth_and_normal(
    geometry: TactileTargetGeometry,
    target: int,
    body: int,
    body_q: wp.array(dtype=wp.transform),
    origin_W: wp.vec3,
    direction_W: wp.vec3,
    max_distance_m: float,
):
    """Return the connected exit depth and world-space normal, or zeros for an out-of-range ray."""
    T_W_O = wp.transform_identity()
    if body >= 0:
        T_W_O = body_q[body]
    T_O_W = wp.transform_inverse(T_W_O)
    origin_O = wp.transform_point(T_O_W, origin_W)
    if not _within_bounds(origin_O, geometry.lower[target], geometry.upper[target], 0.0):
        return 0.0, wp.vec3(0.0)
    direction_O = wp.transform_vector(T_O_W, direction_W)
    depth_m = float(0.0)
    exit_normal_O = wp.vec3(0.0)
    # A later part can connect a previously visited part to the origin.
    while depth_m <= max_distance_m:
        previous = depth_m
        for i in range(geometry.offsets[target], geometry.offsets[target + 1]):
            end, normal_O = _connected_exit(geometry.shapes[i], geometry.planes, origin_O, direction_O, depth_m)
            if end > depth_m:
                exit_normal_O = normal_O
                depth_m = end
        if depth_m == previous:
            return depth_m, wp.transform_vector(T_W_O, exit_normal_O)
    return 0.0, wp.vec3(0.0)


@wp.kernel
def query_tactile_exit_distances(
    geometry: TactileTargetGeometry,
    target_bodies: wp.array(dtype=int),
    target_envs: wp.array(dtype=int),
    body_q: wp.array(dtype=wp.transform),
    points_W: wp.array2d(dtype=wp.vec3),
    normals_W: wp.array2d(dtype=wp.vec3),
    valid: wp.array2d(dtype=bool),
    max_distance_m: float,
    depths: wp.array2d(dtype=float),
):
    target, pixel = wp.tid()
    env = target_envs[target]
    if valid[env, pixel]:
        depth_m, _ = _target_exit_depth_and_normal(
            geometry, target, target_bodies[target], body_q, points_W[env, pixel], normals_W[env, pixel], max_distance_m
        )
        if depth_m > 0.0:
            wp.atomic_min(depths, env, pixel, depth_m)


@wp.kernel
def query_tactile_contacts(
    geometry: TactileTargetGeometry,
    target_bodies: wp.array(dtype=int),
    env_offsets: wp.array(dtype=int),
    body_q: wp.array(dtype=wp.transform),
    points_W: wp.array2d(dtype=wp.vec3),
    normals_W: wp.array2d(dtype=wp.vec3),
    valid: wp.array2d(dtype=bool),
    max_distance_m: float,
    hits: RayHits,
):
    env, pixel = wp.tid()
    nearest_depth_m = float(0.0)
    target_id = int(-1)
    normal_W = wp.vec3(0.0)
    if valid[env, pixel]:
        for target in range(env_offsets[env], env_offsets[env + 1]):
            depth_m, exit_normal_W = _target_exit_depth_and_normal(
                geometry,
                target,
                target_bodies[target],
                body_q,
                points_W[env, pixel],
                normals_W[env, pixel],
                max_distance_m,
            )
            if depth_m > 0.0 and (target_id < 0 or depth_m < nearest_depth_m):
                target_id = target
                nearest_depth_m = depth_m
                normal_W = exit_normal_W
    hits.distance_m[env, pixel] = nearest_depth_m
    hits.target[env, pixel] = target_id
    hits.normal_W[env, pixel] = normal_W


def _shape_triangles(model, shape, kind, scale, transform):
    """Return collision triangles in the parent body frame."""
    if kind in (GeoType.MESH, GeoType.CONVEX_MESH):
        source = model.shape_source[shape]
        if kind == GeoType.CONVEX_MESH:
            source = source.compute_convex_hull()
        points = source.vertices * scale
    else:
        factories = {
            GeoType.BOX: lambda: Mesh.create_box(*scale, compute_inertia=False),
            GeoType.SPHERE: lambda: Mesh.create_sphere(scale[0], compute_inertia=False),
            GeoType.CAPSULE: lambda: Mesh.create_capsule(scale[0], scale[1], up_axis=Axis.Z, compute_inertia=False),
            GeoType.CYLINDER: lambda: Mesh.create_cylinder(scale[0], scale[1], up_axis=Axis.Z, compute_inertia=False),
        }
        assert kind in factories, f"Unsupported tactile target shape: {model.shape_label[shape]} ({kind})"
        source = factories[kind]()
        points = source.vertices
    T_B_G = wp.transform(transform[:3], transform[3:])
    points_B = np.array([wp.transform_point(T_B_G, wp.vec3(*p)) for p in points], dtype=np.float32)
    return points_B, np.asarray(source.indices).reshape(-1, 3)


def make_tactile_body_mesh(model, shape_ids, device):
    """Combine the fingertip collision triangles for calibration surface alignment."""
    vertices, triangles = [], []
    offset = 0
    types, scales = model.shape_type.numpy(), model.shape_scale.numpy()
    transforms = model.shape_transform.numpy()
    for shape in shape_ids:
        points_B, faces = _shape_triangles(model, shape, types[shape], scales[shape], transforms[shape])
        vertices.append(points_B)
        triangles.append(faces.ravel() + offset)
        offset += len(points_B)
    return wp.Mesh(
        points=wp.array(np.concatenate(vertices), dtype=wp.vec3, device=device),
        indices=wp.array(np.concatenate(triangles), dtype=int, device=device),
    )


def _convex_face_planes(vertices, faces):
    """Return outward unit face planes in metres, omitting degenerate triangles."""
    triangles = vertices.astype(np.float64)[faces]
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    valid = lengths > 0
    normals = normals[valid] / lengths[valid, None]
    anchors = triangles[valid, 0]
    inward = np.einsum("ij,ij->i", normals, vertices.mean(axis=0) - anchors) > 0
    normals[inward] *= -1
    offsets = -np.einsum("ij,ij->i", normals, anchors)
    return np.unique(np.column_stack((normals, offsets)).astype(np.float32), axis=0)


class RaycastTargets:
    """Group collision parts by target and cache their geometry in body coordinates."""

    def __init__(self, model, tactile_cfg, ray_shape):
        pattern = re.compile(tactile_cfg.target_shape_expr.replace("{ENV_REGEX_NS}", r"/World/envs/env_\d+"))
        groups = {}
        bodies, flags = model.shape_body.numpy(), model.shape_flags.numpy()
        for shape, label in enumerate(model.shape_label):
            match = re.match(r"/World/envs/env_(\d+)/([^/]+)", label)
            if match and pattern.fullmatch(label) and flags[shape] & ShapeFlags.COLLIDE_SHAPES:
                env = int(match[1])
                assert match[2] != "Robot", "Tactile targets must exclude the robot"
                body = int(bodies[shape])
                # Static shapes share Newton body -1, even across distinct scene assets.
                parent = label.rpartition("/")[0] if label != match[0] else label
                key = (env, body, parent if body < 0 else "")
                groups.setdefault(key, []).append(shape)
        types, scales = model.shape_type.numpy(), model.shape_scale.numpy()
        transforms = model.shape_transform.numpy()
        self.meshes = []  # Own Warp meshes referenced by triangle_mesh for non-convex shapes.
        parts, planes, offsets = [], [], [0]
        lower, upper = [], []
        groups = dict(sorted(groups.items(), key=lambda item: item[0][0]))
        for ids in groups.values():
            for shape in ids:
                vertices, faces = _shape_triangles(model, shape, types[shape], scales[shape], transforms[shape])
                part = TactileShape()
                part.lower = wp.vec3(*vertices.min(axis=0))
                part.upper = wp.vec3(*vertices.max(axis=0))
                part.plane_start = len(planes)
                if types[shape] == GeoType.MESH:
                    mesh = wp.Mesh(
                        points=wp.array(vertices, dtype=wp.vec3, device=model.device),
                        indices=wp.array(faces.ravel(), dtype=int, device=model.device),
                    )
                    self.meshes.append(mesh)
                    part.triangle_mesh = mesh.id
                else:
                    planes.extend(_convex_face_planes(vertices, faces))
                part.plane_end = len(planes)
                parts.append(part)
            target_parts = parts[offsets[-1] :]
            lower.append(np.min([part.lower for part in target_parts], axis=0))
            upper.append(np.max([part.upper for part in target_parts], axis=0))
            offsets.append(len(parts))

        self.geometry = TactileTargetGeometry()
        self.geometry.lower = wp.array(np.asarray(lower).reshape(-1, 3), dtype=wp.vec3, device=model.device)
        self.geometry.upper = wp.array(np.asarray(upper).reshape(-1, 3), dtype=wp.vec3, device=model.device)
        self.geometry.shapes = wp.array(parts, dtype=TactileShape, device=model.device)
        self.geometry.planes = wp.array(np.asarray(planes).reshape(-1, 4), dtype=wp.vec4, device=model.device)
        self.geometry.offsets = wp.array(offsets, dtype=int, device=model.device)
        self.bodies = wp.array([key[1] for key in groups], dtype=int, device=model.device)
        self.envs = wp.array([key[0] for key in groups], dtype=int, device=model.device)
        counts = np.bincount([key[0] for key in groups], minlength=ray_shape[0])
        self.env_offsets = wp.array(np.r_[0, counts.cumsum()], dtype=int, device=model.device)
        self.shape_labels = [model.shape_label[i] for ids in groups.values() for i in ids]
        self.max_distance_m = tactile_cfg.max_distance_m
        self._depth_hits = RayHits()
        self._depth_hits.distance_m = wp.empty(ray_shape, dtype=float, device=model.device)
        self._contact_hits = RayHits()
        self._contact_hits.distance_m = self._depth_hits.distance_m

    def query(self, rays: WorldRays, body_q, *, with_contact_details: bool) -> RayHits:
        """Return exit depths and optional object IDs and normals in buffers reused on the next query."""
        hits = self._contact_hits if with_contact_details else self._depth_hits
        assert hits.distance_m.shape == rays.valid.shape, "Ray count differs from the calibrated surface"
        if with_contact_details:
            if hits.target is None:
                hits.target = wp.empty(rays.valid.shape, dtype=int, device=body_q.device)
                hits.normal_W = wp.empty(rays.valid.shape, dtype=wp.vec3, device=body_q.device)
            wp.launch(
                query_tactile_contacts,
                rays.valid.shape,
                [self.geometry, self.bodies, self.env_offsets, body_q, *rays, self.max_distance_m, hits],
                device=body_q.device,
            )
        else:
            hits.distance_m.fill_(float("inf"))
            if len(self.bodies):
                wp.launch(
                    query_tactile_exit_distances,
                    (len(self.bodies), rays.valid.shape[1]),
                    [self.geometry, self.bodies, self.envs, body_q, *rays, self.max_distance_m, hits.distance_m],
                    device=body_q.device,
                )
        return hits
