# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Draw the simulation's collision shapes as a wireframe over a window's image."""

import numpy as np
from enum import IntEnum
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.transform import Rotation

NEAR_M = 0.01
CIRCLE_SEGMENTS = 24
COPLANAR_COS = 0.9998
"""Edges between faces whose normals are closer than this are not drawn."""


class ColliderGroup(IntEnum):
    """What a collision shape belongs to."""

    DYNAMIC = 0
    STATIC = 1
    ROBOT = 2


GROUP_COLORS = {
    ColliderGroup.DYNAMIC: (1.0, 0.45, 0.1, 1.0),
    ColliderGroup.STATIC: (0.1, 0.75, 1.0, 0.8),
    ColliderGroup.ROBOT: (0.3, 0.9, 0.3, 0.6),
}


# 1. Edges of one shape
# Every function returns segments of shape (number of segments, 2, 3) in the shape's own frame S.


def box_edges(half_extents) -> np.ndarray:
    """Return the 12 edges of a box centred at the origin."""
    corners_S = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * half_extents
    pairs = [(a, b) for a in range(8) for b in range(a + 1, 8) if bin(a ^ b).count("1") == 1]
    return corners_S[np.array(pairs)]


def mesh_edges(vertices, triangles) -> np.ndarray:
    """Return a triangle mesh's edges, leaving out those inside a flat face."""
    vertices, triangles = np.asarray(vertices, dtype=float), np.asarray(triangles, dtype=int).reshape(-1, 3)
    normals = np.cross(
        vertices[triangles[:, 1]] - vertices[triangles[:, 0]], vertices[triangles[:, 2]] - vertices[triangles[:, 0]]
    )
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = normals / np.maximum(lengths, 1e-12)
    faces_of_edge = {}
    for face, triangle in enumerate(triangles):
        for start, end in zip(triangle, np.roll(triangle, -1)):
            faces_of_edge.setdefault((min(start, end), max(start, end)), []).append(face)
    edges = []
    for edge, faces in faces_of_edge.items():
        # The two triangles of a hull face may be wound in opposite directions.
        if len(faces) != 2 or abs(normals[faces[0]] @ normals[faces[1]]) < COPLANAR_COS:
            edges.append(edge)
    return vertices[np.array(edges, dtype=int).reshape(-1, 2)]


def convex_hull_edges(vertices) -> np.ndarray:
    """Return the edges of the convex hull of points, or no edges when they span no volume."""
    try:
        hull = ConvexHull(vertices)
    except QhullError:
        return np.empty((0, 2, 3))
    return mesh_edges(hull.points, hull.simplices)


def _circle(radius, z) -> np.ndarray:
    angles = np.linspace(0.0, 2.0 * np.pi, CIRCLE_SEGMENTS + 1)
    points_S = np.stack((radius * np.cos(angles), radius * np.sin(angles), np.full_like(angles, z)), axis=1)
    return np.stack((points_S[:-1], points_S[1:]), axis=1)


def _sphere_edges(radii) -> np.ndarray:
    circle_S = _circle(1.0, 0.0)
    return np.concatenate((circle_S, circle_S[..., [2, 0, 1]], circle_S[..., [1, 2, 0]])) * radii


def _tube_edges(radius, half_height) -> np.ndarray:
    sides = []
    for x, y in ((radius, 0), (-radius, 0), (0, radius), (0, -radius)):
        sides.append([[x, y, -half_height], [x, y, half_height]])
    return np.concatenate((_circle(radius, -half_height), _circle(radius, half_height), np.array(sides, dtype=float)))


def shape_edges(shape_type: int, scale, source) -> np.ndarray:
    """Return the edges of one Newton shape; shapes without a finite surface have none."""
    from newton import GeoType

    scale = np.asarray(scale, dtype=float)
    if shape_type == GeoType.BOX:
        return box_edges(scale)
    if shape_type == GeoType.SPHERE:
        return _sphere_edges([scale[0]] * 3)
    if shape_type == GeoType.ELLIPSOID:
        return _sphere_edges(scale)
    if shape_type == GeoType.CYLINDER:
        return _tube_edges(scale[0], scale[1])
    if shape_type == GeoType.CAPSULE:
        caps = [_sphere_edges([scale[0]] * 3) + [0.0, 0.0, z] for z in (-scale[1], scale[1])]
        return np.concatenate([_tube_edges(scale[0], scale[1]), *caps])
    if shape_type == GeoType.CONVEX_MESH and source is not None:
        return convex_hull_edges(np.asarray(source.vertices) * scale)
    if shape_type == GeoType.MESH and source is not None:
        return mesh_edges(np.asarray(source.vertices) * scale, source.indices)
    return np.empty((0, 2, 3))


# 2. All shapes of the first environment


class ColliderEdges:
    """World-frame edges of the first environment's enabled collision shapes."""

    def __init__(self, model):
        """Read the edges of a Newton model once, in the frame of the body that carries each shape."""
        from newton import ShapeFlags

        types, flags, bodies = model.shape_type.numpy(), model.shape_flags.numpy(), model.shape_body.numpy()
        scales, transforms = model.shape_scale.numpy(), model.shape_transform.numpy()
        segments_B, segment_bodies, groups = [np.empty((0, 2, 3))], [], []
        for shape, label in enumerate(model.shape_label):
            if not flags[shape] & ShapeFlags.COLLIDE_SHAPES or ("/envs/" in label and "/envs/env_0/" not in label):
                continue
            edges_S = shape_edges(types[shape], scales[shape], model.shape_source[shape])
            T_B_S = np.array(transforms[shape], dtype=float)
            segments_B.append(Rotation.from_quat(T_B_S[3:]).apply(edges_S.reshape(-1, 3)).reshape(-1, 2, 3) + T_B_S[:3])
            segment_bodies += [int(bodies[shape])] * len(edges_S)
            if "/Robot/" in label:
                group = ColliderGroup.ROBOT
            else:
                group = ColliderGroup.STATIC if bodies[shape] < 0 else ColliderGroup.DYNAMIC
            groups += [group] * len(edges_S)
        self._segments_B = np.concatenate(segments_B)
        self._bodies = np.array(segment_bodies, dtype=int)
        self.groups = np.array(groups, dtype=int)

    def segments_W(self, body_q, groups) -> tuple[np.ndarray, np.ndarray]:
        """Return the segments of some groups at the given body poses, and the group of each segment.

        Args:
            body_q: World poses of the model's bodies as position and xyzw quaternion, one row per body.
            groups: The groups to return.
        """
        chosen = np.isin(self.groups, list(groups))
        segments, bodies = self._segments_B[chosen].copy(), self._bodies[chosen]
        moving = bodies >= 0
        if moving.any():
            T_W_B = np.asarray(body_q, dtype=float)[bodies[moving]]
            q_W_B = Rotation.from_quat(np.repeat(T_W_B[:, 3:], 2, axis=0))
            points_W = q_W_B.apply(segments[moving].reshape(-1, 3)).reshape(-1, 2, 3)
            segments[moving] = points_W + T_W_B[:, None, :3]
        return segments, self.groups[chosen]


# 3. Drawing

_VERTEX_SHADER = """#version 330 core
in vec4 position;
in vec4 color;
out vec4 line_color;
void main() { gl_Position = position; line_color = color; }
"""
_FRAGMENT_SHADER = """#version 330 core
in vec4 line_color;
out vec4 fragment;
void main() { fragment = line_color; }
"""


def clip_positions(points_W, t_W_eye, axes_W, tan_x: float, tan_y: float) -> np.ndarray:
    """Return homogeneous clip coordinates of world points for a pinhole camera.

    Args:
        points_W: Points, one row each.
        t_W_eye: Camera position.
        axes_W: Forward, right and up unit vectors.
        tan_x: Tangent of half the horizontal field of view.
        tan_y: Tangent of half the vertical field of view.
    """
    forward, right, up = axes_W
    offsets_W = np.asarray(points_W, dtype=float) - t_W_eye
    depth = offsets_W @ forward
    # With this z, OpenGL's clipping removes everything nearer than NEAR_M.
    columns = (offsets_W @ right / tan_x, offsets_W @ up / tan_y, depth - 2.0 * NEAR_M, depth)
    return np.stack(columns, axis=1).astype(np.float32)


class WireframeRenderer:
    """Draw colored line segments over the current GL framebuffer, without depth test."""

    def __init__(self):
        """Create the GL objects; the window's context must be current."""
        from pyglet import gl
        from pyglet.graphics.shader import Shader, ShaderProgram

        self._program = ShaderProgram(Shader(_VERTEX_SHADER, "vertex"), Shader(_FRAGMENT_SHADER, "fragment"))
        self._array, self._buffer = gl.GLuint(), gl.GLuint()
        gl.glGenVertexArrays(1, self._array)
        gl.glGenBuffers(1, self._buffer)
        gl.glBindVertexArray(self._array)
        gl.glBindBuffer(gl.GL_ARRAY_BUFFER, self._buffer)
        for name, offset in (("position", 0), ("color", 16)):
            location = self._program.attributes[name]["location"]
            gl.glEnableVertexAttribArray(location)
            gl.glVertexAttribPointer(location, 4, gl.GL_FLOAT, gl.GL_FALSE, 32, offset)
        gl.glBindVertexArray(0)
        gl.glBindBuffer(gl.GL_ARRAY_BUFFER, 0)

    def draw(self, positions, colors, framebuffer_size) -> None:
        """Draw consecutive pairs of clip-space positions as lines, one RGBA color per position."""
        from pyglet import gl

        data = np.concatenate((positions, colors), axis=1).astype(np.float32)
        depth_test, blend = gl.glIsEnabled(gl.GL_DEPTH_TEST), gl.glIsEnabled(gl.GL_BLEND)
        gl.glViewport(0, 0, *framebuffer_size)
        gl.glDisable(gl.GL_DEPTH_TEST)
        gl.glEnable(gl.GL_BLEND)
        gl.glBlendFunc(gl.GL_SRC_ALPHA, gl.GL_ONE_MINUS_SRC_ALPHA)
        self._program.use()
        gl.glBindVertexArray(self._array)
        gl.glBindBuffer(gl.GL_ARRAY_BUFFER, self._buffer)
        gl.glBufferData(gl.GL_ARRAY_BUFFER, data.nbytes, data.ctypes.data, gl.GL_STREAM_DRAW)
        gl.glDrawArrays(gl.GL_LINES, 0, len(data))
        gl.glBindBuffer(gl.GL_ARRAY_BUFFER, 0)
        gl.glBindVertexArray(0)
        self._program.stop()
        if depth_test:
            gl.glEnable(gl.GL_DEPTH_TEST)
        if not blend:
            gl.glDisable(gl.GL_BLEND)
