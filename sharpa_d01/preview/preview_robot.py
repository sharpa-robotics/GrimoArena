# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Export the D01 visual meshes in their owning rigid link frames for the live WebGL view."""

import json
import numpy as np
import struct
from pathlib import Path

from sharpa_d01.robot.joints import MOTION_JOINTS


def _material_color(prim):
    """Read the linear diffuse colour of the USD preview surface."""
    from pxr import Usd, UsdShade

    material = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
    if material:
        for shader in Usd.PrimRange(material.GetPrim()):
            if shader.IsA(UsdShade.Shader):
                color = UsdShade.Shader(shader).GetInput("diffuseColor")
                if color and color.Get() is not None:
                    return list(color.Get())
    return [0.68, 0.7, 0.73]


def _triangles_by_material(mesh):
    """Triangulate polygons without merging the visor, face and shell material subsets."""
    from pxr import UsdGeom

    counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get())
    vertices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
    offsets = np.cumsum(counts) - counts
    materials = [mesh.GetPrim()]
    groups = np.zeros(len(counts), dtype=np.int32)
    for child in mesh.GetPrim().GetChildren():
        if child.IsA(UsdGeom.Subset):
            subset = UsdGeom.Subset(child)
            if subset.GetElementTypeAttr().Get() == "face":
                groups[np.asarray(subset.GetIndicesAttr().Get(), dtype=np.int32)] = len(materials)
                materials.append(child)
    for index in np.unique(groups):
        mask = groups == index
        triangles = []
        for corner in range(1, int(counts[mask].max()) - 1):
            starts = offsets[mask & (counts > corner + 1)]
            triangles.append(vertices[starts[:, None] + [0, corner, corner + 1]])
        if triangles:
            yield _material_color(materials[index]), np.concatenate(triangles)


def _surface(points_L, faces):
    """Weld seams per material, simplify in metres and calculate angle-weighted vertex normals."""
    import fast_simplification

    used, indices = np.unique(faces.ravel(), return_inverse=True)
    points_L = points_L[used]
    # The CAD shells contain sub-millimetre slivers that stall edge collapse at metre scale.
    cell_m = 0.00030 if len(faces) > 100_000 else 0.00005
    cells = np.rint(points_L / cell_m).astype(np.int32)
    _, first, welded = np.unique(cells, axis=0, return_index=True, return_inverse=True)
    points_L = points_L[first].astype(np.float32)
    faces = welded[indices].reshape(-1, 3).astype(np.int32)
    a, b, c = faces.T
    faces = faces[(a != b) & (b != c) & (c != a)]
    if len(faces) > 500:
        large = np.ptp(points_L, axis=0).max() > 0.09
        target = min(12_000, max(380, len(faces) // (6 if large else 16)))
        points_mm, faces = fast_simplification.simplify(points_L * 1000, faces, target_count=target, agg=7)
        points_L = points_mm / 1000
    a, b, c = points_L[faces].transpose(1, 0, 2)
    normal_L = np.cross(b - a, c - a)
    area = np.linalg.norm(normal_L, axis=1, keepdims=True)
    normal_L /= np.maximum(area, 1e-15)
    normals_L = np.zeros_like(points_L)
    for corner in faces.T:
        angle = np.arctan2(area, np.sum((b - a) * (c - a), axis=1, keepdims=True))
        np.add.at(normals_L, corner, normal_L * angle)
        a, b, c = b, c, a
    normals_L /= np.maximum(np.linalg.norm(normals_L, axis=1, keepdims=True), 1e-12)
    return np.column_stack((points_L, normals_L)).astype("<f4"), faces.astype("<u4")


def robot_mesh_bytes(usd_path: Path) -> bytes:
    """Pack a JSON draw list, interleaved xyz/normal vertices and uint32 triangle indices for WebGL."""
    from pxr import Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.Open(str(usd_path))
    cache = UsdGeom.XformCache()
    meters = UsdGeom.GetStageMetersPerUnit(stage)
    incoming = {}
    for prim in stage.Traverse():
        if prim.IsA(UsdPhysics.Joint) and prim.GetName() in MOTION_JOINTS:
            child = UsdPhysics.Joint(prim).GetBody1Rel().GetTargets()[0]
            incoming[child] = prim.GetName()

    draws, vertices, indices = [], [], []
    vertex_count = index_count = 0
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mesh = UsdGeom.Mesh(prim)
        if mesh.ComputePurpose() not in ("default", "render") or mesh.ComputeVisibility() == "invisible":
            continue
        link = prim
        while link and not link.HasAPI(UsdPhysics.RigidBodyAPI):
            link = link.GetParent()
        if not link:
            continue
        # USD matrices use row vectors. Preserve the visual's scale but use a rigid frame for the simulated link.
        T_W_L = cache.GetLocalToWorldTransform(link).RemoveScaleShear()
        T_L_M = np.array(cache.GetLocalToWorldTransform(prim) * T_W_L.GetInverse()).T
        points_M = np.asarray(mesh.GetPointsAttr().Get())
        points_L = (points_M @ T_L_M[:3, :3].T + T_L_M[:3, 3]) * meters
        for color, triangles in _triangles_by_material(mesh):
            surface, faces = _surface(points_L, triangles)
            if not faces.size:
                continue
            draws.append({
                "link": link.GetName(),
                "joint": incoming.get(link.GetPath()),
                "color": color,
                "start": index_count,
                "count": faces.size,
            })
            vertices.append(surface.tobytes())
            indices.append((faces + vertex_count).tobytes())
            vertex_count += len(surface)
            index_count += faces.size

    assert draws, "D01 has no visible rigid link meshes"
    # Prefix with byte length of the padded UTF-8 header. Both typed arrays start on four-byte boundaries.
    header = json.dumps({"draws": draws, "vertices": vertex_count}, separators=(",", ":")).encode()
    header += b" " * (-len(header) % 4)
    return b"".join([struct.pack("<I", len(header)), header, *vertices, *indices])
