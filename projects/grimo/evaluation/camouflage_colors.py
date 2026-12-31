# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Measure the dominant albedo of the objects whose color condition C gives the surfaces under them.

    python -m projects.grimo.evaluation.camouflage_colors [--setting grimo24_v1] [--tasks T05,T10]

Prints every object's dominant sRGB color next to the one in the setting, and the share of the object's area within
``--radius`` (CIE76) of it. The setting holds the colors, so evaluations do not depend on this measurement; rerun it
when an object's asset or texture changes. Metallic objects look darker than their albedo, so the setting's color of
the metal box in T07 comes from rendered images and differs from the measurement.
"""

from __future__ import annotations

import argparse
import io
import json
import numpy as np
from tempfile import TemporaryDirectory

from PIL import Image
from pxr import Ar, Sdf, Usd, UsdGeom, UsdShade

from projects.grimo.evaluation.eval_setting import (
    hex_to_linear,
    linear_to_hex,
    linear_to_lab,
    load_setting,
    srgb_to_linear,
)
from projects.grimo.evaluation.grimo_eval import scene_paths
from scene_builder.config import load_scene_config
from scene_builder.usd_overrides import prepare_usd_assets


def _texture(asset: Sdf.AssetPath, cache: dict) -> np.ndarray:
    """Return a texture file's sRGB pixels in [0, 1]; the file may lie inside a USDZ package."""
    path = asset.resolvedPath or asset.path
    if path not in cache:
        buffer = Ar.GetResolver().OpenAsset(Ar.ResolvedPath(path)).GetBuffer()
        cache[path] = np.asarray(Image.open(io.BytesIO(bytes(buffer))).convert("RGB")) / 255.0
    return cache[path]


def _material_albedo(material: UsdShade.Material, uv: np.ndarray | None, count: int, cache: dict) -> np.ndarray:
    """Return the linear diffuse color of ``count`` surface points of one material, shape (count, 3)."""
    diffuse = material.ComputeSurfaceSource()[0].GetInput("diffuseColor")
    sources = diffuse.GetConnectedSources()[0]
    file = UsdShade.Shader(sources[0].source.GetPrim()).GetInput("file") if sources else None
    if file is None or not file or file.Get() is None:
        value = diffuse.Get()
        return np.tile(np.array(value if value is not None else (0.18, 0.18, 0.18), float), (count, 1))
    assert uv is not None, f"{material.GetPath()}: textured mesh has no st coordinates"
    image = _texture(file.Get(), cache)
    height, width = image.shape[:2]
    column = np.minimum((uv[:, 0] % 1.0 * width).astype(int), width - 1)
    row = np.minimum(((1.0 - uv[:, 1] % 1.0) * height).astype(int), height - 1)
    return srgb_to_linear(image[row, column])


def _mesh_albedo(prim: Usd.Prim, xforms: UsdGeom.XformCache, rng: np.random.Generator, density: float, cache: dict):
    """Return the linear albedo of points drawn uniformly over a mesh's surface, ``density`` per square metre."""
    mesh = UsdGeom.Mesh(prim)
    M_W_M = np.array(xforms.GetLocalToWorldTransform(prim))
    points_W = np.array(mesh.GetPointsAttr().Get(), float) @ M_W_M[:3, :3] + M_W_M[3, :3]
    counts = np.array(mesh.GetFaceVertexCountsAttr().Get())
    indices = np.array(mesh.GetFaceVertexIndicesAttr().Get())
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    corners, faces = [], []
    for face, (start, count) in enumerate(zip(starts, counts)):
        for k in range(1, count - 1):
            corners.append((start, start + k, start + k + 1))
            faces.append(face)
    corners, faces = np.array(corners), np.array(faces)
    triangles = points_W[indices[corners]]
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    areas = np.linalg.norm(normals, axis=1) / 2
    count = max(50, int(areas.sum() * density))
    drawn = rng.choice(len(areas), count, p=areas / areas.sum())
    r, u = np.sqrt(rng.random(count)), rng.random(count)
    weights = np.stack([1 - r, r * (1 - u), r * u], axis=1)

    uv = None
    primvar = UsdGeom.PrimvarsAPI(prim).GetPrimvar("st")
    if primvar and primvar.HasValue():
        values = np.array(primvar.ComputeFlattened())
        per_corner = primvar.GetInterpolation() == UsdGeom.Tokens.faceVarying
        corner_uv = values[corners] if per_corner else values[indices[corners]]
        uv = (corner_uv[drawn] * weights[:, :, None]).sum(axis=1)

    materials = [UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]]
    face_material = np.zeros(len(counts), int)
    for subset in UsdShade.MaterialBindingAPI(prim).GetMaterialBindSubsets():
        face_material[np.array(subset.GetIndicesAttr().Get(), int)] = len(materials)
        materials.append(UsdShade.MaterialBindingAPI(subset).ComputeBoundMaterial()[0])
    albedo = np.zeros((count, 3))
    for index, material in enumerate(materials):
        selected = face_material[faces[drawn]] == index
        if selected.any():
            subset_uv = uv[selected] if uv is not None else None
            albedo[selected] = _material_albedo(material, subset_uv, int(selected.sum()), cache)
    return albedo


def dominant_albedo(stage: Usd.Stage, root: str, radius: float, density: float = 4e5) -> tuple[np.ndarray, float]:
    """Return the linear color most of an object's surface is close to, and the share of the surface that is.

    Args:
        stage: Stage holding the object.
        root: Prim path of the object.
        radius: CIE76 distance within which surface points count as the same color.
        density: Surface samples per square metre.
    """
    rng, cache, xforms = np.random.default_rng(0), {}, UsdGeom.XformCache()
    samples = []
    for prim in Usd.PrimRange(stage.GetPrimAtPath(root), Usd.TraverseInstanceProxies()):
        imageable = UsdGeom.Imageable(prim)
        if not prim.IsA(UsdGeom.Mesh) or imageable.ComputeVisibility() == UsdGeom.Tokens.invisible:
            continue
        if imageable.ComputePurpose() in (UsdGeom.Tokens.default_, UsdGeom.Tokens.render):
            samples.append(_mesh_albedo(prim, xforms, rng, density, cache))
    assert samples, f"{root} has no visible mesh"
    samples = np.concatenate(samples)
    samples = samples[rng.choice(len(samples), min(len(samples), 3000), replace=False)]
    lab = linear_to_lab(samples)
    near = np.linalg.norm(lab[:, None] - lab[None], axis=2) < radius
    members = near[near.sum(axis=1).argmax()]
    return samples[members].mean(axis=0), float(members.mean())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--setting", default="grimo24_v1")
    parser.add_argument("--tasks", default="", help="Comma-separated task IDs; all 24 by default")
    parser.add_argument("--radius", type=float, default=12.0, help="CIE76 distance counted as the same color")
    args = parser.parse_args(argv)
    targets = load_setting(args.setting)["conditions"]["C"]["surface_color"]["tasks"]
    for task in [task for task in args.tasks.split(",") if task] or sorted(targets):
        path = scene_paths()[task]
        cfg = load_scene_config(str(path))
        assets = {asset.name: asset for asset in cfg.assets}
        with TemporaryDirectory() as directory:
            usd_paths = prepare_usd_assets(cfg, directory)
            for name, color in targets[task]["objects"].items():
                asset = assets[name]
                stage = Usd.Stage.Open(str(usd_paths[asset.parent_id or name]))
                root = str(stage.GetDefaultPrim().GetPath())
                if asset.parent_id is not None:
                    root = f"{root}/{asset.prim_path}"
                albedo, share = dominant_albedo(stage, root, args.radius)
                distance = np.linalg.norm(linear_to_lab(albedo) - linear_to_lab(hex_to_linear(color)))
                print(
                    json.dumps({
                        "task": task,
                        "object": name,
                        "measured": linear_to_hex(albedo),
                        "area_share": round(share, 2),
                        "setting": color,
                        "delta_e": round(float(distance), 1),
                    })
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
