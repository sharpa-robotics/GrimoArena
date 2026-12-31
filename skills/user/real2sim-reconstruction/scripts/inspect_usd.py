# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Inspect authored USD physics at the default time without starting a simulator."""

import argparse
import json
import math
from collections import Counter

from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdShade


def _json_number(value):
    """Preserve unbounded joint limits and inertia sentinels in strict JSON."""
    return value if math.isfinite(value) else str(value)


def _authored_parameters(prim):
    """Read authored physics parameters in stage units with quaternions in wxyz order."""
    values = {}
    for attr in prim.GetAuthoredAttributes():
        name = attr.GetName()
        if not name.startswith(("physics:", "drive:", "newton:")):
            continue
        value = attr.Get()
        if isinstance(value, (Gf.Quatf, Gf.Quatd)):
            value = (value.GetReal(), *value.GetImaginary())
        if isinstance(value, (Gf.Vec3f, Gf.Vec3d, tuple)):
            values[name] = [_json_number(component) for component in value]
        elif isinstance(value, float):
            values[name] = _json_number(value)
        elif isinstance(value, (str, int)):
            values[name] = value
    return values


def _joint_info(prim, transforms, meters_per_unit, missing):
    """Measure the two anchors in the same frame, allowing either side to attach to the world."""
    joint = UsdPhysics.Joint(prim)
    info = {"type": prim.GetTypeName(), **_authored_parameters(prim)}
    anchors_W = []
    for side, relation, point in (
        ("body0", joint.GetBody0Rel(), joint.GetLocalPos0Attr()),
        ("body1", joint.GetBody1Rel(), joint.GetLocalPos1Attr()),
    ):
        targets = relation.GetForwardedTargets()
        info[side] = [str(path) for path in targets]
        if not targets:
            anchors_W.append(Gf.Vec3d(point.Get()))
            continue
        for path in targets:
            body = prim.GetStage().GetPrimAtPath(path)
            if not body:
                missing.append(f"{relation.GetPath()} -> {path}")
            elif len(targets) == 1:
                T_W_B = transforms.GetLocalToWorldTransform(body)
                anchors_W.append(T_W_B.Transform(Gf.Vec3d(point.Get())))
    if len(anchors_W) == 2:
        info["anchor_separation_m"] = _json_number((anchors_W[0] - anchors_W[1]).GetLength() * meters_per_unit)
    return info


def inspect_stage(stage, details=False):
    """Summarize enabled shapes by their nearest rigid body and list authored mechanisms.

    Args:
        stage: Composed USD stage to inspect.
        details: Include individual body and joint records in the result.

    Returns:
        JSON-compatible measurements before scene overrides and solver import.
    """
    meters_per_unit = UsdGeom.GetStageMetersPerUnit(stage)
    transforms = UsdGeom.XformCache()
    bodies = {}
    joints = {}
    missing = []
    materials = {}
    shapes = Counter()
    static_shapes = Counter()
    for prim in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()):
        path = str(prim.GetPath())
        if prim.HasAPI(UsdPhysics.RigidBodyAPI) and UsdPhysics.RigidBodyAPI(prim).GetRigidBodyEnabledAttr().Get():
            bodies[path] = {"shapes": Counter(), **_authored_parameters(prim)}
        if prim.IsA(UsdPhysics.Joint):
            joints[path] = _joint_info(prim, transforms, meters_per_unit, missing)
        if (
            not prim.HasAPI(UsdPhysics.CollisionAPI)
            or not UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()
        ):
            continue
        kind = prim.GetTypeName()
        if prim.HasAPI(UsdPhysics.MeshCollisionAPI):
            kind += "/" + UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get()
        shapes[kind] += 1
        owner = prim
        while owner and str(owner.GetPath()) not in bodies:
            owner = owner.GetParent()
        if owner:
            bodies[str(owner.GetPath())]["shapes"][kind] += 1
        else:
            static_shapes[kind] += 1
        material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial("physics")
        if material and material.GetPrim().HasAPI(UsdPhysics.MaterialAPI):
            key = str(material.GetPath())
            if key not in materials:
                materials[key] = _authored_parameters(material.GetPrim())
        else:
            key = "no_physics_material"
            materials.setdefault(key, {})
        materials[key]["shape_count"] = materials[key].get("shape_count", 0) + 1

    report = {
        "default_prim": str(stage.GetDefaultPrim().GetPath()),
        "up_axis": UsdGeom.GetStageUpAxis(stage),
        "meters_per_unit": meters_per_unit,
        "kilograms_per_unit": UsdPhysics.GetStageKilogramsPerUnit(stage),
        "enabled_shapes": shapes,
        "static_shapes": static_shapes,
        "rigid_body_count": len(bodies),
        "bodies_without_shapes": [path for path, body in bodies.items() if not body["shapes"]],
        "joint_types": Counter(joint["type"] for joint in joints.values()),
        "missing_joint_targets": missing,
        "contact_materials": materials,
    }
    if details:
        report.update(bodies=bodies, joints=joints)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("usd", help="Source USD, USDA, USDC or USDZ file")
    parser.add_argument("--details", action="store_true", help="Include each body, joint and anchor separation")
    args = parser.parse_args()
    result = inspect_stage(Usd.Stage.Open(args.usd), args.details)
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
