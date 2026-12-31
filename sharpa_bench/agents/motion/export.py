# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Export the D01 kinematic tree and the upper-body cuRobo collision model from static robot assets."""

import argparse
import hashlib
import json
import math
import numpy as np
import xml.etree.ElementTree as ET
from pathlib import Path
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from pxr import Usd, UsdGeom, UsdPhysics

from sharpa_d01.robot.joints import ALL_JOINTS, MOTION_JOINTS


def export_urdf(usd_path: Path, output: Path):
    """Convert supported D01 joint frames and authored limits, rejecting ambiguous structures."""

    stage = Usd.Stage.Open(str(usd_path))
    assert stage is not None, "Cannot open USD"
    assert UsdGeom.GetStageMetersPerUnit(stage) == 1.0, "Expected meters"
    assert UsdGeom.GetStageUpAxis(stage) == "Z", "Expected Z-up"
    bodies = {p.GetPath(): p for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)}
    assert len({p.GetName() for p in bodies.values()}) == len(bodies), "Duplicate body names"
    model = ET.Element("robot", name="d01_kinematics")
    model.append(
        ET.Comment("Kinematics only: no collision, visual, inertia or controller tuning. Source manifest is adjacent.")
    )
    for p in bodies.values():
        scale = UsdGeom.Xformable(p).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).ExtractRotationMatrix()
        assert np.allclose(np.asarray(scale) @ np.asarray(scale).T, np.eye(3), atol=1e-5), "Scaled body frame"
        ET.SubElement(model, "link", name=p.GetName())
    parents = {}
    manifest = []
    movable = []
    names = set()
    for p in stage.Traverse():
        if not p.IsA(UsdPhysics.Joint):
            continue
        joint = UsdPhysics.Joint(p)
        assert joint.GetJointEnabledAttr().Get(), f"Disabled joint: {p.GetPath()}"
        assert not joint.GetExcludeFromArticulationAttr().Get(), "Excluded joint"
        parent = joint.GetBody0Rel().GetTargets()
        child = joint.GetBody1Rel().GetTargets()
        assert len(parent) == len(child) == 1, "World joints require explicit handling"
        parent, child = parent[0], child[0]
        assert parent in bodies and child in bodies and child not in parents, "Invalid joint tree"
        parents[child] = parent
        q_child = joint.GetLocalRot1Attr().Get()
        assert np.allclose(joint.GetLocalPos1Attr().Get(), 0, atol=1e-9), "Nonzero child anchor requires conversion"
        assert np.linalg.norm(q_child.GetImaginary()) < 1e-8, "Rotated child anchor requires conversion"
        assert abs(abs(q_child.GetReal()) - 1) < 1e-6, "Invalid child quaternion"
        name = p.GetName()
        if p.IsA(UsdPhysics.FixedJoint):
            name = bodies[child].GetName() + "_fixed"
            kind = "fixed"
        elif p.IsA(UsdPhysics.RevoluteJoint):
            kind = "revolute"
        elif p.IsA(UsdPhysics.PrismaticJoint):
            kind = "prismatic"
        else:
            raise ValueError(f"Unsupported joint type {p.GetTypeName()}")
        assert name not in names, "Duplicate joint names"
        names.add(name)
        lower = upper = None
        if kind != "fixed":
            movable.append(name)
            lower = p.GetAttribute("physics:lowerLimit").Get()
            upper = p.GetAttribute("physics:upperLimit").Get()
            if kind == "revolute" and lower == -math.inf and upper == math.inf:
                kind = "continuous"
            else:
                assert math.isfinite(lower) and math.isfinite(upper) and lower <= upper, "Unsupported limits"
                if kind == "revolute":
                    lower, upper = math.radians(lower), math.radians(upper)
        element = ET.SubElement(model, "joint", name=name, type=kind)
        ET.SubElement(element, "parent", link=bodies[parent].GetName())
        ET.SubElement(element, "child", link=bodies[child].GetName())
        t_P_J = list(joint.GetLocalPos0Attr().Get())
        quat = joint.GetLocalRot0Attr().Get()
        q_P_J = [*quat.GetImaginary(), quat.GetReal()]
        assert abs(np.linalg.norm(q_P_J) - 1) < 1e-5, "Invalid parent quaternion"
        rpy = Rotation.from_quat(q_P_J).as_euler("xyz")
        ET.SubElement(element, "origin", xyz=" ".join(map(str, t_P_J)), rpy=" ".join(map(str, rpy)))
        if kind != "fixed":
            axis = {"X": "1 0 0", "Y": "0 1 0", "Z": "0 0 1"}[p.GetAttribute("physics:axis").Get()]
            ET.SubElement(element, "axis", xyz=axis)
            if kind != "continuous":
                # Required URDF fields; deliberately not motor limits for this kinematic-only model.
                ET.SubElement(element, "limit", lower=str(lower), upper=str(upper), effort="0", velocity="0")
        manifest.append({"name": name, "usd_path": str(p.GetPath()), "type": kind})
    assert set(movable) == set(ALL_JOINTS), "D01 movable joint set differs"
    roots = set(bodies) - set(parents)
    assert len(roots) == 1 and len(parents) == len(bodies) - 1, "Not a single tree"
    root = roots.pop()
    for body in bodies:
        visited = set()
        while body in parents:
            assert body not in visited, "Joint cycle"
            visited.add(body)
            body = parents[body]
        assert body == root, "Disconnected joint tree"
    output.parent.mkdir(parents=True, exist_ok=True)
    assert not output.exists(), "Use a fresh output path"
    ET.indent(model)
    ET.ElementTree(model).write(output, encoding="utf-8", xml_declaration=True)
    metadata = {
        "source_usd_sha256": hashlib.sha256(usd_path.read_bytes()).hexdigest(),
        "urdf_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
        "root_link": bodies[root].GetName(),
        "links": len(bodies),
        "movable_joints": len(movable),
        "joints": manifest,
        "scope": "kinematics only; effort/velocity fields are zero placeholders, not actuator limits",
        "omitted": ["meshes", "collision", "mass", "inertia", "drives", "sensors"],
    }
    output.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    return metadata


def fit_convex_spheres(points):
    """Fit inscribed spheres to one authored convex collider in its link frame."""
    hull = ConvexHull(points)
    low, high = points.min(0), points.max(0)
    # Sample interior centres at <= 9 mm spacing. Hull normals have unit length,
    # so the closest supporting plane gives the largest safe radius at each centre.
    axes = [np.linspace(a, b, max(4, int(np.ceil((b - a) / 0.009))) + 1)[1:-1] for a, b in zip(low, high)]
    grid = np.stack(np.meshgrid(*axes), axis=-1).reshape(-1, 3)
    planes = hull.equations
    radii = -(grid @ planes[:, :3].T + planes[:, 3]).max(axis=1)
    inside = radii > 0
    if not inside.any():
        raise ValueError("No interior samples for D01 convex collider")
    grid, radii = grid[inside], radii[inside]
    # Prefer large spheres extending into uncovered volume. Bound the cost of
    # cuRobo self checks by distributing the sphere budget by surface area (m²).
    gap = np.full(len(grid), np.inf)
    for _ in range(min(48, max(4, int(np.ceil(hull.area / 0.005))))):
        if gap.max() <= 0.006:
            break
        i = np.argmax(np.minimum(gap + radii, 2 * radii))
        yield dict(center=grid[i].tolist(), radius=float(radii[i]))
        gap = np.minimum(gap, np.linalg.norm(grid - grid[i], axis=1) - radii[i])


def cover(points):
    # Inscribe a chain of overlapping spheres in the dominant-axis capsule.
    low, high = points.min(0), points.max(0)
    axis = int(np.argmax(high - low))
    radius = float(max(np.delete(high - low, axis)) * 0.5)
    assert radius > 0
    n = max(1, int(np.ceil((high - low)[axis] / radius)) - 1)
    center = (low + high) / 2
    for t in np.linspace(low[axis] + radius, high[axis] - radius, n) if n > 1 else [center[axis]]:
        center[axis] = t
        yield dict(center=center.tolist(), radius=radius)


def export(output_dir):
    root = Path(__file__).resolve().parents[3] / "sharpa_d01"
    usd = root / "assets/d01_robot.usdc"
    meta = export_urdf(usd, output_dir / "d01.urdf")
    s = Usd.Stage.Open(str(usd))
    cache = UsdGeom.XformCache()
    tree = ET.parse(output_dir / "d01.urdf").getroot()
    output = ET.Element("robot", name="d01_upper")
    names = {"north"}
    for item in meta["joints"]:
        j = tree.find("joint[@name='%s']" % item["name"])
        if item["name"] not in MOTION_JOINTS and j.get("type") != "fixed":
            continue
        if j.get("type") != "fixed":
            prim = s.GetPrimAtPath(item["usd_path"])
            velocity = float(prim.GetAttribute("physxJoint:maxJointVelocity").Get())
            assert velocity > 0 and j.get("type") == "revolute"
            effort = float(prim.GetAttribute("drive:angular:physics:maxForce").Get())
            assert 0 < effort < 1e6
            j.find("limit").set("effort", str(effort))
            j.find("limit").set("velocity", str(min(1.5, np.deg2rad(velocity))))
        names.add(j.find("child").get("link"))
        output.append(j)
    for name in sorted(names):
        output.insert(0, ET.Element("link", name=name))
    ET.indent(output)
    ET.ElementTree(output).write(output_dir / "upper.urdf", encoding="utf-8", xml_declaration=True)

    spheres = {}
    for p in s.Traverse():
        if not p.HasAPI(UsdPhysics.CollisionAPI) or not UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get():
            continue
        body = p
        while body and not body.HasAPI(UsdPhysics.RigidBodyAPI):
            body = body.GetParent()
        if not body or body.GetName() not in names:
            continue
        assert p.IsA(UsdGeom.Mesh)
        m = np.asarray(cache.GetLocalToWorldTransform(p) * cache.GetLocalToWorldTransform(body).GetInverse())
        points = np.asarray(UsdGeom.Mesh(p).GetPointsAttr().Get()) @ m[:3, :3] + m[3, :3]
        name = body.GetName()
        # Keep thin hand parts on the existing capsule fit. Fit each torso and
        # arm hull separately so empty space between colliders stays empty.
        if name.startswith(("lower_body_", "left_arm_link_", "right_arm_link_")):
            if UsdPhysics.MeshCollisionAPI(p).GetApproximationAttr().Get() != "convexHull":
                raise ValueError(f"Expected a convex D01 collider at {p.GetPath()}")
            group = fit_convex_spheres(points)
        else:
            group = cover(points)
        spheres.setdefault(name, []).extend(group)
    camera = json.loads((root / "camera" / "head_camera.json").read_text())["left"]
    assert camera["parent_prim_path"].endswith("/neck_link_3")
    data = dict(
        spheres=spheres,
        hand_order=[k[5:] for k in MOTION_JOINTS if k.startswith("left_") and not k.startswith("left_arm_")],
        translation=camera["translation_m"],
        xyzw=camera["quaternion_xyzw"],
        source=meta["source_usd_sha256"],
    )
    (output_dir / "robot.json").write_text(json.dumps(data, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    export(parser.parse_args().out)
