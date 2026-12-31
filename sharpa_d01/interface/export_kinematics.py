# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Export the motion joint tree of the D01 USD as small client-side FK data."""

import argparse
import hashlib
import json
import math
from pathlib import Path

from sharpa_d01.robot.joints import ARM_JOINTS, BODY_JOINTS, MOTION_JOINTS


def skeleton_from_usd(path: Path):
    """Read the joint frames for the upper body and the two fixed palm mounts."""
    from pxr import Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.Open(str(path))
    scale = UsdGeom.GetStageMetersPerUnit(stage)
    edges = {}
    for prim in stage.Traverse():
        if not prim.IsA(UsdPhysics.Joint):
            continue
        joint = UsdPhysics.Joint(prim)
        child = joint.GetBody1Rel().GetTargets()[0].name
        name = prim.GetName()
        if name not in MOTION_JOINTS and child not in ("left_hand_mount", "right_hand_mount"):
            continue
        parent = joint.GetBody0Rel().GetTargets()[0].name
        axis = None
        if prim.IsA(UsdPhysics.RevoluteJoint):
            axis = UsdPhysics.RevoluteJoint(prim).GetAxisAttr().Get()
        else:
            assert prim.IsA(UsdPhysics.FixedJoint), name

        def frame(pos, rot):
            quaternion = rot.Get().GetNormalized()
            return [*(value * scale for value in pos.Get()), *quaternion.GetImaginary(), quaternion.GetReal()]

        assert child not in edges, child
        edges[child] = {
            "parent": parent,
            "joint": name if axis else None,
            "axis": axis,
            "parent_frame": frame(joint.GetLocalPos0Attr(), joint.GetLocalRot0Attr()),
            "child_frame": frame(joint.GetLocalPos1Attr(), joint.GetLocalRot1Attr()),
        }
        if name in BODY_JOINTS or name in ARM_JOINTS:
            revolute = UsdPhysics.RevoluteJoint(prim)
            edges[child]["limits_rad"] = [
                math.radians(revolute.GetLowerLimitAttr().Get()),
                math.radians(revolute.GetUpperLimitAttr().Get()),
            ]
    assert {edge["joint"] for edge in edges.values()} == {*MOTION_JOINTS, None}
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return {"source_usd_sha256": digest.hexdigest(), "links": edges}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("usd", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(skeleton_from_usd(args.usd), sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    main()
