# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Read the selected USD's physical joint frames and full inertias once at initialization."""

import ctypes
import math
import numpy as np
from pathlib import Path

from sharpa_d01.control.native_sdk.bindings import ABI, Model
from sharpa_d01.robot.joints import MOTION_JOINTS


def read_model(usd_path: str | Path, gravity=(0.0, 0.0, -9.81)) -> Model:
    """Export SI rigid-body data, excluding the hand subtrees from arm payload aggregation.

    Args:
        usd_path: Actual robot asset used to spawn the articulation.
        gravity: Simulation gravity expressed in world frame W, in m/s².
    Returns:
        Host ABI model with joint-frame transforms, physical limits and fixed hand load frames.
    """
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.Open(str(usd_path))
    length = UsdGeom.GetStageMetersPerUnit(stage)
    mass_unit = UsdPhysics.GetStageKilogramsPerUnit(stage)

    def transform(position, quaternion):
        rotation = np.array(Gf.Matrix3d(quaternion.GetNormalized()), dtype=np.float64).T
        result = np.eye(4)
        result[:3, :3] = rotation
        result[:3, 3] = np.array(position) * length
        return result

    joints = {}
    incoming = {}
    for prim in stage.Traverse():
        if not prim.IsA(UsdPhysics.Joint):
            continue
        joint = UsdPhysics.Joint(prim)
        body0 = joint.GetBody0Rel().GetTargets()
        body1 = joint.GetBody1Rel().GetTargets()
        assert len(body0) == len(body1) == 1, f"Unsupported world-attached joint: {prim.GetPath()}"
        T_B0_J = transform(joint.GetLocalPos0Attr().Get(), joint.GetLocalRot0Attr().Get())
        T_B1_J = transform(joint.GetLocalPos1Attr().Get(), joint.GetLocalRot1Attr().Get())
        record = (prim, str(body0[0]), str(body1[0]), T_B0_J, np.linalg.inv(T_B1_J))
        joints[prim.GetName()] = record
        assert str(body1[0]) not in incoming, "Closed USD joint loops require an explicit model exporter"
        incoming[str(body1[0])] = record
    missing = set(MOTION_JOINTS) - joints.keys()
    assert not missing, f"USD missing control joints: {sorted(missing)}"
    child_indices = {joints[name][2]: i for i, name in enumerate(MOTION_JOINTS)}
    root_body = joints[MOTION_JOINTS[0]][1]
    model = Model(size=ctypes.sizeof(Model), abi=ABI)
    model.gravity_W[:] = gravity
    for i, name in enumerate(MOTION_JOINTS):
        prim, body0, body1, T_B0_J, T_J_C = joints[name]
        assert prim.IsA(UsdPhysics.RevoluteJoint), f"Expected revolute {name}"
        parent = body0
        T_P_B0 = np.eye(4)
        while parent not in child_indices and parent != root_body:
            assert parent in incoming, f"No physical path from {name} to root body"
            fixed, ancestor, _, T_A_J, T_J_B = incoming[parent]
            assert fixed.IsA(UsdPhysics.FixedJoint), f"Unmodeled moving ancestor of {name}: {fixed.GetPath()}"
            T_P_B0 = T_A_J @ T_J_B @ T_P_B0
            parent = ancestor
        link = model.links[i]
        link.parent = child_indices.get(parent, -1)
        assert link.parent < i, f"Joint order is not topological: {name}"
        link.T_P_J[:] = (T_P_B0 @ T_B0_J).ravel()
        link.T_J_C[:] = T_J_C.ravel()
        axis = UsdPhysics.RevoluteJoint(prim).GetAxisAttr().Get()
        link.axis_J[:] = [float(v == axis) for v in ("X", "Y", "Z")]
        lower = UsdPhysics.RevoluteJoint(prim).GetLowerLimitAttr().Get()
        upper = UsdPhysics.RevoluteJoint(prim).GetUpperLimitAttr().Get()
        assert math.isfinite(lower) and math.isfinite(upper) and lower <= upper, f"Invalid physical limits: {name}"
        link.lower, link.upper = math.radians(lower), math.radians(upper)
        body = stage.GetPrimAtPath(body1)
        assert body.HasAPI(UsdPhysics.MassAPI), f"Authored physical mass required: {body1}"
        inertia = UsdPhysics.MassAPI(body)
        link.mass = inertia.GetMassAttr().Get() * mass_unit
        link.com_C[:] = np.array(inertia.GetCenterOfMassAttr().Get()) * length
        diagonal = np.array(inertia.GetDiagonalInertiaAttr().Get()) * mass_unit * length**2
        R_C_I = transform((0, 0, 0), inertia.GetPrincipalAxesAttr().Get())[:3, :3]
        link.inertia_C[:] = (R_C_I @ np.diag(diagonal) @ R_C_I.T).ravel()
        assert link.mass >= 0 and np.isfinite(link.inertia_C).all() and np.all(diagonal >= 0), name
    for side, prefix in enumerate(("left", "right")):
        # The USD mount defines the payload frame. Its entire subtree is replaced by
        # Platform's fixed load, so no USD hand mass is added to the final arm link.
        arm_body = joints[f"{prefix}_arm_joint_7"][2]
        mounts = [
            record for record in incoming.values() if record[1] == arm_body and record[0].IsA(UsdPhysics.FixedJoint)
        ]
        assert len(mounts) == 1, f"Expected one fixed hand mount for {prefix} arm"
        model.T_C_tool[side][:] = (mounts[0][3] @ mounts[0][4]).ravel()
    return model
