# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Compare the lightweight policy FK against link transforms authored in the D01 USD."""

import hashlib
import numpy as np
from pathlib import Path
from scipy.spatial.transform import Rotation

from pxr import Usd, UsdGeom, UsdPhysics

from sharpa_d01.camera.config import camera_config
from sharpa_d01.config import asset_path
from sharpa_d01.interface.kinematics import PART_JOINTS, ROBOT_LINKS, UsdKinematics
from sharpa_d01.interface.local import _camera_mounts


def test_shipped_fk_matches_robot_and_camera_frames_at_zero_joints():
    config_dir = Path(__file__).parents[1]
    source = asset_path(config_dir / "assets/d01_robot.usdc")
    fk = UsdKinematics(_camera_mounts())
    with source.open("rb") as robot_file:
        assert fk.source_usd_sha256 == hashlib.file_digest(robot_file, "sha256").hexdigest()

    stage = Usd.Stage.Open(str(source))
    cache = UsdGeom.XformCache()
    expected = {}
    body_names = {*ROBOT_LINKS, "north"}
    for prim in stage.Traverse():
        if prim.GetName() in body_names and prim.HasAPI(UsdPhysics.RigidBodyAPI):
            T_W_L = np.asarray(cache.GetLocalToWorldTransform(prim)).T.copy()
            T_W_L[:3, 3] *= UsdGeom.GetStageMetersPerUnit(stage)
            expected[prim.GetName()] = T_W_L
    T_B_W = np.linalg.inv(expected.pop("north"))
    for name in expected:
        expected[name] = T_B_W @ expected[name]
    for group in ("head", "wrist"):
        calibration = camera_config(group)
        for side in ("left", "right"):
            mount = calibration[side]
            T_L_C = np.eye(4)
            T_L_C[:3, 3] = mount["translation_m"]
            T_L_C[:3, :3] = Rotation.from_quat(mount["quaternion_xyzw"]).as_matrix()
            parent = mount["parent_prim_path"].rsplit("/", 1)[1]
            expected[f"{group}_{side}"] = expected[parent] @ T_L_C
    actual = fk.link_poses({part: np.zeros(len(joints)) for part, joints in PART_JOINTS.items()})
    assert actual.keys() == expected.keys()
    for name, T_B_L in expected.items():
        np.testing.assert_allclose(actual[name].position_xyz, T_B_L[:3, 3], atol=2e-6, rtol=0, err_msg=name)
        R_B_L = Rotation.from_quat(actual[name].rotation_xyzw).as_matrix()
        np.testing.assert_allclose(R_B_L, T_B_L[:3, :3], atol=2e-6, rtol=0, err_msg=name)
