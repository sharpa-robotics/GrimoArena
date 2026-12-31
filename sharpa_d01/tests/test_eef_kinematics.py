# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Check the shipped USD articulation against reference poses and authored IK limits."""

import numpy as np
from scipy.spatial.transform import Rotation

import pytest
from pxr import Usd, UsdGeom, UsdPhysics

from sharpa_d01.config import asset_path
from sharpa_d01.interface.eef_kinematics import EefKinematics
from sharpa_d01.interface.kinematics import PART_JOINTS, Pose


def _posture():
    return {
        "torso": np.array([0.12, -0.2, 0.18, -0.07, 0.2, 0.15, -0.12, 0.09]),
        "left_arm": np.array([0.12, -0.28, 0.22, 0.6, -0.2, 0.15, 0.08]),
        "right_arm": np.array([0.24, -0.3, 0.14, 0.67, 0.32, -0.12, 0.2]),
    }


def test_measured_poses_match_w01_hardware_frames():
    # Evaluated from the URDF of the W01 robot at this posture,
    # relative to root_link, targeting {left_hand,right_hand,head,torso}_base_link.
    reference = {
        "left_hand": (
            [0.09258713, 0.29353725, 0.86751109],
            [0.69260809, -0.64408588, 0.22342732, -0.23564303],
        ),
        "right_hand": (
            [0.29064035, -0.24808706, 0.95015699],
            [0.31702178, 0.80637091, 0.19712594, 0.45869871],
        ),
        "head": (
            [-0.00832465, 0.03888339, 1.58541735],
            [-0.09253694, 0.08865456, 0.17451860, 0.97627893],
        ),
        "torso": (
            [-0.02497366, 0.00617595, 1.22007803],
            [-0.02978799, 0.05318812, 0.10138776, 0.99297745],
        ),
    }
    actual = EefKinematics().measured(_posture())
    assert actual.keys() == reference.keys()
    for name, (xyz, xyzw) in reference.items():
        np.testing.assert_allclose(actual[name].position_xyz, xyz, atol=1e-5, rtol=0)
        angular_error = Rotation.from_quat(actual[name].rotation_xyzw) * Rotation.from_quat(xyzw).inv()
        assert angular_error.magnitude() < 1.5e-4, name


def test_solve_both_arms_uses_active_usd_limits(tmp_path):
    source = asset_path()
    kin = EefKinematics(source)
    posture = _posture()
    target = kin.measured(posture)
    hands = {name: target[name] for name in ("left_hand", "right_hand")}
    seed = {**posture, "left_arm": np.zeros(7), "right_arm": np.zeros(7)}
    solution = kin.solve(seed, hands)
    assert solution.keys() == {"left_arm", "right_arm"}
    measured = kin.measured({**seed, **solution})
    for name, pose in hands.items():
        np.testing.assert_allclose(measured[name].position_xyz, pose.position_xyz, atol=2e-4, rtol=0)
        angular_error = Rotation.from_quat(measured[name].rotation_xyzw) * Rotation.from_quat(pose.rotation_xyzw).inv()
        assert angular_error.magnitude() < 1e-3

    # A staged asset can override the arm limits while retaining the standard W01 link frames.
    limited_path = tmp_path / "limited.usda"
    stage = Usd.Stage.CreateNew(str(limited_path))
    stage.GetRootLayer().subLayerPaths.append(str(source))
    UsdGeom.SetStageMetersPerUnit(stage, UsdGeom.GetStageMetersPerUnit(Usd.Stage.Open(str(source))))
    usd_joints = {p.GetName(): UsdPhysics.RevoluteJoint(p) for p in stage.Traverse() if p.IsA(UsdPhysics.RevoluteJoint)}
    for part, angles in solution.items():
        for name, angle in zip(PART_JOINTS[part], angles, strict=True):
            joint = usd_joints[name]
            assert np.deg2rad(joint.GetLowerLimitAttr().Get()) <= angle <= np.deg2rad(joint.GetUpperLimitAttr().Get())
            if part == "left_arm":
                joint.GetLowerLimitAttr().Set(-1)
                joint.GetUpperLimitAttr().Set(1)
    stage.GetRootLayer().Save()
    with pytest.raises(ValueError, match="IK did not converge for left_arm"):
        EefKinematics(limited_path).solve(seed, hands)


def test_straight_arms_lift_15mm_with_fixed_hand_orientations():
    kin = EefKinematics()
    initial = {part: np.zeros(len(PART_JOINTS[part])) for part in ("torso", "left_arm", "right_arm")}
    measured = kin.measured(initial)
    targets = {}
    for name in ("left_hand", "right_hand"):
        pose = measured[name]
        # The IK accepts quaternion squared norms within 1e-3 of unity.
        targets[name] = Pose(pose.position_xyz + [0, 0, 0.015], pose.rotation_xyzw * 1.00035)
    solution = kin.solve(initial, targets)
    achieved = kin.measured({**initial, **solution})
    for name, target in targets.items():
        assert np.linalg.norm(achieved[name].position_xyz - target.position_xyz) < 2e-4
        error = Rotation.from_quat(achieved[name].rotation_xyzw) * Rotation.from_quat(target.rotation_xyzw).inv()
        assert error.magnitude() < 1e-3


def test_holding_measured_pose_and_rejecting_invalid_or_unreachable_targets():
    kin = EefKinematics()
    posture = _posture()
    current = kin.measured(posture)
    targets = {name: current[name] for name in ("left_hand", "right_hand")}
    for name, angles in kin.solve(posture, targets).items():
        np.testing.assert_array_equal(angles, posture[name])
    with pytest.raises(ValueError, match="exactly left_hand and right_hand"):
        kin.solve(posture, {"head": current["head"]})
    with pytest.raises(ValueError, match="unit xyzw quaternion"):
        kin.solve(posture, {**targets, "left_hand": Pose(np.zeros(3), np.zeros(4))})
    far = Pose(np.array([10, 0, 0]), current["right_hand"].rotation_xyzw)
    with pytest.raises(ValueError, match="IK did not converge for right_arm"):
        kin.solve(posture, {**targets, "right_hand": far})


def test_whole_body_tracks_hands_head_height_and_both_orientations():
    kin = EefKinematics()
    goal = _posture()
    goal["torso"][:3] = [0.19, -0.38, 0.26]
    seed = {name: np.zeros_like(angles) for name, angles in goal.items()}
    poses = kin.measured(goal)
    solution = kin.solve_whole_body(seed, poses)
    assert solution.keys() == {"torso", "left_arm", "right_arm"}
    np.testing.assert_allclose(solution["torso"], goal["torso"], atol=1e-5)
    actual = kin.measured(solution)
    for name in poses:
        np.testing.assert_allclose(actual[name].position_xyz, poses[name].position_xyz, atol=2e-4)
        error = Rotation.from_quat(actual[name].rotation_xyzw) * Rotation.from_quat(poses[name].rotation_xyzw).inv()
        assert error.magnitude() < 1e-3
    shifted = dict(poses)
    for name, offset in (("head", [20, -10, 0]), ("torso", [3, 1, -5])):
        shifted[name] = Pose(poses[name].position_xyz + offset, poses[name].rotation_xyzw)
    for part, angles in kin.solve_whole_body(seed, shifted).items():
        np.testing.assert_allclose(angles, solution[part], atol=1e-7)


def test_whole_body_clamps_native_head_height_and_projects_wrist_reach():
    kin = EefKinematics()
    seed = {name: np.zeros_like(angles) for name, angles in _posture().items()}
    poses = kin.measured(seed)
    head = poses["head"]
    hand = poses["left_hand"]
    # World direction from AJ2 to AJ7 in the zero posture of HA1.2-W01.
    ray = np.array([0.0192, 0.02, -0.5345])
    targets = {
        **poses,
        "head": Pose(head.position_xyz + [0, 0, 5], head.rotation_xyzw),
        "left_hand": Pose(hand.position_xyz + ray, hand.rotation_xyzw),
    }
    actual = kin.measured(kin.solve_whole_body(seed, targets))
    # At zero head orientation, physical head_base_link is 83 mm above native head_link_1.
    assert abs(actual["head"].position_xyz[2] - 0.083 - 1.51891363) <= 1e-3
    np.testing.assert_allclose(actual["left_hand"].position_xyz, hand.position_xyz, atol=2e-4)
    with pytest.raises(ValueError, match="IK did not converge for torso"):
        kin.solve_whole_body(seed, {**poses, "head": Pose(head.position_xyz - [0, 0, 5], head.rotation_xyzw)})
    with pytest.raises(ValueError, match="Whole-body IK requires exactly"):
        kin.solve_whole_body(seed, {"head": head})


def test_whole_body_honors_torso_limits_from_the_active_usd(tmp_path):
    source = asset_path()
    limited = tmp_path / "limited_body.usda"
    stage = Usd.Stage.CreateNew(str(limited))
    stage.GetRootLayer().subLayerPaths.append(str(source))
    UsdGeom.SetStageMetersPerUnit(stage, UsdGeom.GetStageMetersPerUnit(Usd.Stage.Open(str(source))))
    knee = next(p for p in stage.Traverse() if p.GetName() == "lower_body_joint_2")
    UsdPhysics.RevoluteJoint(knee).GetLowerLimitAttr().Set(-1)
    stage.GetRootLayer().Save()
    seed = {name: np.zeros_like(angles) for name, angles in _posture().items()}
    kin = EefKinematics(limited)
    poses = kin.measured(seed)
    head = poses["head"]
    poses["head"] = Pose(head.position_xyz - [0, 0, 0.05], head.rotation_xyzw)
    with pytest.raises(ValueError, match="IK did not converge for torso"):
        kin.solve_whole_body(seed, poses)
    solution = EefKinematics().solve_whole_body(seed, poses)
    assert solution["torso"][1] < np.deg2rad(-1)


def test_whole_body_applies_w01_arm_limits_in_addition_to_usd_limits():
    kin = EefKinematics()
    seed = _posture()
    seed["torso"][1] = -2 * seed["torso"][0]
    # Positive AJ2 is inside the W01 USD range, but excluded by whole-body IK.
    seed["left_arm"][1] = 0.05
    poses = kin.measured(seed)
    solution = kin.solve_whole_body(seed, poses)
    assert solution["left_arm"][1] <= 0
    measured = kin.measured(solution)
    np.testing.assert_allclose(measured["left_hand"].position_xyz, poses["left_hand"].position_xyz, atol=2e-4)
