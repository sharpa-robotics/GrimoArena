# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Measured end-effector frames and bounded IK on the D01 USD articulation."""

import numpy as np
from scipy.optimize import least_squares, minimize_scalar
from scipy.spatial.transform import Rotation

from sharpa_d01.interface.kinematics import PART_JOINTS, Pose, _frame_matrix, read_skeleton

# HA1.2 W01 SDK reference frames in their corresponding USD links, in metres and xyzw.
# The USD folds the fixed head, torso and hand base frames into the rigid bodies.
_H = np.sqrt(0.5)
T_LINK_EEF = {
    "left_hand": _frame_matrix([0.055, 0, 0, _H, 0, _H, 0]),
    "right_hand": _frame_matrix([0.055, 0, 0, 0, _H, 0, _H]),
    "head": _frame_matrix([0.083, 0, 0, 0.5, 0.5, 0.5, 0.5]),
    "torso": _frame_matrix([0, 0, 0.0883, 0, 0, -_H, _H]),
}


class _JointChain:
    def __init__(self, links, start, end, joints, T_end_tip):
        edges = []
        for joint in reversed(joints):
            edge = links.get(end)
            if edge is None or edge["joint"] != joint or edge["axis"] not in ("X", "Y", "Z"):
                raise ValueError(f"Unsupported D01 joint chain at {end!r}, expected {joint!r}")
            edges.append(edge)
            end = edge["parent"]
        if end != start:
            raise ValueError(f"Unsupported D01 joint chain root {end!r}, expected {start!r}")
        edges.reverse()
        self.axes = np.eye(3)[["XYZ".index(edge["axis"]) for edge in edges]]
        # Fold the previous child-side joint frame into the next parent-side joint frame.
        frames = []
        T_prev_link = np.eye(4)
        for edge in edges:
            frames.append(T_prev_link @ _frame_matrix(edge["parent_frame"]))
            T_prev_link = np.linalg.inv(_frame_matrix(edge["child_frame"]))
        self.frames = np.stack(frames)
        self.T_last_tip = T_prev_link @ T_end_tip

    def joint_frames(self, angles):
        """Return each joint's moving frame in the chain's start frame."""
        rotations = Rotation.from_rotvec(self.axes * angles[:, None]).as_matrix()
        frames = self.frames.copy()
        frames[:, :3, :3] = self.frames[:, :3, :3] @ rotations
        for i in range(1, len(frames)):
            frames[i] = frames[i - 1] @ frames[i]
        return frames

    def transform(self, angles):
        return self.joint_frames(angles)[-1] @ self.T_last_tip


def _positions(positions, part):
    angles = np.asarray(positions.get(part), dtype=float)
    if angles.shape != (len(PART_JOINTS[part]),) or not np.isfinite(angles).all():
        raise ValueError(f"Invalid measured {part} positions")
    return angles


def _target_matrix(pose):
    xyz = np.asarray(pose.position_xyz, dtype=float)
    xyzw = np.asarray(pose.rotation_xyzw, dtype=float)
    if xyz.shape != (3,) or not np.isfinite(xyz).all():
        raise ValueError("EEF target must contain three finite coordinates")
    if xyzw.shape != (4,) or not np.isclose(xyzw @ xyzw, 1, atol=1e-3, rtol=0):
        raise ValueError("EEF target must contain a unit xyzw quaternion")
    return _frame_matrix([*xyz, *xyzw])


def _inverse_left_jacobian(rotvec):
    """Map a spatial angular velocity to the derivative of the rotation vector."""
    x, y, z = rotvec
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    theta = np.linalg.norm(rotvec)
    factor = (1 - 0.5 * theta / np.tan(0.5 * theta)) / theta**2 if theta > 1e-4 else 1 / 12
    return np.eye(3) - 0.5 * skew + factor * (skew @ skew)


def _solve_arm(arm, chain, target, bounds, seed, T_chassis_trunk=None):
    # A small joint-space term selects a solution near the measured posture at redundant DOFs.
    seed = np.clip(seed, *bounds)
    weight = 1e-4

    def residual(angles):
        T_trunk_hand = chain.transform(angles)
        orientation = Rotation.from_matrix(T_trunk_hand[:3, :3] @ target[:3, :3].T).as_rotvec()
        return np.r_[T_trunk_hand[:3, 3] - target[:3, 3], orientation, weight * (angles - seed)]

    def jacobian(angles):
        frames = chain.joint_frames(angles)
        T_trunk_hand = frames[-1] @ chain.T_last_tip
        axes = (frames[:, :3, :3] @ chain.axes[:, :, None])[:, :, 0]
        linear = np.cross(axes, T_trunk_hand[:3, 3] - frames[:, :3, 3]).T
        rotvec = Rotation.from_matrix(T_trunk_hand[:3, :3] @ target[:3, :3].T).as_rotvec()
        angular = _inverse_left_jacobian(rotvec) @ axes.T
        return np.vstack([linear, angular, weight * np.eye(len(angles))])

    if np.linalg.norm(residual(seed)[:6]) < 1e-9:
        return seed.tolist()
    starts = [seed]
    # The straight elbow has no first-order motion along the arm. Try a bent elbow
    # if the local solve stalls; both attempts use the same target, limits and measured-posture cost.
    elbow_flexion = np.clip(0.3, bounds[0, 3], bounds[1, 3])
    if seed[3] < elbow_flexion:
        bent = seed.copy()
        bent[3] = elbow_flexion
        starts.append(bent)
    for start in starts:
        result = least_squares(residual, start, jac=jacobian, bounds=bounds, max_nfev=80, gtol=1e-10)
        if T_chassis_trunk is None:
            accepted = np.linalg.norm(result.fun[:3]) <= 2e-4 and np.linalg.norm(result.fun[3:6]) <= 1e-3
        else:
            # The error is the norm of log(target * actual^-1) in the root frame.
            T_chassis_actual = T_chassis_trunk @ chain.transform(result.x)
            delta = T_chassis_trunk @ target @ np.linalg.inv(T_chassis_actual)
            w = Rotation.from_matrix(delta[:3, :3]).as_rotvec()
            v = _inverse_left_jacobian(w) @ delta[:3, 3]
            accepted = np.linalg.norm(np.r_[w, v]) < 5e-3
        if accepted:
            return result.x.tolist()
    raise ValueError(f"IK did not converge for {arm} within the USD joint limits")


class EefKinematics:
    """Evaluate chassis-relative W01 poses and solve dual-arm or whole-body targets."""

    def __init__(self, skeleton_path=None):
        tree = read_skeleton(skeleton_path)
        links = tree["links"]
        trunk = "lower_body_link_5"
        self._body = _JointChain(links, "north", trunk, PART_JOINTS["torso"][:5], np.eye(4))
        # The native IK head_link_1 frame coincides with neck_link_3 on the W01.
        self._head = _JointChain(links, trunk, "neck_link_3", PART_JOINTS["torso"][5:], np.eye(4))
        self._T_head_base_native = np.linalg.inv(T_LINK_EEF["head"])
        # Older FK exports have no torso limits and remain usable for FK and dual-arm IK.
        joint_limits = {edge["joint"]: edge.get("limits_rad") for edge in links.values()}
        self._torso_limits = [joint_limits[name] for name in PART_JOINTS["torso"]]
        self._arms = {}
        self._bounds = {}
        for side in ("left", "right"):
            part = f"{side}_arm"
            wrist = f"{part}_link_7"
            mount = links.get(f"{side}_hand_mount")
            if not mount or mount["parent"] != wrist or mount["joint"] is not None:
                raise ValueError(f"Unsupported D01 W01 hand mount for {side}")
            T_wrist_mount = _frame_matrix(mount["parent_frame"]) @ np.linalg.inv(_frame_matrix(mount["child_frame"]))
            if not np.allclose(
                T_wrist_mount,
                _frame_matrix([0.003, 0, 0, 0, 0, 0, 1]),
                rtol=0,
                atol=1e-5,
            ):
                raise ValueError(f"Unsupported D01 W01 hand mount for {side}")
            self._arms[part] = _JointChain(links, trunk, wrist, PART_JOINTS[part], T_LINK_EEF[f"{side}_hand"])
            limits = np.asarray([links[f"{part}_link_{i}"].get("limits_rad", []) for i in range(1, 8)])
            if limits.shape != (7, 2) or not np.isfinite(limits).all() or np.any(limits[:, 0] >= limits[:, 1]):
                raise ValueError(f"Missing or invalid USD joint limits for {part}")
            self._bounds[part] = limits.T

    def measured(self, positions):
        """Return the two hand_base frames, head_base and torso_base from measured SDK joint radians."""
        torso = _positions(positions, "torso")
        T_chassis_trunk = self._body.transform(torso[:5])
        transforms = {
            "torso": T_chassis_trunk @ T_LINK_EEF["torso"],
            "head": T_chassis_trunk @ self._head.transform(torso[5:]) @ T_LINK_EEF["head"],
        }
        for side in ("left", "right"):
            arm = f"{side}_arm"
            transforms[f"{side}_hand"] = T_chassis_trunk @ self._arms[arm].transform(_positions(positions, arm))
        return {
            name: Pose(T[:3, 3].copy(), Rotation.from_matrix(T[:3, :3]).as_quat()) for name, T in transforms.items()
        }

    def solve(self, positions, targets):
        """Return both SDK arm vectors for two chassis-relative W01 hand targets, or raise ValueError."""
        if set(targets) != {"left_hand", "right_hand"}:
            raise ValueError("Dual-arm IK requires exactly left_hand and right_hand targets")
        T_trunk_chassis = np.linalg.inv(self._body.transform(_positions(positions, "torso")[:5]))
        solutions = {}
        for side in ("left", "right"):
            arm = f"{side}_arm"
            target = T_trunk_chassis @ _target_matrix(targets[f"{side}_hand"])
            solutions[arm] = _solve_arm(
                arm,
                self._arms[arm],
                target,
                self._bounds[arm],
                _positions(positions, arm),
            )
        return solutions

    def _solve_torso(self, seed, T_chassis_head, R_chassis_torso):
        """Solve the head and torso orientations, then the coupled leg height, as on W01."""
        if any(limit is None for limit in self._torso_limits):
            raise ValueError("Missing USD joint limits for torso")
        limits = np.asarray(self._torso_limits, dtype=float)
        if limits.shape != (8, 2) or not np.isfinite(limits).all() or np.any(limits[:, 0] >= limits[:, 1]):
            raise ValueError("Invalid USD joint limits for torso")
        lower, upper = limits.T
        torso = np.clip(seed, lower, upper)

        def orientation_error(angles):
            q = np.r_[torso[:2], angles]
            T_chassis_trunk = self._body.transform(q[:5])
            R_actual_torso = T_chassis_trunk[:3, :3] @ T_LINK_EEF["torso"][:3, :3]
            T_actual_head = T_chassis_trunk @ self._head.transform(q[5:])
            head_error = Rotation.from_matrix(T_actual_head[:3, :3] @ T_chassis_head[:3, :3].T).as_rotvec()
            torso_error = Rotation.from_matrix(R_actual_torso @ R_chassis_torso.T).as_rotvec()
            return np.r_[head_error, 10 * torso_error]

        orient = least_squares(orientation_error, torso[2:], bounds=(lower[2:], upper[2:]), max_nfev=80)
        # The solution uses a weighted RMS with weights (1,1,1) for the head and (100,100,100) for the torso.
        tolerance = 5e-2 * np.sqrt(303)
        if np.linalg.norm(orient.fun) > tolerance:
            raise ValueError("IK did not converge for torso within the USD joint limits")
        torso[2:] = orient.x
        # LBJ1 = a, LBJ2 = -2a, LBJ3 = a + pitch_offset keeps the trunk pitch fixed.
        pitch_offset = torso[2] - torso[0]
        lo = max(lower[0], -0.5 * upper[1], lower[2] - pitch_offset)
        hi = min(upper[0], -0.5 * lower[1], upper[2] - pitch_offset)
        if lo > hi:
            raise ValueError("IK did not converge for torso within the USD joint limits")
        T_trunk_head = self._head.transform(torso[5:])
        target_z = np.clip(T_chassis_head[2, 3], 0.95, 1.51891363)

        def height_error(angle):
            body = np.array([angle, -2 * angle, angle + pitch_offset, *torso[3:5]])
            return abs((self._body.transform(body) @ T_trunk_head)[2, 3] - target_z)

        angle = np.clip(torso[0], lo, hi)
        if height_error(angle) > 1e-8 and hi > lo:
            # The upright pose has almost no first-order height derivative. Bracket the
            # best height over the feasible interval before refining, including its endpoints.
            grid = np.linspace(lo, hi, 65)
            i = int(np.argmin([height_error(a) for a in grid]))
            bracket = (grid[max(0, i - 1)], grid[min(64, i + 1)])
            refined = minimize_scalar(height_error, bounds=bracket, method="bounded", options={"xatol": 1e-8})
            angle = min((angle, grid[i], refined.x), key=height_error)
        torso[:3] = [angle, -2 * angle, angle + pitch_offset]
        if height_error(angle) > 1e-3 or np.linalg.norm(orientation_error(torso[2:])) > tolerance:
            raise ValueError("IK did not converge for torso within the USD joint limits")
        return torso

    def solve_whole_body(self, positions, targets):
        """Return torso and arm joint targets for the four chassis-relative W01 physical EEF poses."""
        if set(targets) != {"left_hand", "right_hand", "head", "torso"}:
            raise ValueError("Whole-body IK requires exactly left_hand, right_hand, head and torso targets")
        poses = {name: _target_matrix(pose) for name, pose in targets.items()}
        T_chassis_head = poses["head"] @ self._T_head_base_native
        torso = self._solve_torso(_positions(positions, "torso"), T_chassis_head, poses["torso"][:3, :3])
        T_chassis_trunk = self._body.transform(torso[:5])
        T_trunk_chassis = np.linalg.inv(T_chassis_trunk)
        solution = {"torso": torso.tolist()}
        for side in ("left", "right"):
            arm = f"{side}_arm"
            chain = self._arms[arm]
            target = T_trunk_chassis @ poses[f"{side}_hand"]
            # NormArmEndPos projects the wrist (AJ7) onto the sphere about the zero-angle AJ2.
            frames = chain.joint_frames(np.zeros(7))
            shoulder = frames[1, :3, 3]
            reach = np.linalg.norm(frames[-1, :3, 3] - shoulder)
            wrist = (target @ np.linalg.inv(chain.T_last_tip))[:3, 3]
            offset = wrist - shoulder
            distance = np.linalg.norm(offset)
            if distance > reach:
                target[:3, 3] += offset * (reach / distance - 1)
            bounds = self._bounds[arm].copy()
            bounds[1, 1] = min(bounds[1, 1], 0)
            bounds[0, 2] = max(bounds[0, 2], np.deg2rad(-100))
            bounds[0, 3] = max(bounds[0, 3], 0)
            bounds[1, 3] = min(bounds[1, 3], np.deg2rad(130))
            if np.any(bounds[0] >= bounds[1]):
                raise ValueError(f"No usable W01 IK joint range for {arm} within the USD joint limits")
            solution[arm] = _solve_arm(arm, chain, target, bounds, _positions(positions, arm), T_chassis_trunk)
        return solution
