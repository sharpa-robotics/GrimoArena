# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Compute chassis-relative link poses using the D01 USD joint tree and SDK camera calibration."""

import json
import numpy as np
from dataclasses import dataclass
from pathlib import Path

from sharpa_d01.robot.joints import ARM_JOINTS, BODY_JOINTS, HAND_JOINTS

PART_JOINTS = {
    "torso": BODY_JOINTS,
    "left_arm": ARM_JOINTS[:7],
    "right_arm": ARM_JOINTS[7:],
    "left_hand": HAND_JOINTS[:22],
    "right_hand": HAND_JOINTS[22:],
}
ROBOT_LINKS = (
    "neck_link_3",
    "left_arm_link_7",
    "right_arm_link_7",
    "left_hand_mount",
    "right_hand_mount",
    *(f"{side}_{finger}_DP" for side in ("left", "right") for finger in ("thumb", "index", "middle", "ring", "pinky")),
)
CAMERAS = {
    "head_left": "stereo_left",
    "head_right": "stereo_right",
    "wrist_left": "wrist_left",
    "wrist_right": "wrist_right",
}


@dataclass(frozen=True)
class Pose:
    """Position in metres and active link-to-chassis rotation in xyzw order."""

    position_xyz: np.ndarray
    rotation_xyzw: np.ndarray


def read_skeleton(skeleton_path=None):
    """Read a D01 joint tree from the shipped export, another export, or a USD asset."""
    path = Path(skeleton_path) if skeleton_path else Path(__file__).with_name("d01_kinematics.json")
    if path.suffix == ".json":
        return json.loads(path.read_bytes())
    from .export_kinematics import skeleton_from_usd

    return skeleton_from_usd(path)


def _frame_matrix(frame):
    x, y, z, w = np.asarray(frame[3:]) / np.linalg.norm(frame[3:])
    T = np.eye(4)
    T[:3, :3] = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]
    T[:3, 3] = frame[:3]
    return T


def _matrix_quaternion(R):
    # Use the largest quaternion component as pivot, including near half turns.
    a, b, c = R[0]
    d, e, f = R[1]
    g, h, i = R[2]
    rows = np.array([
        [1 + a - e - i, b + d, c + g, h - f],
        [b + d, 1 - a + e - i, f + h, c - g],
        [c + g, f + h, 1 - a - e + i, d - b],
        [h - f, c - g, d - b, 1 + a + e + i],
    ])
    q = rows[rows.diagonal().argmax()]
    return q / np.linalg.norm(q)


class UsdKinematics:
    """Load a mesh-free joint tree once and evaluate the 15 links and four calibrated cameras."""

    def __init__(self, calibration, skeleton_path=None):
        tree = read_skeleton(skeleton_path)
        self.source_usd_sha256 = tree["source_usd_sha256"]
        self._names = ["north"]
        self._groups = []
        self._joints = tuple(name for group in PART_JOINTS.values() for name in group)
        pending = dict(tree["links"])
        while pending:
            layer = [(name, e) for name, e in pending.items() if e["parent"] in self._names]
            if not layer:
                raise ValueError("Disconnected or cyclic D01 joint tree")
            parents = [self._names.index(e["parent"]) for _, e in layer]
            axes, indices, parent_frames, child_frames = [], [], [], []
            for name, edge in layer:
                indices.append(self._joints.index(edge["joint"]) if edge["joint"] else len(self._joints))
                axes.append("XYZ".index(edge["axis"] or "X"))
                parent_frames.append(_frame_matrix(edge["parent_frame"]))
                child_frames.append(np.linalg.inv(_frame_matrix(edge["child_frame"])))
                self._names.append(name)
                del pending[name]
            self._groups.append((parents, np.array(axes), indices, np.array(parent_frames), np.array(child_frames)))
        self._links = {name: self._names.index(name) for name in ROBOT_LINKS}
        self._cameras = {}
        for name, field in CAMERAS.items():
            camera = getattr(calibration, field)
            if camera is None or not camera.extrinsics_valid:
                raise ValueError(f"Missing camera extrinsics for {name}")
            # The SDK's extrinsics map optical coordinates into the mounting link.
            T_L_C = np.eye(4)
            T_L_C[:3, :3] = np.asarray(camera.rotation_matrix).reshape(3, 3)
            T_L_C[:3, 3] = camera.translation
            if not np.isfinite(T_L_C).all():
                raise ValueError(f"Invalid camera extrinsics for {name}")
            parent = camera.base_link
            if parent not in self._names:
                raise ValueError(f"Unknown reference link {parent!r} for {name} camera calibration")
            self._cameras[name] = (self._names.index(parent), T_L_C)

    def link_poses(self, joints_by_part):
        """Return current poses relative to the chassis from the five SDK position arrays."""
        parts = []
        for part, names in PART_JOINTS.items():
            positions = np.asarray(joints_by_part[part], dtype=float)
            if positions.shape != (len(names),) or not np.isfinite(positions).all():
                raise ValueError(f"{part} must contain {len(names)} finite joint positions")
            parts.append(positions)
        angles = np.concatenate([*parts, [0.0]])  # Fixed palm mounts have angle zero.
        transforms = np.empty((len(self._names), 4, 4))
        transforms[0] = np.eye(4)
        start = 1
        for parents, axes, indices, T_P_J, T_J_C in self._groups:
            size = len(parents)
            rows = np.arange(size)
            u, v = (axes + 1) % 3, (axes + 2) % 3
            motion = np.tile(np.eye(4), (size, 1, 1))
            c, s = np.cos(angles[indices]), np.sin(angles[indices])
            motion[rows, u, u] = motion[rows, v, v] = c
            motion[rows, u, v], motion[rows, v, u] = -s, s
            transforms[start : start + size] = transforms[parents] @ T_P_J @ motion @ T_J_C
            start += size
        selected = {name: transforms[index] for name, index in self._links.items()}
        for name, (parent, T_L_C) in self._cameras.items():
            selected[name] = transforms[parent] @ T_L_C
        return {name: Pose(T[:3, 3].copy(), _matrix_quaternion(T[:3, :3])) for name, T in selected.items()}
