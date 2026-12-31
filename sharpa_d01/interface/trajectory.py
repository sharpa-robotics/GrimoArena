# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Plan and record D01 control targets without writing simulation state."""

import math
import numpy as np
from scipy.spatial.transform import Rotation

from .eef_kinematics import T_LINK_EEF, EefKinematics
from .kinematics import PART_JOINTS, Pose
from .messages import RobotAction

# Radians per second, with a stationary upper body during contact.
_SPEED = {"torso": 0.75, "arm": 2.15, "hand": 3.5}


def vector(parts):
    """Flatten the five motion groups in MOTION_JOINTS order."""
    return np.concatenate([parts[name] for name in PART_JOINTS])


def split_targets(row):
    """Decode one position target, requiring all 66 finite values."""
    row = np.asarray(row, dtype=float)
    if row.shape != (sum(map(len, PART_JOINTS.values())),) or not np.isfinite(row).all():
        raise ValueError("Expected a finite 66-axis target")
    parts = {}
    offset = 0
    for name, joints in PART_JOINTS.items():
        parts[name] = row[offset : offset + len(joints)]
        offset += len(joints)
    return parts


def interpolate(start, targets, seconds, dt):
    """Yield zero-end-velocity, zero-end-acceleration joint targets, stretching time to bound peak speed."""
    if not 0 < seconds <= 120 or not math.isfinite(dt) or dt <= 0:
        raise ValueError("Expected a positive duration up to 120 seconds and a positive control interval")
    deltas = {}
    for name, values in targets.items():
        if name not in PART_JOINTS:
            raise ValueError(f"Unknown motion group {name}")
        q = np.asarray(values, dtype=float)
        if q.shape != (len(PART_JOINTS[name]),) or not np.isfinite(q).all() or np.max(abs(q)) > 2 * np.pi:
            raise ValueError(f"Invalid {name} positions in radians")
        delta = q - start[name]
        deltas[name] = delta
        # Maximum derivative of the quintic blend is 15/8 at the midpoint.
        seconds = max(seconds, 1.875 * np.max(abs(delta)) / _SPEED[name.split("_")[-1]])
    count = math.ceil(seconds / dt)
    for i in range(1, count + 1):
        u = i / count
        blend = u**3 * (10 - 15 * u + 6 * u**2)
        parts = dict(start)
        for name, delta in deltas.items():
            parts[name] = start[name] + blend * delta
        yield parts


def _find_one(names, suffix):
    ids = [i for i, name in enumerate(names) if name.endswith("_" + suffix)]
    if len(ids) != 1:
        raise ValueError(f"Expected one match for {suffix!r}, found {len(ids)}")
    return ids[0]


class PhysicsAudit:
    """Read completed CPU solver samples. Stop immediately on external inputs outside D01.

    Args:
        native: MuJoCo solver running on the CPU.
        side: Hand whose index fingertip is tracked, left or right.
        target: Name parts of the slide joint to press.
        scene_actuators: Actuators authored in the scene's USD, such as door magnets. Their joints are part of the
            scene's own physics and are not external inputs.
    """

    def __init__(self, native, side, target=None, scene_actuators=()):
        if not native.use_mujoco_cpu:
            raise ValueError("Trajectory audits require the native MuJoCo CPU solver")
        self.m, self.d = native.mj_model, native.mj_data
        m = self.m
        self.root = _find_one([m.body(i).name for i in range(m.nbody)], "Robot_Geometry_north")
        self.scene_bodies = m.body_rootid != self.root
        if self.scene_bodies[self.root]:
            raise ValueError("Could not identify the D01 root")
        self.scene_dofs = self.scene_bodies[m.dof_bodyid]
        if scene_actuators:
            driven_dofs = np.concatenate([actuator.indices.numpy() for actuator in scene_actuators])
            self.scene_dofs &= ~np.isin(native.mjc_dof_to_newton_dof.numpy()[0], driven_dofs)
        self.tip = _find_one([m.body(i).name for i in range(m.nbody)], side + "_index_DP")
        self.joint = None
        if target:
            self.joint = _find_one([m.joint(i).name for i in range(m.njnt)], "_".join(target))
            self.body = m.jnt_bodyid[self.joint]
            from mujoco import mjtJoint

            if not self.scene_bodies[self.body] or m.jnt_type[self.joint] != mjtJoint.mjJNT_SLIDE:
                raise ValueError("Press requires a scene slide joint")
            if not m.jnt_limited[self.joint]:
                raise ValueError("Press requires finite slide limits")
            self.geoms = np.flatnonzero((m.geom_bodyid == self.body) & ((m.geom_contype | m.geom_conaffinity) != 0))

    def check_inputs(self):
        """Audit body wrenches and generalized forces including free and articulated object DOFs."""
        for values in (self.d.xfrc_applied[self.scene_bodies], self.d.qfrc_applied[self.scene_dofs]):
            if np.any(values != 0):
                raise RuntimeError("External force on a non-robot body or DOF, rejecting trajectory")

    def surface_W(self):
        """Get the slide axis point projected onto the top of the moving collider."""
        m, d = self.m, self.d
        if d.xaxis[self.joint, 2] > -0.97 or not len(self.geoms):
            raise ValueError("Expected a downward plunger with a collision surface")
        top_W = d.xpos[self.body].copy()
        heights = []
        for geom in self.geoms:
            R_W_G = d.geom_xmat[geom].reshape(3, 3)
            center_G, extents_G = m.geom_aabb[geom].reshape(2, 3)
            center_W = d.geom_xpos[geom] + R_W_G @ center_G
            heights.append(center_W[2] + abs(R_W_G[2]) @ extents_G)
        top_W[2] = max(heights)
        return top_W

    def contact(self):
        """Read active index to target contacts and slide position in metres."""
        if self.joint is None:
            return False, 0.0
        m, d = self.m, self.d
        bodies = m.geom_bodyid[d.contact.geom[d.contact.efc_address >= 0]]
        contact = np.any((bodies[:, 0] == self.tip) & (bodies[:, 1] == self.body))
        contact |= np.any((bodies[:, 1] == self.tip) & (bodies[:, 0] == self.body))
        return bool(contact), float(d.qpos[m.jnt_qposadr[self.joint]])

    def chassis(self):
        """Return the measured chassis pose in world coordinates."""
        return self.d.xpos[self.root].copy(), self.d.xmat[self.root].reshape(3, 3).copy()


class Rollout:
    """Generate or replay robot commands, measuring results at each control boundary."""

    def __init__(self, agent, side, target=None):
        self.agent, self.side = agent, side
        self.arm, self.hand = side + "_arm", side + "_hand"
        self.kin = EefKinematics()
        self.dt = agent.step_dt
        backend = agent.base.sim.backend_manager.backend
        self.audit = PhysicsAudit(backend.solver_ops.native, side, target, backend.model.actuators)
        self.actual = agent.get_state(include_fk=False).positions
        self.q = split_targets(vector(self.actual))
        self.arm_offset = np.zeros(len(PART_JOINTS[self.arm]))
        self.commands, self.measured, self.contacts, self.travel, self.tips_W = [], [], [], [], []
        self.stages = []

    def step(self, targets, stage):
        self.actual = self.agent.step(RobotAction(**targets)).positions
        self.audit.check_inputs()
        self.q = targets
        measured = vector(self.actual)
        contact, travel = self.audit.contact()
        tip_W = self.audit.d.xpos[self.audit.tip].copy()
        if not np.isfinite(measured).all() or not np.isfinite(tip_W).all() or not math.isfinite(travel):
            raise RuntimeError("Non-finite simulation feedback")
        self.commands.append(vector(self.q))
        self.measured.append(measured)
        self.contacts.append(contact)
        self.travel.append(travel)
        self.tips_W.append(tip_W)
        self.stages.append(stage)

    def move(self, stage, seconds, **targets):
        for q in interpolate(self.q, targets, seconds, self.dt):
            self.step(q, stage)

    def update_arm_offset(self):
        """Store how far the resting, unloaded arm sags from its targets. Later solutions add this offset."""
        self.arm_offset = self.q[self.arm] - self.actual[self.arm]

    def solve(self, T_B_E, *, seed=None, torso=None):
        """Get arm targets that bring the hand to a chassis-relative W01 pose, opposite arm and torso held."""
        parts = dict(self.q)
        if seed is not None:
            parts[self.arm] = seed
        parts["torso"] = self.actual["torso"] if torso is None else torso
        poses = self.kin.measured(parts)
        hands = {name: poses[name] for name in ("left_hand", "right_hand")}
        hands[self.hand] = T_B_E
        return self.kin.solve(parts, hands)[self.arm] + self.arm_offset

    def press(self, repeats, rng):
        """Use the measured slide and arm feedback to plan an index-finger press and release."""
        top_W = self.audit.surface_W()
        lo, hi = self.audit.m.jnt_range[self.audit.joint]
        if self.travel[-1] > lo + 0.15 * (hi - lo):
            raise ValueError("The slide must start in its released position")
        # Allow for flexion in the loaded index. Leave margin before the mechanical stop.
        depth = 0.85 * (hi - self.travel[-1]) + 0.0065
        _, R_W_B = self.audit.chassis()
        sign = 1 if self.side == "right" else -1
        torso = np.deg2rad([28, -52, 45, 0, 0, -10 * sign, 0, 18])
        index = np.deg2rad([46, 0, 25, 0, 19, 10, 0, 14, 8, 53, 0, 66, 39, 55, 0, 69, 39, 3, 57, 0, 71, 39])
        seed = np.deg2rad([42, -22, 18, 82, 57, 32, -12])
        R_B_M = Rotation.from_euler("ZYX", [0, 24, 0 if sign == 1 else 180], degrees=True).as_matrix()
        R_W_M = R_W_B @ R_B_M
        # D01 pointing posture, from the finger pad to the mount. The USD wrist is 3 mm behind it.
        t_W_M = top_W + R_W_B @ [-0.207, -sign * 0.028, 0.1334]
        hover_B = np.array([-0.085, -sign * rng.uniform(0.019, 0.032), rng.uniform(0.065, 0.08)])
        tempo = rng.uniform(0.94, 1.09)

        def arm_at(delta_B, **kwargs):
            t_W_B, R_W_B_now = self.audit.chassis()
            T_B_L = np.eye(4)
            T_B_L[:3, :3] = R_W_B_now.T @ R_W_M
            T_B_L[:3, 3] = R_W_B_now.T @ (t_W_M + R_W_B @ delta_B - t_W_B - 0.003 * R_W_M[:, 0])
            T_B_E = T_B_L @ T_LINK_EEF[self.hand]
            return self.solve(Pose(T_B_E[:3, 3], Rotation.from_matrix(T_B_E[:3, :3]).as_quat()), **kwargs)

        self.update_arm_offset()
        above = arm_at(hover_B, seed=seed, torso=torso)
        self.move("approach", 2.2 * tempo, torso=torso, **{self.arm: above, self.hand: index})
        self.move("settle", 0.3)
        self.update_arm_offset()
        self.move("align", 0.72 * tempo, **{self.arm: arm_at([0, 0, 0.012])})
        self.move("hold", 0.25)
        self.update_arm_offset()
        for _ in range(repeats):
            self.move("press", 0.49 * tempo, **{self.arm: arm_at([-0.01, 0, -depth])})
            self.move("dwell", 0.28)
            self.move("release", 0.39 * tempo, **{self.arm: arm_at([0, 0, 0.012])})
            self.move("rebound", 0.28)
        self.move("withdraw", 0.72 * tempo, **{self.arm: arm_at(hover_B)})
        self.move("rest", 0.25)

    def reach(self, delta_B, seconds):
        """Move the selected hand relative to its measured W01 pose in chassis axes."""
        pose = self.kin.measured(self.actual)[self.hand]
        target = Pose(pose.position_xyz + delta_B, pose.rotation_xyzw)
        for stage, duration in (("reach", seconds), ("correct", 0.3)):
            self.update_arm_offset()
            self.move(stage, duration, **{self.arm: self.solve(target)})
            self.move("rest", 0.4)
        return target.position_xyz

    def follow(self, waypoints):
        """Move through wrist poses or partial joint groups, retaining unspecified targets."""
        for i, waypoint in enumerate(waypoints):
            parts = dict(waypoint.get("positions", {}))
            if "eef_B" in waypoint:
                if self.arm in parts or "torso" in parts:
                    raise ValueError("Use a separate torso or arm waypoint before eef_B")
                pose = np.asarray(waypoint["eef_B"], dtype=float)
                if (
                    pose.shape != (7,)
                    or not np.isfinite(pose).all()
                    or not np.isclose(np.linalg.norm(pose[3:]), 1, atol=1e-4)
                ):
                    raise ValueError("eef_B requires xyz metres and a unit xyzw quaternion")
                self.update_arm_offset()
                parts[self.arm] = self.solve(Pose(pose[:3], pose[3:]))
            self.move(f"waypoint_{i}", waypoint["seconds"], **parts)


def count_presses(travel, contacts, limits, dt):
    """Require sustained fingertip contact under load and a distinct free rebound for every press."""
    lo, hi = limits
    if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
        raise ValueError("Expected finite slide limits")
    down = lo + 0.68 * (hi - lo)
    up = lo + 0.15 * (hi - lo)
    cycles = held = 0
    pressed = False
    for value, contact in zip(travel, contacts, strict=True):
        valid = (value <= up and not contact) if pressed else (value >= down and contact)
        held = held + 1 if valid else 0
        if held * dt >= 0.1:
            if pressed:
                cycles += 1
            pressed = not pressed
            held = 0
    return cycles
