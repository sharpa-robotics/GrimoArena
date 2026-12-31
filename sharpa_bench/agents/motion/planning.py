# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""D01 cuRobo bridge. Accepts public sensing only. No simulator imports."""

import json
import numpy as np
import os
from functools import lru_cache
from pathlib import Path
from scipy.spatial.transform import Rotation
from xml.etree import ElementTree

HERE = Path(os.environ["ARENA_CUROBO_HOME"]).resolve(strict=True)
ROBOT = json.loads((HERE / "robot.json").read_text())
JOINTS = ElementTree.parse(HERE / "upper.urdf").getroot().findall("joint")
ARMS = ("left", "right")
DT = 1 / 30


def transform(position, rotation):
    m = np.eye(4)
    m[:3, :3] = rotation
    m[:3, 3] = position
    return m


def numbers(node, key):
    return np.fromstring(node.get(key), sep=" ")


def frames(q):
    local, absolute = {}, {"north": np.eye(4)}
    pending = JOINTS.copy()
    while pending:
        before = len(pending)
        for j in pending.copy():
            parent = j.find("parent").get("link")
            if parent not in absolute:
                continue
            link = j.find("child").get("link")
            origin = j.find("origin")
            m = transform(
                numbers(origin, "xyz"),
                Rotation.from_euler("xyz", numbers(origin, "rpy")).as_matrix(),
            )
            if j.get("type") == "revolute":
                axis = numbers(j.find("axis"), "xyz")
                m[:3, :3] = m[:3, :3] @ Rotation.from_rotvec(q[j.get("name")] * axis).as_matrix()
            local[link] = m
            absolute[link] = absolute[parent] @ m
            pending.remove(j)
        if len(pending) == before:
            raise RuntimeError("Disconnected D01 URDF")
    return local, absolute


def arm_names(side):
    return [f"{side}_arm_joint_{i}" for i in range(1, 8)]


class Planner:
    def __init__(self, side):
        from curobo.motion_planner import MotionPlanner, MotionPlannerCfg
        from curobo.types import DeviceCfg

        self.device = DeviceCfg()
        self.tip = side + "_hand_mount"
        self.active = arm_names(side)
        self.locked = {
            j.get("name"): j.find("child").get("link")
            for j in JOINTS
            if j.get("type") == "revolute" and j.get("name") not in self.active
        }
        self.names = self.active + list(self.locked)
        spheres = ROBOT["spheres"]

        def index(link):
            if link.startswith(side + "_arm_link_"):
                return int(link[-1])
            if link.startswith(side + "_"):
                return 8
            return 0

        def skip(a, b):
            i, j = sorted((index(a), index(b)))
            if i == 0:
                return j == 0 or (j <= 2 and "lower_body_link_5" in (a, b))
            return j - i <= 1 or (j == 8 and i == 6) or (i == 5 and j == 7)

        ignores = {a: [b for b in spheres if a != b and skip(a, b)] for a in spheres}
        names = self.names
        kin = dict(
            format_version=2.0,
            urdf_path=str(HERE / "upper.urdf"),
            asset_root_path=str(HERE),
            base_link="north",
            tool_frames=[self.tip],
            collision_link_names=list(spheres),
            collision_spheres=spheres,
            collision_sphere_buffer=0.0,
            self_collision_ignore=ignores,
            self_collision_buffer={key: 0.0 for key in spheres},
            lock_joints=dict.fromkeys(self.locked, 0.0),
            use_global_cumul=True,
            cspace=dict(
                joint_names=names,
                default_joint_position=[0.0] * len(names),
                null_space_weight=[1.0] * len(names),
                cspace_distance_weight=[1.0] * len(names),
                max_acceleration=3.0,
                max_jerk=60.0,
                velocity_scale=1.0,
                acceleration_scale=1.0,
                jerk_scale=1.0,
                position_limit_clip=0.001,
            ),
        )
        cfg = MotionPlannerCfg.create(
            robot={"kinematics": kin},
            device_cfg=self.device,
            collision_cache={"mesh": 1, "cuboid": 1},
            num_trajopt_seeds=4,
            position_tolerance=0.003,
            orientation_tolerance=0.03,
            use_cuda_graph=True,
            self_collision_check=True,
        )
        cfg.trajopt_solver_config.interpolation_dt = DT
        self.engine = MotionPlanner(cfg)
        if list(self.engine.joint_names) != self.active:
            raise RuntimeError("Unexpected arm order")

    def bind(self, q):
        import torch

        from curobo.types import JointState

        local, base = frames(q)
        g = self.engine.kinematics.config.kinematics_config
        links = list(self.locked.values())
        indices = torch.tensor([g.link_name_to_idx_map[n] for n in links], device=self.device.device)
        g.fixed_transforms.index_copy_(0, indices, self.device.to_device(np.stack([local[n][:3] for n in links])))
        if g.lock_jointstate is not None:
            g.lock_jointstate.position.copy_(self.device.to_device([q[k] for k in g.lock_jointstate.joint_names]))
        js = JointState.from_position(
            self.device.to_device([[q[k] for k in self.active]]),
            joint_names=self.active,
        )
        pose = self.engine.compute_kinematics(js).tool_poses.get_link_pose(self.tip)
        xyz = pose.position.detach().cpu().numpy().reshape(3)
        quat = pose.quaternion.detach().cpu().numpy().reshape(4)
        if not np.allclose(
            transform(xyz, Rotation.from_quat(np.roll(quat, -1)).as_matrix()),
            base[self.tip],
            atol=1e-5,
        ):
            raise RuntimeError("cuRobo and D01 FK disagree")
        return js, xyz.tolist(), quat.tolist()

    def goal(self, xyz, quat):
        from curobo.types import GoalToolPose

        return GoalToolPose(
            tool_frames=[self.tip],
            position=self.device.to_device(xyz).reshape(1, 1, 1, 1, 3),
            quaternion=self.device.to_device(quat).reshape(1, 1, 1, 1, 4),
        )

    def world(self, points):
        import torch

        from curobo.scene import Mesh, Scene
        from scene import surface_mesh

        torch.cuda.synchronize()
        self.engine.clear_scene_cache()
        self.engine.scene_collision_checker.data.meshes.wp_cache.clear()
        self.engine.reset_seed()
        if points is not None:
            vertices, faces = surface_mesh(points)
            mesh = Mesh(
                name="visible",
                vertices=vertices,
                faces=faces,
                pose=[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            )
            self.engine.update_world(Scene(mesh=[mesh]))

    def feasible(self, path):
        graph = self.engine.graph_planner
        buf = graph._max_act_buffer
        original = buf.clone()
        try:
            for offset in range(0, len(path), len(buf)):
                samples = self.device.to_device(path[offset : offset + len(buf)])
                buf[: len(samples)] = samples.unsqueeze(1)
                metrics = graph.feasibility_rollout.compute_metrics_from_action(buf)
                costs = metrics.costs_and_constraints.constraints
                for key, val in zip(costs.names, costs.values):
                    a = val[: len(samples)].detach().cpu().numpy()
                    if (a > 0).any() or not np.isfinite(a).all():
                        return str(key)
        finally:
            buf.copy_(original)
        return None


def vector(x, n):
    a = np.asarray(x)
    if a.shape != (n,) or a.dtype.kind not in "iuf" or not np.isfinite(a).all():
        raise ValueError("bad vector")
    return a.astype(float)


def state_joints(state):
    q = {}
    torso = [f"lower_body_joint_{i}" for i in range(1, 6)] + [f"neck_joint_{i}" for i in range(1, 4)]
    q.update(zip(torso, vector(state["torso_joint_state"], 8)))
    for s in ARMS:
        q.update(zip(arm_names(s), vector(state[s + "_arm_joint_state"], 7)))
        q.update(
            zip(
                [s + "_" + suffix for suffix in ROBOT["hand_order"]],
                vector(state[s + "_ee_joint_state"], 22),
            )
        )
    return q


@lru_cache(maxsize=2)
def planner(side):
    return Planner(side)


def solve(method, state, args, stereo=None):  # noqa: C901
    from scene import MissingGeometry, visible_cloud

    side = args["arm"]
    if side not in ARMS:
        raise ValueError("bad arm")
    q = state_joints(state)
    names = arm_names(side)
    fields = {
        "forward_kinematics": {"arm", "joints"},
        "solve_ik": {"arm", "position", "quaternion_wxyz", "seed_joints"},
        "plan_motion": {"arm", "position", "quaternion_wxyz"},
        "check_collision": {"arm", "joints"},
    }
    if method not in fields or not args.keys() <= fields[method]:
        raise ValueError("unrecognized input")
    points = None
    if method in ("check_collision", "plan_motion"):
        if stereo is None:
            raise MissingGeometry("no stereo")
        points = visible_cloud(*stereo, frames(q)[1], ROBOT)
    if args.get("joints") is not None or args.get("seed_joints") is not None:
        supplied = vector(args.get("joints") if "joints" in args else args["seed_joints"], 7)
        if np.abs(supplied).max() > 10:
            raise ValueError("invalid joints")
        q.update(zip(names, supplied))
    position = quat = None
    if method in ("plan_motion", "solve_ik"):
        position = vector(args["position"], 3)
        quat = vector(args["quaternion_wxyz"], 4)
        if abs(np.linalg.norm(quat) - 1) > 1.0e-3 or np.abs(position).max() > 10:
            raise ValueError("invalid target")
        quat /= np.linalg.norm(quat)
    p = planner(side)
    start, xyz, wxyz = p.bind(q)
    joints = [float(q[k]) for k in names]
    reply = dict(arm=side, frame="north", link=p.tip)
    if method == "forward_kinematics":
        return dict(reply, ok=True, joints=joints, position=xyz, quaternion_wxyz=wxyz)
    p.world(points)
    if points is not None:
        reply.update(visible_cells=len(points))
        violation = p.feasible(np.array([joints]))
        if method == "check_collision":
            return dict(reply, ok=True, feasible=violation is None, violation=violation)
        if violation:
            return dict(reply, ok=False, error="start_infeasible", violation=violation)
    goal = p.goal(position, quat)
    if method == "solve_ik":
        solution = p.engine.ik_solver.solve_pose(goal, current_state=start)
        if not solution.success.item():
            return dict(reply, ok=False, error="no_solution")
        path = solution.solution.detach().cpu().numpy().reshape(1, 7)
    else:
        sol = p.engine.plan_pose(goal, start, max_attempts=3)
        if sol is None or not sol.success.item():
            return dict(reply, ok=False, error="no_plan")
        traj = sol.get_interpolated_plan()
        all_q = traj.position.detach().cpu().numpy().reshape(-1, len(traj.joint_names))
        path = all_q[:, [traj.joint_names.index(n) for n in names]]
        if len(path) < 2 or len(path) > 1800 or np.abs(np.diff(np.vstack([joints, path]), axis=0)).max() > 0.055:
            return dict(reply, ok=False, error="trajectory_limits")
    if not np.isfinite(path).all() or p.feasible(path):
        return dict(reply, ok=False, error="infeasible")
    q.update(zip(names, path[-1]))
    _, actual, rotation = p.bind(q)
    dp = float(np.linalg.norm(position - actual))
    da = float(2 * np.arccos(np.clip(abs(np.dot(quat, rotation) / np.linalg.norm(rotation)), 0, 1)))
    if dp > 0.0031 or da > 0.031:
        return dict(reply, ok=False, error="endpoint_error")
    if method == "plan_motion":
        reply.update(trajectory=path.tolist(), dt_s=DT)
    return dict(
        reply,
        ok=True,
        joints=path[-1].tolist(),
        position=actual,
        quaternion_wxyz=rotation,
        position_error_m=dp,
        orientation_error_rad=da,
    )


def serve():
    import base64
    import socket
    import sys

    from scene import MissingGeometry

    sock = socket.socket(fileno=int(sys.argv[1]))
    for line in sock.makefile("rb"):
        req = json.loads(line)
        stereo = None
        if "depth" in req:
            z = np.frombuffer(base64.b64decode(req["depth"]), np.float32).reshape(req["shape"])
            stereo = z, np.asarray(req["K"], float), np.asarray(req["D"], float)
        try:
            result = solve(req["method"], req["state"], req["args"], stereo)
        except MissingGeometry:
            result = dict(ok=False, error="insufficient_depth")
        except (ValueError, KeyError, TypeError, OverflowError):
            result = dict(ok=False, error="invalid_request")
        sock.sendall(json.dumps(result, allow_nan=False).encode() + b"\n")


if __name__ == "__main__":
    serve()
