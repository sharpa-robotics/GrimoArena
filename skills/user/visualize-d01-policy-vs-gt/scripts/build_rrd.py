# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Write a rerun recording of a record_chunks.py episode: policy targets as the solid robot, GT targets as a ghost.

On the ``row`` timeline, row r shows the target executed after observation row r: the policy's stitched chunk step
and the recorded target of row r + 1. The robot is sharpa_d01/assets/d01_robot.usdc with its full visual meshes,
posed with Newton forward kinematics on the CPU. Joints outside the action keep their recorded value of row r and
each chunk's base starts at the recorded root pose of its first row, then follows its base-velocity commands. Without
a simulation trajectory in the session (trace.hdf5 or recording.hdf5) the base starts at the origin and the other joints
stay at zero.
"""

from __future__ import annotations

import argparse
import math
import numpy as np
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))
ROBOT_USD = REPO / "sharpa_d01" / "assets" / "d01_robot.usdc"
GHOST_RGBA = [60, 140, 255, 110]
GROUP_COLORS = {"right_arm": [220, 90, 60], "left_arm": [60, 160, 90], "torso": [150, 90, 200]}


def visual_meshes(builder) -> list[dict]:
    """Visual meshes per shape: body index, body-frame transform, vertices, faces, normals and colour."""
    import trimesh

    import newton

    meshes = []
    for i in range(builder.shape_count):
        flags, source, body = builder.shape_flags[i], builder.shape_source[i], builder.shape_body[i]
        if body < 0 or not hasattr(source, "vertices") or flags & int(newton.ShapeFlags.COLLIDE_SHAPES):
            continue
        vertices = np.asarray(source.vertices, np.float32) * np.asarray(builder.shape_scale[i], np.float32)
        faces = np.asarray(source.indices, np.int32).reshape(-1, 3)
        normals = trimesh.Trimesh(vertices, faces, process=False).vertex_normals
        color = builder.shape_color[i] if builder.shape_color[i] is not None else (0.85, 0.85, 0.85)
        meshes.append({
            "body": int(body),
            "X_B_S": np.asarray(builder.shape_transform[i], np.float32),
            "vertices": vertices,
            "faces": faces,
            "normals": np.asarray(normals, np.float32),
            "rgb": (np.clip(np.asarray(color, np.float32)[:3], 0, 1) * 255).astype(np.uint8),
        })
    return meshes


def chunk_roots(T_W_B: np.ndarray, commands: np.ndarray, hz: float) -> np.ndarray:
    """Root poses (x, y, z, qx, qy, qz, qw) after each [vx, vy, wz] base-frame velocity command, starting at T_W_B."""
    from scipy.spatial.transform import Rotation

    t_W, q_W_B, out = T_W_B[:3].copy(), Rotation.from_quat(T_W_B[3:]), []
    for vx, vy, wz in commands:
        yaw = q_W_B.as_euler("ZYX")[0]
        v_W = np.array([vx * math.cos(yaw) - vy * math.sin(yaw), vx * math.sin(yaw) + vy * math.cos(yaw), 0.0])
        t_W = t_W + v_W / hz
        q_W_B = Rotation.from_euler("Z", wz / hz) * q_W_B
        out.append(np.concatenate([t_W, q_W_B.as_quat()]))
    return np.stack(out)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("episode", type=Path, help="Output of record_chunks.py")
    parser.add_argument("out", type=Path, help="rerun recording to write (.rrd)")
    args = parser.parse_args()

    import newton
    import rerun as rr
    import rerun.blueprint as rrb
    import warp as wp

    from sharpa_policy_protocol.spec import D01

    # Read every array once: indexing an NpzFile decompresses the whole array again on each access.
    ep = dict(np.load(args.episode))
    starts, pred, actions = ep["starts"], ep["executed"], ep["actions"]
    rows = len(pred)
    gt = actions[1 : rows + 1]
    part_names = list(ep["part_names"])
    action_names = [n for key in part_names if key != "base_velocity" for n in D01.part(key).joint_names]
    nj = len(action_names)
    has_base = "base_velocity" in part_names
    has_trace = "trace_q" in ep

    builder = newton.ModelBuilder()
    builder.add_usd(str(ROBOT_USD), floating=True)
    model = builder.finalize(device="cpu")
    meshes = visual_meshes(builder)
    labels = [label.rsplit("/", 1)[-1] for label in builder.joint_label]
    q_start = np.asarray(model.joint_q_start.numpy())
    free = int(np.flatnonzero(np.asarray(model.joint_type.numpy()) == int(newton.JointType.FREE))[0])
    action_coord = np.array([q_start[labels.index(n)] for n in action_names])
    trace_coord = []
    if has_trace:
        trace_coord = [(i, q_start[labels.index(n)]) for i, n in enumerate(ep["trace_joint_names"]) if n in labels]
    else:
        print("no recorded simulation trajectory: base at the origin, joints outside the action at zero", flush=True)

    # Root pose per row: each chunk starts at the recorded root of its first row and integrates its commands.
    roots = {"pred": np.zeros((rows, 7)), "gt": np.zeros((rows, 7))}
    for c, start in enumerate(starts):
        end = starts[c + 1] if c + 1 < len(starts) else rows
        T_W_B = ep["trace_root"][start] if has_trace else np.array([0, 0, 0, 0, 0, 0, 1.0])
        for name, source in (("pred", pred), ("gt", gt)):
            commands = source[start:end, nj : nj + 3] if has_base else np.zeros((end - start, 3))
            roots[name][start:end] = chunk_roots(T_W_B, commands, D01.control_hz)

    state = model.state()
    qd = wp.zeros(model.joint_dof_count, dtype=float, device="cpu")

    def body_poses(row: int, joints: np.ndarray, root: np.ndarray) -> np.ndarray:
        q = np.zeros(model.joint_coord_count, np.float32)
        for i, coord in trace_coord:
            q[coord] = ep["trace_q"][row, i]
        q[action_coord] = joints
        q[q_start[free] : q_start[free] + 7] = root
        newton.eval_fk(model, wp.array(q, dtype=float, device="cpu"), qd, state)
        return state.body_q.numpy().copy()

    rr.init("d01_policy_vs_gt")
    rr.save(str(args.out))
    rr.log(
        "info",
        rr.TextDocument(
            f"**{ep['task']} · {ep['session']}** ({ep['split']})\n\nPolicy:"
            f" {ep['policy']} `{ep['policy_version']}`\n\nInstruction: {ep['instruction']}\n\n- Solid robot: policy"
            " targets, a chunk requested from the recorded observation whenever the previous one is used up"
            f" ({len(starts)} chunks), stitched\n- Blue ghost: dataset GT target of the same row\n- Timeline `row` ="
            " recorded control step (30 Hz); plots in rad; markers at chunk starts\n- Head cam panel: the observation"
            " each chunk was requested from",
            media_type=rr.MediaType.MARKDOWN,
        ),
        static=True,
    )
    rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
    for robot in ("pred", "gt"):
        for i, mesh in enumerate(meshes):
            path = f"world/{robot}/body_{mesh['body']}/shape_{i}"
            X_B_S = mesh["X_B_S"]
            rr.log(path, rr.Transform3D(translation=X_B_S[:3], quaternion=rr.Quaternion(xyzw=X_B_S[3:])), static=True)
            rgba = GHOST_RGBA if robot == "gt" else [*mesh["rgb"].tolist(), 255]
            rr.log(
                path,
                rr.Mesh3D(
                    vertex_positions=mesh["vertices"],
                    triangle_indices=mesh["faces"],
                    vertex_normals=mesh["normals"],
                    albedo_factor=rgba,
                ),
                static=True,
            )
    bodies = sorted({mesh["body"] for mesh in meshes})
    groups = {
        "right_arm": [n for n in action_names if n.startswith("right_arm")],
        "left_arm": [n for n in action_names if n.startswith("left_arm")],
        "torso": [n for n in action_names if n.startswith(("lower_body", "neck"))],
    }
    group_index = {group: [action_names.index(n) for n in names] for group, names in groups.items()}
    chunk_of_row = {int(start): c for c, start in enumerate(starts)}
    first_poses = {}
    for r in range(rows):
        rr.set_time("row", sequence=r)
        for robot, joints in (("pred", pred), ("gt", gt)):
            poses = body_poses(r, joints[r, :nj], roots[robot][r])
            first_poses.setdefault(robot, poses)
            for b in bodies:
                rr.log(
                    f"world/{robot}/body_{b}",
                    rr.Transform3D(translation=poses[b, :3], quaternion=rr.Quaternion(xyzw=poses[b, 3:])),
                )
            if r == rows - 1:
                moved = np.abs(poses[:, :3] - first_poses[robot][:, :3]).max()
                print(f"{robot}: largest body displacement over the episode {moved:.3f} m", flush=True)
        for names in groups.values():
            for name in names:
                j = action_names.index(name)
                rr.log(f"curves/{name}/gt", rr.Scalars(float(gt[r, j])))
                rr.log(f"curves/{name}/pred", rr.Scalars(float(pred[r, j])))
        error = np.abs(pred[r, :nj] - gt[r, :nj])
        for group, index in group_index.items():
            rr.log(f"error/{group}", rr.Scalars(float(error[index].mean())))
        if r in chunk_of_row:
            rr.log("model_input/head_cam", rr.Image(ep["heads"][chunk_of_row[r]]))
            rr.log("error/chunk_start", rr.Scalars(0.0))
    for names in groups.values():
        for name in names:
            rr.log(
                f"curves/{name}/gt",
                rr.SeriesLines(colors=[[42, 127, 255]], widths=[2.0], names=["GT target"]),
                static=True,
            )
            rr.log(
                f"curves/{name}/pred",
                rr.SeriesLines(colors=[[235, 235, 235]], widths=[1.5], names=["policy"]),
                static=True,
            )
    for group, color in GROUP_COLORS.items():
        rr.log(
            f"error/{group}",
            rr.SeriesLines(colors=[color], widths=[1.5], names=[f"{group} mean |pred-GT|"]),
            static=True,
        )
    rr.log(
        "error/chunk_start",
        rr.SeriesPoints(colors=[[255, 200, 60]], markers=["up"], marker_sizes=[4], names=["chunk start"]),
        static=True,
    )

    def plot_grid(names):
        return rrb.Grid(*[rrb.TimeSeriesView(origin=f"curves/{n}", name=n) for n in names], grid_columns=2)

    rr.send_blueprint(
        rrb.Blueprint(
            rrb.Horizontal(
                rrb.Vertical(
                    rrb.Spatial3DView(origin="world", name="3D: solid = policy, blue = GT"),
                    rrb.Horizontal(
                        rrb.Spatial2DView(origin="model_input", name="model input at chunk start"),
                        rrb.TimeSeriesView(origin="error", name="mean |pred-GT| [rad]"),
                        rrb.TextDocumentView(origin="info", name="info"),
                        column_shares=[1, 1.6, 1],
                    ),
                    row_shares=[3, 1.3],
                ),
                rrb.Tabs(*[
                    rrb.Vertical(plot_grid(names), name=f"{group.replace('_', ' ')} [rad]")
                    for group, names in groups.items()
                ]),
                column_shares=[3, 2],
            ),
            rrb.TimePanel(state="collapsed"),
            collapse_panels=True,
        )
    )
    print(
        f"wrote {args.out}: {rows} rows, {len(starts)} chunks, {sum(len(m['vertices']) for m in meshes)} vertices "
        "per robot",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
