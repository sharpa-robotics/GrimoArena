# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Write one D01 recording as a rerun recording: 3D replay, cameras, joints, chassis and tactile on one timeline.

Reads an exported recording.hdf5 or the trace.hdf5 written during teleoperated collection. A trace holds no camera
images, so its rerun recording has no camera views; the rest is the same. The ``time`` timeline is seconds since the
first arm state row of an export, or since the initial boundary of a trace at its step interval. Camera JPEGs are
stored as recorded, so the .rrd of an export is about as large as the recording.hdf5. The ten fingertip deformation
maps become one colour-mapped image, and the fingertip forces become arrows in the 3D view. The task id comes from
the sibling meta.json, or from the manifest inside the file when meta.json is absent.
"""

from __future__ import annotations

import argparse
import h5py
import io
import json
import numpy as np
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from scipy.spatial.transform import Rotation

import rerun as rr
import rerun.blueprint as rrb
from PIL import Image

PARTS = {
    "left_arm": ("left arm", "joint/position"),
    "right_arm": ("right arm", "joint/position"),
    "torso": ("torso+neck", "position"),
    "left_hand": ("left hand", "joint/position"),
    "right_hand": ("right hand", "joint/position"),
}
"""State and action group of each joint part: tab label and position dataset inside the part group."""
TRACE_PARTS = (
    ("left_arm", "left arm", ("left_arm",)),
    ("right_arm", "right arm", ("right_arm",)),
    ("torso", "torso+neck", ("lower_body", "neck")),
    ("left_hand", "left hand", ("left_",)),
    ("right_hand", "right hand", ("right_",)),
)
"""Joint parts of a trace: part, tab label and joint-name prefixes; a joint belongs to the first part it matches."""
CAMERAS = ("binocular", "wrist_left", "wrist_right")
FINGERS = ("thumb", "index", "middle", "ring", "little")
BLUE, ORANGE = [42, 120, 214], [235, 104, 52]
XYZ_COLORS = [[227, 73, 72], [27, 175, 122], BLUE]
FINGER_COLORS = {
    "left": [[42, 120, 214], [27, 175, 122], [74, 58, 167], [90, 200, 220], [120, 190, 60]],
    "right": [[235, 104, 52], [227, 73, 72], [200, 60, 150], [237, 161, 0], [150, 95, 60]],
}
"""Series colour of each finger in the force-norm plot: cool colours for the left hand, warm for the right."""
MAP_GAP = 4
"""Pixels between the fingertip maps of one hand in the combined tactile image."""
MAP_ROW_GAP = 16
"""Pixels below each hand's row of maps, where the cell labels sit."""
MAP_RANGE = (0.0, 100.0)
"""Deformation map values shown from the bottom to the top of the colour map; the maps are uint8 and not force-calibrated."""


def log_series(entity: str, seconds: np.ndarray, values, colors, names) -> None:
    """Log one or more scalar series under ``entity``; ``values`` has one row per entry of ``seconds``."""
    values = np.asarray(values, dtype=np.float64).reshape(len(seconds), -1)
    rr.log(entity, rr.SeriesLines(colors=colors, names=names, widths=1.5), static=True)
    rr.send_columns(
        entity,
        indexes=[rr.TimeColumn("time", duration=seconds)],
        columns=rr.Scalars.columns(scalars=values.reshape(-1)).partition([values.shape[1]] * len(seconds)),
    )


def log_jpeg_stream(entity: str, seconds: np.ndarray, group) -> None:
    """Log the concatenated JPEG stream of an HDF5 group whose ``len`` holds cumulative end offsets."""
    ends = group["len"][:].astype(np.int64)
    data = group["data"][:].tobytes()
    starts = np.concatenate([[0], ends[:-1]])
    keep = np.flatnonzero(ends > starts)
    blobs = [data[starts[i] : ends[i]] for i in keep]
    if blobs:
        rr.send_columns(
            entity,
            indexes=[rr.TimeColumn("time", duration=seconds[keep])],
            columns=rr.EncodedImage.columns(blob=blobs, media_type=["image/jpeg"] * len(blobs)),
        )


def decode_jpeg_stream(group) -> list[np.ndarray | None]:
    """Return each frame of a concatenated grayscale JPEG stream as a uint8 array, or None where a frame is empty."""
    ends = group["len"][:].astype(np.int64)
    data = group["data"][:].tobytes()
    starts = np.concatenate([[0], ends[:-1]])
    frames = []
    for start, end in zip(starts, ends):
        frames.append(np.asarray(Image.open(io.BytesIO(data[start:end])).convert("L")) if end > start else None)
    return frames


def log_tactile_maps(maps: dict) -> bool:
    """Log the ten fingertip deformation maps as one colour-mapped image ``tactile/maps`` with labelled cells.

    The left hand is the top row and the right hand the bottom row, thumb to little finger from left to right.
    The image takes the timestamps of the first fingertip found, normally the left thumb.

    Args:
        maps: {(side, finger): (seconds, frames)}, each frame a uint8 array or None where the map is missing.

    Returns:
        Whether the recording has deformation maps.
    """
    if not maps:
        return False
    base_seconds = next(iter(maps.values()))[0]
    cells = {}
    for key, (seconds, frames) in maps.items():
        rows = np.clip(np.searchsorted(seconds, base_seconds), 0, len(frames) - 1)
        cells[key] = [frames[row] for row in rows]
    size = next(frame.shape[0] for frames in cells.values() for frame in frames if frame is not None)
    height, width = 2 * (size + MAP_ROW_GAP), 5 * size + 4 * MAP_GAP
    mins, labels = [], []
    for row, side in enumerate(("left", "right")):
        for column, finger in enumerate(FINGERS):
            mins.append([column * (size + MAP_GAP), row * (size + MAP_ROW_GAP)])
            labels.append(f"{side[0].upper()} {finger}")
    rr.log(
        "tactile/maps/cells",
        rr.Boxes2D(mins=mins, sizes=[[size, size]] * len(mins), labels=labels, colors=[90, 90, 90], show_labels=True),
        static=True,
    )
    for index, seconds in enumerate(base_seconds):
        mosaic = np.zeros((height, width), np.uint8)
        for (side, finger), frames in cells.items():
            frame = frames[index]
            if frame is not None:
                x = FINGERS.index(finger) * (size + MAP_GAP)
                y = (0 if side == "left" else 1) * (size + MAP_ROW_GAP)
                mosaic[y : y + size, x : x + size] = frame[:size, :size]
        rr.set_time("time", duration=float(seconds))
        rr.log("tactile/maps", rr.DepthImage(mosaic, colormap="inferno", depth_range=MAP_RANGE))
    rr.reset_time()
    return True


@dataclass
class Episode:
    """Everything logged from one recorded episode, read from an export or a trace."""

    task_id: str
    """Task id, or ``unknown``."""
    seconds: np.ndarray
    """Timeline value of each robot state row, the initial state included."""
    demo: object
    """Simulation trajectory group with ``initial_state``, ``states``, ``initial_action`` and ``actions``."""
    snapshot: dict
    """Recording snapshot with joint and action names and the scene."""
    parts: dict
    """{part: (tab label, joint names, state, action)} with one row per entry of ``seconds``."""
    chassis: tuple | None = None
    """(measured, commanded) base velocity vx, vy, wz per state row, when recorded."""
    fingertips: dict = field(default_factory=dict)
    """{(side, finger): (seconds, forces_S, torques_S)}."""
    maps: dict = field(default_factory=dict)
    """{(side, finger): (seconds, deformation frames)}."""
    cameras: dict = field(default_factory=dict)
    """{camera: (seconds, JPEG stream group)}; empty for a trace."""


def task_id_from(session: Path, manifest: dict | None) -> str:
    """Return the task id from the session's meta.json, else from the recording's manifest, else ``unknown``."""
    meta_path = session / "meta.json"
    task = json.loads(meta_path.read_text()).get("task") if meta_path.is_file() else None
    if not task and manifest:
        task = manifest.get("task")
    return str((task or {}).get("id") or "unknown")


def load_export(h5, session: Path) -> Episode:
    """Read an exported recording.hdf5, with cameras and timestamps per stream."""
    assert int(h5.attrs["complete"]) == 1, f"{h5.filename} is not complete"
    info = json.loads(h5.attrs["metadata_json"])
    state_time = h5["state/left_arm/time"][:]
    origin = state_time[0]
    parts = {}
    for part, (label, dataset) in PARTS.items():
        names = info["state_parts"][part]["joint_names"]
        parts[part] = (label, names, h5[f"state/{part}/{dataset}"][:], h5[f"action/{part}/{dataset}"][:])
    fingertips, maps = {}, {}
    for side in ("left", "right"):
        for finger in FINGERS:
            key = f"observation/tactile/{side}/{finger}"
            if key not in h5:
                continue
            group = h5[key]
            finger_seconds = group["time"][:] - origin
            fingertips[side, finger] = (finger_seconds, group["force"][:], group["torque"][:])
            if "deform" in group:
                maps[side, finger] = (finger_seconds, decode_jpeg_stream(group["deform"]))
    manifest = json.loads(h5["simulation/manifest_json"][()]) if "simulation/manifest_json" in h5 else None
    return Episode(
        task_id=task_id_from(session, manifest),
        seconds=state_time - origin,
        demo=h5["simulation/trajectory/demo_0"],
        snapshot=json.loads(h5["simulation/snapshot_json"][()]),
        parts=parts,
        chassis=(h5["state/chassis/vel"][:], h5["action/chassis/vel"][:]),
        fingertips=fingertips,
        maps=maps,
        cameras={
            c: (h5[f"observation/cameras/{c}"]["time"][:] - origin, h5[f"observation/cameras/{c}"]) for c in CAMERAS
        },
    )


def load_trace(h5, session: Path) -> Episode:
    """Read the trace.hdf5 of a teleoperated collection: robot, objects, actions and tactile, no cameras."""
    manifest = json.loads(h5["capture/manifest_json"][()])
    snapshot = json.loads(h5["capture/snapshot_json"][()])
    assert manifest.get("status") == "complete", f"{h5.filename} is {manifest.get('status')}, not complete"
    demo = h5["data/demo_0"]

    def rows(kind: str, name: str) -> np.ndarray:
        initial, steps = {"state": ("initial_state", "states"), "physics": ("initial_physics", "physics")}[kind]
        return np.concatenate([demo[f"{initial}/{name}"][:], demo[f"{steps}/{name}"][:]])

    q = rows("state", "articulation/robot/joint_position").astype(np.float64)
    action = np.concatenate([demo["initial_action"][:], demo["actions"][:]]).astype(np.float64)
    seconds = np.arange(len(q)) * float(snapshot["step_dt"])
    action_column = {name: index for index, name in enumerate(snapshot["action_names"])}
    columns = {part: [] for part, _, _ in TRACE_PARTS}
    for index, name in enumerate(snapshot["joint_names"]):
        part = next((p for p, _, prefixes in TRACE_PARTS if name.startswith(prefixes)), None)
        if part and name in action_column:
            columns[part].append((index, name))
    parts = {}
    for part, label, _ in TRACE_PARTS:
        if columns[part]:
            indices, names = zip(*columns[part])
            parts[part] = (label, list(names), q[:, indices], action[:, [action_column[n] for n in names]])

    chassis = None
    if "chassis_command" in demo["physics"]:
        root = rows("state", "articulation/robot/root_pose")
        velocity_W = rows("state", "articulation/robot/root_velocity")
        R_W_B = Rotation.from_quat(root[:, 3:])
        linear_B = R_W_B.inv().apply(velocity_W[:, :3])
        measured = np.column_stack([linear_B[:, 0], linear_B[:, 1], velocity_W[:, 5]])
        chassis = (measured, rows("physics", "chassis_command"))

    fingertips, maps = {}, {}
    if "tactile" in demo["physics"]:
        force6d = rows("physics", "tactile/force6d")
        image = rows("physics", "tactile/image") if "image" in demo["physics/tactile"] else None
        for index, descriptor in enumerate(snapshot["tactile_descriptors"]):
            side, finger = descriptor["sensor_id"].split("_", 1)
            fingertips[side, finger] = (seconds, force6d[:, index, :3], force6d[:, index, 3:])
            if image is not None:
                maps[side, finger] = (seconds, list(image[:, index]))
    return Episode(
        task_id=task_id_from(session, manifest),
        seconds=seconds,
        demo=demo,
        snapshot=snapshot,
        parts=parts,
        chassis=chassis,
        fingertips=fingertips,
        maps=maps,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "recording", type=Path, help="recording.hdf5 or trace.hdf5, or the session directory that holds it"
    )
    parser.add_argument("out", type=Path, help="rerun recording to write (.rrd)")
    args = parser.parse_args()

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from robot_scene import log_recording

    source = args.recording
    if source.is_dir():
        source = next((source / name for name in ("recording.hdf5", "trace.hdf5") if (source / name).is_file()), source)
    session = source.parent
    args.out.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    with h5py.File(source) as h5:
        episode = load_trace(h5, session) if "capture/snapshot_json" in h5 else load_export(h5, session)
        task_id, seconds = episode.task_id, episode.seconds
        rows = len(seconds)
        rr.init("d01_teleop", recording_id=f"{task_id}_{session.name}")
        rr.send_recording_name(f"{task_id} {session.name[:19]}")
        rr.save(str(args.out))

        for camera, (camera_seconds, group) in episode.cameras.items():
            log_jpeg_stream(f"camera/{camera}", camera_seconds, group)

        joint_tabs = []
        for part, (label, names, state, action) in episode.parts.items():
            views = []
            for index, name in enumerate(names):
                short = name.replace(f"{part}_", "").replace("left_", "").replace("right_", "")
                entity = f"joint/{part}/{index:02d}_{short}"
                pair = np.stack([state[:, index], action[:, index]], 1)
                log_series(entity, seconds, pair, [BLUE, ORANGE], ["state", "action"])
                views.append(rrb.TimeSeriesView(origin=entity, name=short, plot_legend=rrb.PlotLegend(visible=False)))
            joint_tabs.append(rrb.Grid(*views, grid_columns=4 if len(names) <= 8 else 6, name=f"{label} joints"))
            error = np.abs(action - state).max(1)
            step = np.concatenate([[0.0], np.abs(np.diff(action, axis=0)).max(1)])
            log_series(f"summary/error/{part}", seconds, error, None, [label])
            log_series(f"summary/action_step/{part}", seconds, step, None, [label])

        chassis_views = []
        if episode.chassis is not None:
            measured, command = episode.chassis
            for index, (name, unit) in enumerate((("vx", "m/s"), ("vy", "m/s"), ("vtheta", "rad/s"))):
                pair = np.stack([measured[:, index], command[:, index]], 1)
                log_series(f"chassis/{name}", seconds, pair, [BLUE, ORANGE], ["state", "action"])
                chassis_views.append(rrb.TimeSeriesView(origin=f"chassis/{name}", name=f"{name} ({unit})"))

        force_views, torque_views = [], []
        for side in ("left", "right"):
            for finger, color in zip(FINGERS, FINGER_COLORS[side]):
                if (side, finger) not in episode.fingertips:
                    continue
                finger_time, force, torque = episode.fingertips[side, finger]
                entity = f"tactile/{side}/{finger}"
                log_series(f"{entity}/force", finger_time, force, XYZ_COLORS, ["fx", "fy", "fz"])
                force_views.append(rrb.TimeSeriesView(origin=f"{entity}/force", name=f"{side} {finger} force (N)"))
                if np.any(torque):
                    log_series(f"{entity}/torque", finger_time, torque, XYZ_COLORS, ["tx", "ty", "tz"])
                    torque_views.append(rrb.TimeSeriesView(origin=f"{entity}/torque", name=f"{side} {finger} torque"))
                force_norm = np.linalg.norm(force, axis=1)
                log_series(f"summary/force/{side}/{finger}", finger_time, force_norm, [color], [f"{side} {finger}"])
        has_maps = log_tactile_maps(episode.maps)

        motion_joints = {name for _, names, _, _ in episode.parts.values() for name in names}
        scene = log_recording(episode.demo, episode.snapshot, seconds, motion_joints, episode.fingertips)
        has_cameras = bool(episode.cameras)

    def maps_view():
        return rrb.Spatial2DView(origin="tactile/maps", name="fingertip deformation (top: left hand, bottom: right)")

    def force_norm_view():
        return rrb.TimeSeriesView(origin="summary/force", name="fingertip force norm (N)")

    def camera_views():
        return [
            rrb.Spatial2DView(origin="camera/binocular", name="head stereo (left | right)"),
            rrb.Spatial2DView(origin="camera/wrist_left", name="left wrist"),
            rrb.Spatial2DView(origin="camera/wrist_right", name="right wrist"),
        ]

    tactile = rrb.Vertical(
        rrb.Horizontal(*scene["hands"], *([maps_view()] if has_maps else [])),
        rrb.Horizontal(force_norm_view(), rrb.Grid(*force_views, grid_columns=5), column_shares=[1, 3]),
        *([rrb.Grid(*torque_views, grid_columns=5)] if torque_views else []),
        row_shares=[3, 2, 1] if torque_views else [3, 2],
        name="tactile",
    )
    if has_cameras:
        head, left, right = camera_views()
        side = rrb.Vertical(
            head,
            rrb.Horizontal(left, right),
            *([maps_view()] if has_maps else []),
            row_shares=[3, 3, 2] if has_maps else [1, 1],
        )
    else:
        side = rrb.Vertical(*([maps_view()] if has_maps else []), force_norm_view())
    body = rrb.Horizontal(scene["state"], side, column_shares=[3, 2], name="robot 3D")
    ghost = rrb.Horizontal(
        scene["action"],
        rrb.Vertical(
            rrb.TimeSeriesView(origin="summary/error", name="max |action - state| per part (rad)"),
            rrb.TimeSeriesView(origin="summary/action_step", name="max action change per frame (rad)"),
        ),
        column_shares=[3, 2],
        name="robot vs action",
    )
    summary_rows = [
        rrb.Horizontal(
            rrb.TimeSeriesView(origin="summary/error", name="max |action - state| per part (rad)"),
            rrb.TimeSeriesView(origin="summary/action_step", name="max action change per frame (rad)"),
        ),
        rrb.Horizontal(*([maps_view()] if has_maps else []), force_norm_view(), *chassis_views),
    ]
    if has_cameras:
        summary_rows.insert(0, rrb.Horizontal(*camera_views(), column_shares=[8, 3, 3]))
    overview = rrb.Vertical(*summary_rows, row_shares=[3, 2, 2] if has_cameras else [1, 1], name="overview")
    rr.send_blueprint(
        rrb.Blueprint(
            rrb.Tabs(body, tactile, ghost, overview, *joint_tabs),
            rrb.BlueprintPanel(state="collapsed"),
            rrb.SelectionPanel(state="collapsed"),
            rrb.TimePanel(state="collapsed", timeline="time"),
        )
    )
    rr.disconnect()
    elapsed = time.monotonic() - started
    size_mb = args.out.stat().st_size / 2**20
    print(
        f"wrote {args.out}: task {task_id}, {rows} rows, {seconds[-1]:.1f} s recorded,"
        f" {'cameras' if has_cameras else 'no cameras (trace)'}, {size_mb:.0f} MB in {elapsed:.0f} s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
