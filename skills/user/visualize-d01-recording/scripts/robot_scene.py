# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Log the D01 robot, the room and the moving objects of one recording.hdf5 as Rerun 3D geometry.

The robot is sharpa_d01/assets/d01_robot.usdc of this checkout, posed by forward kinematics from the recorded joint
positions and root pose. Scene USD paths saved on the recording machine are looked up in this checkout. Fingertip
sensor frames come from sharpa_d01/tactile/tactile_config.json of this checkout.
Frames: W simulation world, E environment, L robot link, P parent link, J joint, M mesh, O object, S fingertip sensor.
Quaternions are xyzw unless noted.
"""

from __future__ import annotations

import functools
import json
import numpy as np
from pathlib import Path
from scipy.spatial.transform import Rotation

import fast_simplification
import rerun as rr
import rerun.blueprint as rrb
from pxr import Usd, UsdGeom, UsdPhysics, UsdShade

REPO = Path(__file__).resolve().parents[4]
ROBOT_USD = REPO / "sharpa_d01" / "assets" / "d01_robot.usdc"
TACTILE_CONFIG = REPO / "sharpa_d01" / "tactile" / "tactile_config.json"
FINGERS = ("thumb", "index", "middle", "ring", "little")
CONFIG_FINGER = {"little": "pinky"}
"""Finger names of tactile_config.json and the robot USD that differ from the recording's."""
FORCE_ARROW_M_PER_SQRT_N = 0.03
"""Arrow length in metres per square root of the force in newtons: 1 N draws 3 cm, 25 N draws 15 cm."""
FORCE_HIDDEN_N = 0.3
"""Fingertip forces below this magnitude are not drawn."""
FORCE_RED_N = 20.0
"""Force at which the arrow colour reaches full red; weaker forces shade from yellow."""
PAD_MARKER_M = 0.011
"""Radius of the sphere drawn on a fingertip while it is in contact; slightly larger than the fingertip."""
REPO_ASSET_DIRS = ("sharpa_d01", "projects")
MOVED_DIRS = {"sharpa_d01/scenes/grimo": "projects/grimo/scenes"}
"""Directories named in recordings that have moved since, with their current place in the repository."""
OBJECT_COLORS = [
    (42, 120, 214),
    (27, 175, 122),
    (200, 60, 150),
    (237, 161, 0),
    (74, 58, 167),
    (227, 73, 72),
    (90, 200, 220),
    (120, 190, 60),
]
HIDDEN_ROOM = (
    "wall",
    "partition",
    "skirting",
    "uppernorth",
    "uppersouth",
    "upperback",
    "ceiling",
    "roof",
    "lights",
    "window",
    "curtain",
)
"""Parts of prim names that mark walls, ceiling, windows and lights; prims with such a name are not drawn.

The walls of the Grimo room are named Partition*, Skirting* and Upper*. The Upper* walls are listed in full, because
parts of furniture also have names that start with "Upper".
"""
ACTION_RGB = (235, 104, 52)


def local_to_world(prim, cache) -> np.ndarray:
    """Return the prim's 4x4 local-to-world matrix for column vectors."""
    return np.array(cache.GetLocalToWorldTransform(prim)).T


def without_scale(T: np.ndarray) -> np.ndarray:
    """Return the 4x4 transform ``T`` with its scale and shear removed."""
    out = np.eye(4)
    u, _, vt = np.linalg.svd(T[:3, :3])
    out[:3, :3], out[:3, 3] = u @ vt, T[:3, 3]
    return out


def poses_to_matrices(t: np.ndarray, q_xyzw: np.ndarray) -> np.ndarray:
    """Return (N, 4, 4) transforms from (N, 3) translations and (N, 4) xyzw quaternions."""
    out = np.tile(np.eye(4), (len(t), 1, 1))
    out[:, :3, :3], out[:, :3, 3] = Rotation.from_quat(q_xyzw).as_matrix(), t
    return out


def diffuse_color(prim) -> tuple[int, ...]:
    """Return the bound preview-surface colour as sRGB 0-255, or a light grey."""
    material = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
    if material:
        for child in Usd.PrimRange(material.GetPrim(), Usd.TraverseInstanceProxies()):
            if child.IsA(UsdShade.Shader):
                for name in ("diffuseColor", "diffuse_color_constant", "diffuse_tint"):
                    value = UsdShade.Shader(child).GetInput(name)
                    if value and value.Get() is not None and not value.HasConnectedSource():
                        return tuple(int(255 * min(1.0, max(0.0, float(c)) ** (1 / 2.2))) for c in value.Get())
    return (185, 185, 180)


def mesh_triangles(prim) -> tuple[np.ndarray, np.ndarray]:
    """Return the mesh's points and its faces fan-triangulated into (F, 3) vertex indices."""
    mesh = UsdGeom.Mesh(prim)
    points = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
    counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get())
    indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
    if not len(counts):
        return points, np.zeros((0, 3), np.int64)
    if (counts == 3).all():
        return points, indices.reshape(-1, 3)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    faces = []
    for size in np.unique(counts):
        base = starts[counts == size]
        for k in range(1, size - 1):
            faces.append(np.stack([indices[base], indices[base + k], indices[base + k + 1]], 1))
    return points, np.concatenate(faces)


def simplify_mesh(points: np.ndarray, faces: np.ndarray, keep: float) -> tuple[np.ndarray, np.ndarray]:
    """Return the mesh decimated to about ``keep`` of its faces; meshes of 3000 faces or fewer stay unchanged."""
    if keep < 1 and len(faces) > 3000:
        # Exported meshes repeat vertices at seams; unmerged seams open into holes when simplified.
        _, first, inverse = np.unique(np.round(points, 6), axis=0, return_index=True, return_inverse=True)
        points, faces = points[first], inverse.reshape(-1)[faces]
        faces = faces[(faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])]
        points, faces = fast_simplification.simplify(
            points.astype(np.float32), faces.astype(np.int32), target_reduction=1 - keep
        )
    return np.asarray(points, np.float32), np.asarray(faces, np.int64)


def vertex_normals(points: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Return area-weighted unit vertex normals."""
    corner = points[faces]
    face_normals = np.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0])
    out = np.zeros_like(points)
    for k in range(3):
        np.add.at(out, faces[:, k], face_normals)
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)


def visible_meshes(root):
    """Yield the rendered, visible mesh prims under ``root``, instance proxies included."""
    for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        if prim.IsA(UsdGeom.Mesh):
            image = UsdGeom.Imageable(prim)
            if image.ComputePurpose() in ("default", "render") and image.ComputeVisibility() != "invisible":
                yield prim


def log_mesh(entity: str, points: np.ndarray, faces: np.ndarray, color, alpha: int = 255) -> None:
    """Log a static mesh with one albedo colour; empty meshes are skipped."""
    if len(faces):
        rr.log(
            entity,
            rr.Mesh3D(
                vertex_positions=points,
                triangle_indices=faces,
                vertex_normals=vertex_normals(points, faces),
                albedo_factor=[*color, alpha],
            ),
            static=True,
        )


def log_pose(entity: str, seconds: np.ndarray, T: np.ndarray) -> None:
    """Log (N, 4, 4) transforms of ``entity`` on the ``time`` timeline."""
    rr.send_columns(
        entity,
        indexes=[rr.TimeColumn("time", duration=seconds)],
        columns=rr.Transform3D.columns(
            translation=T[:, :3, 3], quaternion=Rotation.from_matrix(T[:, :3, :3]).as_quat()
        ),
    )


def demo_track(demo, group: str, name: str) -> np.ndarray:
    """Return a recorded state series with the initial state prepended, one row per recording row."""
    initial = demo[f"initial_state/{group}"][name][:]
    return np.concatenate([initial, demo[f"states/{group}"][name][:]]).astype(np.float64)


def local_asset_path(recorded_path: str) -> Path | None:
    """Return the checkout file for a USD path saved on the recording machine, or None when none exists.

    The path is matched from its last ``sharpa_d01`` or ``projects`` component onto this checkout; a path that
    exists as recorded is the fallback.
    """
    parts = Path(recorded_path).parts
    for index in range(len(parts) - 1, -1, -1):
        if parts[index] in REPO_ASSET_DIRS:
            relative = "/".join(parts[index:])
            for old, new in MOVED_DIRS.items():
                if relative.startswith(old + "/"):
                    relative = new + relative[len(old) :]
            candidate = REPO / relative
            if candidate.is_file():
                return candidate
    return Path(recorded_path) if Path(recorded_path).is_file() else None


class Robot:
    """Link meshes and joint tree read from the robot USD."""

    def __init__(self):
        stage = Usd.Stage.Open(str(ROBOT_USD))
        cache = UsdGeom.XformCache()
        self.stage, self.cache = stage, cache
        """Opened robot stage and its transform cache."""
        bodies = {str(p.GetPath()): p for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)}
        self.rest = {path: without_scale(local_to_world(prim, cache)) for path, prim in bodies.items()}
        """Rest pose T_W_L of each link, keyed by link prim path."""
        self.joints = {}
        """Joint of each child link: name, parent link, USD type, axis index and the frames T_P_J and T_L_J."""
        for prim in stage.Traverse():
            if not prim.IsA(UsdPhysics.Joint):
                continue
            joint = UsdPhysics.Joint(prim)
            parent, child = joint.GetBody0Rel().GetTargets(), joint.GetBody1Rel().GetTargets()
            if not parent or not child:
                continue

            def frame(position, rotation):
                q = rotation.Get()
                out = np.eye(4)
                out[:3, :3] = Rotation.from_quat([*q.GetImaginary(), q.GetReal()]).as_matrix()
                out[:3, 3] = position.Get()
                return out

            kind = prim.GetTypeName()
            axis = None
            if kind == "PhysicsRevoluteJoint":
                axis = UsdPhysics.RevoluteJoint(prim).GetAxisAttr().Get()
            elif kind == "PhysicsPrismaticJoint":
                axis = UsdPhysics.PrismaticJoint(prim).GetAxisAttr().Get()
            self.joints[str(child[0])] = dict(
                name=prim.GetName(),
                parent=str(parent[0]),
                kind=kind,
                axis="XYZ".index(axis) if axis else None,
                T_P_J=frame(joint.GetLocalPos0Attr(), joint.GetLocalRot0Attr()),
                T_L_J=frame(joint.GetLocalPos1Attr(), joint.GetLocalRot1Attr()),
            )
        roots = [path for path in bodies if path not in self.joints]
        assert len(roots) == 1, f"expected one root link, found {roots}"
        self.root = roots[0]
        self.meshes = {path: [] for path in bodies}
        """Visual meshes of each link as (points in L, faces, sRGB colour)."""
        for prim in visible_meshes(stage.GetDefaultPrim()):
            owner = prim
            while str(owner.GetPath()) not in bodies:
                owner = owner.GetParent()
            path = str(owner.GetPath())
            T_L_M = np.linalg.inv(self.rest[path]) @ local_to_world(prim, cache)
            points, faces = mesh_triangles(prim)
            self.meshes[path].append((points @ T_L_M[:3, :3].T + T_L_M[:3, 3], faces, diffuse_color(prim)))

    def collision_center(self, link: str, name: str) -> np.ndarray | None:
        """Return the mean vertex t_L of the collision meshes under ``<link>/PreciseCollisions/<name>``, or None."""
        group = self.stage.GetPrimAtPath(f"{link}/PreciseCollisions/{name}")
        if not group:
            return None
        T_L_W = np.linalg.inv(self.rest[link])
        points_L = []
        for prim in Usd.PrimRange(group, Usd.TraverseInstanceProxies()):
            if prim.IsA(UsdGeom.Mesh):
                T_L_M = T_L_W @ local_to_world(prim, self.cache)
                points_M = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=np.float64)
                points_L.append(points_M @ T_L_M[:3, :3].T + T_L_M[:3, 3])
        return np.concatenate(points_L).mean(0) if points_L else None

    def moving_joint_names(self) -> set[str]:
        """Return the names of the revolute and prismatic joints."""
        return {joint["name"] for joint in self.joints.values() if joint["axis"] is not None}

    def link_poses(self, T_W_root: np.ndarray, names: list[str], q: np.ndarray) -> dict[str, np.ndarray]:
        """Return ``{link path: (N, 4, 4) T_W_L}`` for root poses T_W_root and joint positions ``q`` (N, len(names)).

        Moving joints missing from ``names`` stay at zero.
        """
        column = {name: index for index, name in enumerate(names)}

        @functools.lru_cache(None)
        def pose(path):
            if path == self.root:
                return T_W_root
            joint = self.joints[path]
            motion = np.tile(np.eye(4), (len(T_W_root), 1, 1))
            if joint["axis"] is not None and joint["name"] in column:
                value = q[:, column[joint["name"]]]
                vector = np.zeros((len(value), 3))
                vector[:, joint["axis"]] = value
                if joint["kind"] == "PhysicsRevoluteJoint":
                    motion[:, :3, :3] = Rotation.from_rotvec(vector).as_matrix()
                else:
                    motion[:, :3, 3] = vector
            return pose(joint["parent"]) @ joint["T_P_J"] @ motion @ np.linalg.inv(joint["T_L_J"])

        return {path: pose(path) for path in self.rest}

    def log(self, entity, seconds, poses, *, keep, color=None, alpha=255, skip=()) -> None:
        """Log the link meshes once under ``entity`` and their poses T_W_L on the ``time`` timeline.

        Args:
            entity: Rerun entity path of the robot.
            seconds: Timeline values, one per pose.
            poses: Output of link_poses.
            keep: Fraction of faces kept per mesh; 1 logs the full visual meshes.
            color: sRGB colour for every mesh; None keeps the USD material colours.
            alpha: Mesh opacity 0-255.
            skip: Link-name substrings to leave out; a non-empty value also leaves out the root link.
        """
        for path, parts in self.meshes.items():
            if any(word in path.rsplit("/", 1)[1] for word in skip) or path == self.root and skip:
                continue
            link = f"{entity}/{path.rsplit('/', 1)[1]}"
            for index, (points, faces, own) in enumerate(parts):
                points, faces = simplify_mesh(points, faces, keep)
                log_mesh(f"{link}/mesh_{index}", points, faces, color or own, alpha)
            if parts:
                log_pose(link, seconds, poses[path])


def log_prim(entity: str, root, T_O_W: np.ndarray, cache, color=None, skip=(), alpha: int = 255) -> None:
    """Log every visible mesh under ``root`` expressed in frame O; prim paths under ``skip`` are left out."""
    count = 0
    for prim in visible_meshes(root):
        path = str(prim.GetPath())
        if any(path == s or path.startswith(s + "/") for s in skip):
            continue
        T_O_M = T_O_W @ local_to_world(prim, cache)
        points, faces = mesh_triangles(prim)
        keep = 0.3 if len(faces) > 12000 else 1.0
        points, faces = simplify_mesh(points @ T_O_M[:3, :3].T + T_O_M[:3, 3], faces, keep)
        log_mesh(f"{entity}/mesh_{count}", points, faces, color or diffuse_color(prim), alpha)
        count += 1


def log_scene(snapshot: dict, demo, seconds: np.ndarray) -> None:
    """Log the moving rigid objects with their recorded poses and the static room under ``world/``."""

    scene = {asset["name"]: asset for asset in snapshot["scene"]["assets"]}
    moving = list(demo["states/rigid_object"]) if "rigid_object" in demo["states"] else []
    room_asset = next((a for a in scene.values() if a["type"] == "background" and a.get("usd_path")), None)
    room_path = local_asset_path(room_asset["usd_path"]) if room_asset else None
    if room_path is None:
        recorded = room_asset["usd_path"] if room_asset else "no background asset in the snapshot"
        print(f"room not drawn: {recorded}", flush=True)
        stage = cache = default = None
    else:
        stage = Usd.Stage.Open(str(room_path))
        cache = UsdGeom.XformCache()
        default = stage.GetDefaultPrim()
    skip = []
    if stage is not None:
        for prim in stage.Traverse():
            if any(word in prim.GetName().lower() for word in HIDDEN_ROOM):
                skip.append(str(prim.GetPath()))

    for index, name in enumerate(moving):
        asset, entity = scene[name], f"world/objects/{name}"
        color = OBJECT_COLORS[index % len(OBJECT_COLORS)]
        if asset.get("parent_id"):
            if default is None:
                print(f"object not drawn: {name} lives in the missing room", flush=True)
                continue
            prim = default.GetPrimAtPath(asset["prim_path"])
            log_prim(entity, prim, np.linalg.inv(without_scale(local_to_world(prim, cache))), cache, color)
            skip.append(str(prim.GetPath()))
        else:
            object_path = local_asset_path(asset["usd_path"])
            if object_path is None:
                print(f"object not drawn: {name} at {asset['usd_path']}", flush=True)
                continue
            own = Usd.Stage.Open(str(object_path))
            log_prim(entity, own.GetDefaultPrim(), np.diag([*asset["scale"], 1.0]), UsdGeom.XformCache(), color)
        pose = demo_track(demo, f"rigid_object/{name}", "root_pose")
        log_pose(entity, seconds, poses_to_matrices(pose[:, :3], pose[:, 3:]))

    if default is None:
        return
    # Static room assets may be posed by the scene file instead of the room USD.
    for asset in scene.values():
        if not asset.get("parent_id") or asset["name"] in moving:
            continue
        prim = default.GetPrimAtPath(asset["prim_path"])
        if not prim or any(str(prim.GetPath()).startswith(s) for s in skip):
            continue
        path = str(prim.GetPath())
        visible = asset.get("visible_in_replay")
        if visible is False or (visible is None and not asset.get("enabled", True)):
            skip.append(path)
        elif asset.get("t_E_O") is not None:
            q_E_O_wxyz = asset["q_E_O"]
            T_E_O = poses_to_matrices(np.array([asset["t_E_O"]]), np.array([[*q_E_O_wxyz[1:], q_E_O_wxyz[0]]]))[0]
            T_O_W = T_E_O @ np.linalg.inv(without_scale(local_to_world(prim, cache)))
            log_prim(f"world/room/{asset['name']}", prim, T_O_W, cache, skip=skip)
            skip.append(path)
    log_prim("world/room/other", default, np.eye(4), cache, skip=skip)


def log_fingertip_forces(fingertips: dict, robot: Robot, poses: dict, seconds: np.ndarray) -> int:
    """Log each fingertip's recorded contact force in 3D under ``world/tactile/<side>_<finger>``.

    While a fingertip is in contact it gets a coloured sphere (``pad``) and an arrow (``force``). The recorded force
    is the one the touched object exerts on the finger, so the arrow starts at the centre of the fingertip and
    points away from the contact, out through the back of the finger. Its length is FORCE_ARROW_M_PER_SQRT_N times
    the square root of the force, both shade from yellow to red at FORCE_RED_N, and forces below FORCE_HIDDEN_N are
    not drawn.

    Args:
        fingertips: {(side, finger): (seconds, forces_S, torques_S)} with forces in sensor frame S.
        robot: Robot whose link poses are given.
        poses: Link poses T_W_L from Robot.link_poses, one per entry of ``seconds``.
        seconds: Timeline value of each pose row.

    Returns:
        Number of fingertips drawn.
    """
    if not TACTILE_CONFIG.is_file():
        print(f"fingertip forces not drawn: {TACTILE_CONFIG} is missing", flush=True)
        return 0
    sites = json.loads(TACTILE_CONFIG.read_text())["sites"]
    links = {path.rsplit("/", 1)[1]: path for path in robot.rest}
    yellow, red = np.array([255, 214, 64]), np.array([232, 38, 52])
    drawn = 0
    for side in ("left", "right"):
        for finger in FINGERS:
            sensor = f"{side}_{finger}"
            site = sites.get(f"{side}_{CONFIG_FINGER.get(finger, finger)}")
            if (side, finger) not in fingertips or site is None or site["parent_body"] not in links:
                print(f"fingertip force not drawn: {sensor}", flush=True)
                continue
            link = links[site["parent_body"]]
            t_L_pad = robot.collision_center(link, site["frame_id"])
            if t_L_pad is None:
                t_L_pad = np.zeros(3)
            finger_seconds, forces_S, _ = fingertips[side, finger]
            rows = np.clip(np.searchsorted(seconds, finger_seconds), 0, len(seconds) - 1)
            T_W_L = poses[link][rows]
            R_L_S = Rotation.from_quat(site["q_DP_S"]).as_matrix()
            forces_L = np.asarray(forces_S, dtype=np.float64) @ R_L_S.T
            forces_W = np.einsum("nij,nj->ni", T_W_L[:, :3, :3], forces_L)
            magnitude = np.linalg.norm(forces_W, axis=1)
            length = FORCE_ARROW_M_PER_SQRT_N * np.sqrt(magnitude)
            arrows_W = forces_W / np.maximum(magnitude, 1e-9)[:, None] * length[:, None]
            t_W_pad = T_W_L[:, :3, :3] @ t_L_pad + T_W_L[:, :3, 3]
            shown = magnitude >= FORCE_HIDDEN_N
            shade = np.clip(magnitude / FORCE_RED_N, 0, 1)[:, None]
            colors = np.round(yellow + (red - yellow) * shade).astype(np.uint8)
            labels = [f"{side[0].upper()} {finger} {value:.1f} N" for value in magnitude[shown]]
            entity, index = f"world/tactile/{sensor}", [rr.TimeColumn("time", duration=finger_seconds)]
            counts = shown.astype(np.int64)
            rr.log(f"{entity}/force", rr.Arrows3D.from_fields(radii=0.003, show_labels=False), static=True)
            rr.send_columns(
                f"{entity}/force",
                indexes=index,
                columns=rr.Arrows3D.columns(
                    vectors=arrows_W[shown], origins=t_W_pad[shown], colors=colors[shown], labels=labels
                ).partition(counts),
            )
            rr.log(f"{entity}/pad", rr.Points3D.from_fields(radii=PAD_MARKER_M, show_labels=False), static=True)
            rr.send_columns(
                f"{entity}/pad",
                indexes=index,
                columns=rr.Points3D.columns(positions=t_W_pad[shown], colors=colors[shown], labels=labels).partition(
                    counts
                ),
            )
            drawn += 1
    return drawn


def log_recording(demo, snapshot: dict, seconds: np.ndarray, motion_joints: set, fingertips: dict) -> dict:
    """Log robot, action ghost, fingertip forces, objects and room of one recorded episode on the ``time`` timeline.

    Args:
        demo: Simulation trajectory group with ``initial_state``, ``states``, ``initial_action`` and ``actions``.
        snapshot: Recording snapshot with ``joint_names``, ``action_names`` and ``scene``.
        seconds: Timeline value of each state row, the initial state included.
        motion_joints: Joints whose commanded positions the action ghost shows; other joints stay measured.
        fingertips: {(side, finger): (seconds, forces_S, torques_S)}, drawn as arrows on the fingertips.

    Returns:
        Blueprint views ``state`` (robot, fingertip forces, objects, room), ``action`` (robot with the action ghost)
        and ``hands``, a list of close-up views that follow the left and the right hand.
    """
    joint_names = snapshot["joint_names"]
    q = demo_track(demo, "articulation/robot", "joint_position")
    root = demo_track(demo, "articulation/robot", "root_pose")
    assert len(q) == len(seconds), f"{len(q)} simulation rows for {len(seconds)} state rows"
    T_W_root = poses_to_matrices(root[:, :3], root[:, 3:])
    robot = Robot()
    missing = sorted(robot.moving_joint_names() - set(joint_names))
    if missing:
        print(f"{len(missing)} robot joints not in the recording stay at zero: {missing}", flush=True)
    rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
    poses = robot.link_poses(T_W_root, joint_names, q)
    robot.log("world/robot", seconds, poses, keep=1.0)
    log_fingertip_forces(fingertips, robot, poses, seconds)

    # Action ghost: commanded positions of the motion joints on the measured root; other joints stay measured.
    action = np.concatenate([demo["initial_action"][:], demo["actions"][:]]).astype(np.float64)
    q_action = q.copy()
    for index, name in enumerate(snapshot["action_names"]):
        if name in motion_joints:
            q_action[:, joint_names.index(name)] = action[:, index]
    robot.log(
        "world/action",
        seconds,
        robot.link_poses(T_W_root, joint_names, q_action),
        keep=0.15,
        color=ACTION_RGB,
        alpha=110,
        skip=("chassis", "JT16"),
    )

    log_scene(snapshot, demo, seconds)

    # Third-person view from the robot's front left, above head height.
    R_W_root = T_W_root[0, :3, :3]
    target_W = T_W_root[0, :3, 3] + np.array([0, 0, 1.0]) + R_W_root @ np.array([0.2, 0, 0])
    eye_W = target_W + R_W_root @ np.array([1.5, 1.4, 0]) + np.array([0, 0, 0.8])
    eye = rrb.EyeControls3D(position=eye_W, look_target=target_W, eye_up=[0, 0, 1])

    def view(name, contents):
        return rrb.Spatial3DView(
            origin="world", name=name, contents=contents, eye_controls=eye, background=[40, 44, 46], line_grid=False
        )

    # Close-ups in each hand's frame H: they move with the hand and look across the fingers from the little finger
    # side and slightly from the back, so a held object stays behind the fingers and the force arrows show in profile.
    hands = []
    sites = json.loads(TACTILE_CONFIG.read_text())["sites"] if TACTILE_CONFIG.is_file() else {}
    links = {path.rsplit("/", 1)[1]: path for path in robot.rest}
    for side in ("left", "right"):
        mount = links.get(f"{side}_hand_mount")
        pads_H, palm_H = {}, None
        for finger in ("thumb", "index", "pinky"):
            site = sites.get(f"{side}_{finger}")
            if mount is None or site is None or site["parent_body"] not in links:
                break
            link = links[site["parent_body"]]
            t_L_pad = robot.collision_center(link, site["frame_id"])
            T_H_L = np.linalg.inv(robot.rest[mount]) @ robot.rest[link]
            pads_H[finger] = T_H_L[:3, :3] @ (t_L_pad if t_L_pad is not None else np.zeros(3)) + T_H_L[:3, 3]
            if finger == "index":
                # The sensor z axis points into the pad, so -z_S is the palm side of the straight rest-pose finger.
                R_H_S = T_H_L[:3, :3] @ Rotation.from_quat(site["q_DP_S"]).as_matrix()
                palm_H = -R_H_S[:, 2]
        if len(pads_H) < 3:
            continue
        target_H = (pads_H["index"] + pads_H["pinky"] + pads_H["thumb"]) / 3
        along = target_H / np.linalg.norm(target_H)
        across = pads_H["index"] - pads_H["pinky"]
        across -= across @ along * along
        across /= np.linalg.norm(across)
        palm = palm_H - palm_H @ along * along - palm_H @ across * across
        palm /= np.linalg.norm(palm)
        eye_H = target_H - 0.24 * across - 0.1 * palm - 0.04 * along
        hands.append(
            rrb.Spatial3DView(
                origin=f"world/robot/{side}_hand_mount",
                name=f"{side} hand close-up",
                contents=["+ world/robot/**", "+ world/tactile/**", "+ world/objects/**"],
                eye_controls=rrb.EyeControls3D(position=eye_H, look_target=target_H, eye_up=-palm),
                background=[40, 44, 46],
                line_grid=False,
            )
        )

    return dict(
        hands=hands,
        state=view(
            "robot (state), fingertip forces as arrows",
            ["+ world/robot/**", "+ world/tactile/**", "+ world/objects/**", "+ world/room/**"],
        ),
        action=view("state + action ghost (orange)", ["+ world/robot/**", "+ world/action/**", "+ world/objects/**"]),
    )
