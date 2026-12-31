# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Furniture and objects of a scene's room, the background USD that its task scenes share.

Every movable room prim is furniture or an object. Furniture is a block's floor-standing pieces and everything fixed
to them: listed fixtures and whatever rests on a piece off its declared surfaces (items in drawers or cabinets, a
hanging pan). A block moves as one rigid unit, or stays where it is when it is fixed (built-in cabinets). Objects
rest on a declared surface of the furniture, such as a table top or a shelf board, and may go to any surface;
whatever rests on an object (a lid, mugs on a mug tree, cutlery on a placemat) moves with it as one object group.

All poses are in the room frame R, the frame of the room USD's default prim. It is the scene frame E of every scene,
whose room asset must sit at the scene origin (see room_asset). Matrices are 4x4 in USD's row-vector convention: a
point p maps to ``[p, 1] @ M``.
"""

from __future__ import annotations

import fnmatch
import json
import numpy as np
import yaml
from dataclasses import dataclass, field
from pathlib import Path

SIDE_NORMALS = {
    "positive_x": np.array([1.0, 0.0]),
    "negative_x": np.array([-1.0, 0.0]),
    "positive_y": np.array([0.0, 1.0]),
    "negative_y": np.array([0.0, -1.0]),
}
FLOOR_Z_M = 0.06
"""Prims whose bottom is below this height stand on the floor."""
FLAT_M = 0.05
"""Prims thinner than this (rugs, placemats) reserve no floor space and count as flat supports."""
SUPPORT_MARGIN_M = 0.03
"""XY margin within which an item's centre counts as above a support."""
SUPPORT_TOP_M = 0.08
"""Height above a support's top within which an item's bottom counts as resting on it."""
SURFACE_BELOW_M = 0.05
"""Depth below a surface within which an item's bottom still counts as resting on it (meshes sink slightly)."""
INSIDE_M = 0.01
"""Height above an item's bottom from which another item's bottom counts as resting on or in it."""
ORIGIN_ABOVE_TOP_M = 0.3
"""Height above a support's top within which an object's origin, often mid-body, counts as resting on it."""
DEFAULT_WALL_GAP_M = 0.02
"""Gap between a block's back and its wall when the specification gives no wall_gap_m."""
DEFAULT_ROBOT_CLEARANCE_M = 0.35
"""Half side of the square kept free around a robot start when the specification gives no robot_clearance_m."""
FLOOR_ITEM_REACH_M = 0.35
"""Largest XY gap between a floor item and the piece whose block takes it."""
ROBOT_REACH_M = 1.5
"""Largest XY gap between a robot start and the block it moves with."""
SURFACE_FACE_M = 0.015
"""Height band about a surface's declared height within which upward mesh faces belong to it."""
SPAN_MARGIN_M = 0.02
"""How far short of a surface's edges a face above may end and still count as spanning it."""

BOX_CORNERS = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)], dtype=float)
BOX_TRIANGLES = np.array(
    [[1, 5, 7], [1, 7, 3], [0, 2, 6], [0, 6, 4], [0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1]]
    + [[2, 3, 7], [2, 7, 6]]
)
"""Triangles of the box BOX_CORNERS spans, wound so that their normals point out of it."""


@dataclass
class RoomPrim:
    """A movable room prim with its bounds and transforms in the room frame."""

    path: str
    """Path below the room's default prim, for example ``Background/desk``."""
    corners: np.ndarray
    """The eight corners of the prim's oriented bounding box; all at its origin when it has no geometry."""
    M_R_P: np.ndarray
    """Prim-to-room transform."""
    M_R_parent: np.ndarray
    """Transform of the prim's parent into the room frame."""

    @property
    def name(self) -> str:
        return self.path.rsplit("/", 1)[-1]

    @property
    def lo(self) -> np.ndarray:
        return self.corners.min(axis=0)

    @property
    def hi(self) -> np.ndarray:
        return self.corners.max(axis=0)


@dataclass
class Wall:
    """A wall plane and the direction from it into the room."""

    name: str
    axis: int
    """0 for a wall at constant x, 1 for constant y."""
    coord: float
    interior: str
    """Arena side name of the room interior relative to the wall, for example ``negative_x``."""

    @property
    def back(self) -> np.ndarray:
        """XY direction from the room towards the wall."""
        return -SIDE_NORMALS[self.interior]


@dataclass
class Block:
    """Floor-standing pieces that move together, with the furniture items fixed to them."""

    name: str
    pieces: list[str]
    walls: list[str]
    members: list[str] = field(default_factory=list)
    """Paths of every prim the block moves: its pieces and the furniture items resting on or in them."""
    lo: np.ndarray | None = None
    hi: np.ndarray | None = None
    """XY footprint in the room frame at the nominal layout, including the robot starts that move with it."""
    height: float = 0.0
    nominal_wall: str | None = None
    """Wall the block's back faces in the nominal layout; None for a free-standing or fixed block."""
    fixed: bool = False
    """Whether the block keeps its pose in every layout, such as built-in cabinets; only its objects move."""

    @property
    def pivot(self) -> np.ndarray:
        """XY point the block rotates about: the centre of its nominal footprint."""
        return (self.lo + self.hi) / 2


@dataclass
class Surface:
    """A horizontal furniture surface that objects may rest on, at the nominal layout."""

    name: str
    prim: str
    """Path of the furniture prim offering the surface."""
    z: float
    """Height of the surface."""
    lo: np.ndarray
    hi: np.ndarray
    """XY extent of the surface's mesh faces."""
    headroom: float
    """Free height above the surface: up to the board above it, else the specification's open_headroom_m."""

    @property
    def area(self) -> float:
        return float(np.prod(self.hi - self.lo))


@dataclass
class GroupSpec:
    """Specification of objects that move as one unit, or of rules for single objects."""

    name: str
    members: list[str]
    """Prim or asset name patterns (fnmatch)."""
    yaw: str = "random"
    """``random`` turns the group freely; ``aligned`` turns it with the furniture it goes to."""
    surfaces: list[str] | None = None
    """Surface name patterns the group may go to; any surface when None."""


@dataclass
class ObjectGroup:
    """Objects that move as one unit: one resting on a surface and everything resting on it."""

    name: str
    members: list[str]
    """Item keys: room prim paths, or ``asset:<name>`` for scene assets with their own USD."""
    surface: str
    """Surface the group rests on."""
    yaw: str = "random"
    surfaces: list[str] | None = None


@dataclass
class Arrangement:
    """How the items of a room or scene rest: as furniture of a block, or in an object group on a surface."""

    block_of: dict[str, str]
    """Block of each furniture item, pieces included."""
    groups: dict[str, ObjectGroup]
    group_of: dict[str, str]
    """Group of each object key."""
    unassigned: list[str]
    """Items on no furniture, such as the rug; they keep their pose."""


@dataclass
class Room:
    """A scene's room as a layout problem."""

    usd_path: Path
    default_prim: str
    prims: dict[str, RoomPrim]
    walls: dict[str, Wall]
    lo: np.ndarray
    hi: np.ndarray
    """XY bounds of the interior: between the walls, else around the movable prims and robot starts."""
    blocks: dict[str, Block]
    unassigned: list[str]
    """Movable prims that belong to no block and no object group, and keep their pose."""
    wall_gap_m: float
    robot_clearance_m: float
    surfaces: dict[str, Surface] = field(default_factory=dict)
    fixtures: list[str] = field(default_factory=list)
    """Name patterns (fnmatch) of items that are furniture although they rest on a surface, such as the fridge on
    the counter or the book rows on the bookcases; they keep their place on their furniture."""
    group_specs: list[GroupSpec] = field(default_factory=list)
    arrangement: Arrangement | None = None
    """Arrangement of the room as recorded."""
    object_yaw: str = "random"
    """Yaw rule of the object groups no group specification covers: ``random`` or ``aligned``."""
    fill: float = 0.5
    """Fraction of a surface's free area that the object groups drawn for it may cover."""
    low_obstacle_columns: bool = True
    """Whether low obstacles on a surface (towels, placemats) keep out a column above them in Arena problems."""

    def block_of_path(self, path: str) -> str | None:
        """Return the block that carries the prim at ``path`` or its nearest movable ancestor at the nominal layout.

        An object belongs to the block of the surface it rests on.
        """
        key = self.prim_key(path)
        if key is None or self.arrangement is None:
            return None
        if key in self.arrangement.block_of:
            return self.arrangement.block_of[key]
        group = self.arrangement.group_of.get(key)
        return None if group is None else self.surface_block(self.arrangement.groups[group].surface)

    def prim_key(self, path: str) -> str | None:
        """Return the movable prim at ``path`` or its nearest movable ancestor."""
        while path:
            if path in self.prims:
                return path
            path = path.rpartition("/")[0]
        return None

    def surface_block(self, surface: str) -> str:
        """Return the block that carries a surface's furniture prim."""
        return self.arrangement.block_of[self.surfaces[surface].prim]

    def block_of_point(self, point: np.ndarray) -> str | None:
        """Return the block whose pieces support a point, for example an object's origin."""
        return _piece_block(self, point[:2], point[2], point[:2], point[:2], top_margin=ORIGIN_ABOVE_TOP_M)

    def obstacles(self) -> list[RoomPrim]:
        """Floor-standing prims that belong to no block."""
        return [
            self.prims[path]
            for path in self.unassigned
            if self.prims[path].lo[2] < FLOOR_Z_M and self.prims[path].hi[2] - self.prims[path].lo[2] > FLAT_M
        ]


def pose_matrix(t: list[float], q_wxyz: list[float]) -> np.ndarray:
    """Return the row-vector transform of a translation and a w-first quaternion."""
    from scipy.spatial.transform import Rotation

    w, x, y, z = q_wxyz
    M = np.eye(4)
    M[:3, :3] = Rotation.from_quat([x, y, z, w]).as_matrix().T
    M[3, :3] = t
    return M


def matrix_pose(M: np.ndarray) -> tuple[list[float], list[float]]:
    """Return the translation and w-first quaternion of a rigid row-vector transform."""
    from scipy.spatial.transform import Rotation

    x, y, z, w = Rotation.from_matrix(M[:3, :3].T).as_quat()
    return [float(v) for v in M[3, :3]], [float(w), float(x), float(y), float(z)]


def rigid(M: np.ndarray) -> np.ndarray:
    """Return a row-vector transform without its scale."""
    R = M.copy()
    R[:3, :3] /= np.linalg.norm(R[:3, :3], axis=1, keepdims=True)
    return R


def box_corners(lo, hi) -> np.ndarray:
    """Return the eight corners of an axis-aligned box."""
    lo, hi = np.asarray(lo, dtype=float), np.asarray(hi, dtype=float)
    return lo + BOX_CORNERS * (hi - lo)


def transform_points(points: np.ndarray, M: np.ndarray) -> np.ndarray:
    """Return points mapped by a row-vector transform."""
    return (np.c_[points, np.ones(len(points))] @ M)[:, :3]


def load_spec(path: Path | str) -> dict:
    """Return a scene layout specification with its file references resolved against the specification's directory.

    ``room`` becomes the absolute path of the room USD, ``scenes`` a list of glob patterns of the task scenes and
    ``room_scene`` the absolute path of the whole-room scene, or None when the specification names none.
    """
    path = Path(path).resolve()
    spec = yaml.safe_load(path.read_text())
    spec["path"] = str(path)
    spec["room"] = str((path.parent / spec["room"]).resolve())
    scenes = spec.get("scenes") or []
    spec["scenes"] = [scenes] if isinstance(scenes, str) else list(scenes)
    spec["room_scene"] = str((path.parent / spec["room_scene"]).resolve()) if spec.get("room_scene") else None
    return spec


def scene_id(path: Path, scene: dict) -> str:
    """Return a scene's task ID: its ``task.id``, else the scene file's stem."""
    return str((scene.get("task") or {}).get("id") or path.stem)


def task_scenes(spec: dict) -> dict[str, Path]:
    """Return the scene file of each task by task ID (see scene_id), from the specification's ``scenes`` patterns.

    The patterns are relative to the specification's directory; the whole-room scene is not a task scene.
    """
    directory = Path(spec["path"]).parent
    paths = sorted({path.resolve() for pattern in spec["scenes"] for path in directory.glob(pattern)})
    scenes: dict[str, Path] = {}
    for path in paths:
        if spec["room_scene"] and path == Path(spec["room_scene"]):
            continue
        task = scene_id(path, json.loads(path.read_text()))
        assert task not in scenes, f"Scenes {scenes.get(task)} and {path} share the task ID {task}"
        scenes[task] = path
    return scenes


def room_asset(scene: dict, usd_path: Path | str) -> str:
    """Return the name of the scene asset that loads the room USD; the scene's file references must be absolute.

    The layout works in the room frame, so the asset must sit at the scene origin without rotation or scale.
    """
    usd_path = Path(usd_path).resolve()
    names = [
        asset["name"]
        for asset in scene["assets"]
        if asset.get("parent_id") is None
        and asset.get("usd_path")
        and Path(asset["usd_path"]).is_absolute()
        and Path(asset["usd_path"]).resolve() == usd_path
    ]
    assert (
        len(names) == 1
    ), f"The scene must load the room {usd_path} as exactly one asset, with absolute file references, found {names}"
    asset = next(asset for asset in scene["assets"] if asset["name"] == names[0])
    identity = (
        np.allclose(asset.get("t_E_O") or [0.0, 0.0, 0.0], 0.0)
        and np.allclose(np.abs(asset.get("q_E_O") or [1.0, 0.0, 0.0, 0.0]), [1.0, 0.0, 0.0, 0.0])
        and np.allclose(asset.get("scale") or [1.0, 1.0, 1.0], 1.0)
    )
    assert identity, (
        f"Room asset {names[0]} has t_E_O={asset.get('t_E_O')}, q_E_O={asset.get('q_E_O')} and"
        f" scale={asset.get('scale')}; scene layouts need the room at the scene origin without rotation or scale"
    )
    return names[0]


def load_room(spec: dict, scenes: dict[str, dict] | None = None) -> Room:
    """Read the room's movable prims, group the furniture into the specification's blocks and find its surfaces.

    The room's prims are the children of its default prim, and of the specification's ``containers`` in their place.

    Args:
        spec: Specification from load_spec.
        scenes: Task scene of each task, with absolute file references (see load_scenes); each task's robot start
            moves with its block (see robot_block), whose footprint then keeps a square of ``robot_clearance_m``
            around the start free.
    """
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(spec["room"])
    root = stage.GetDefaultPrim()
    cache = UsdGeom.BBoxCache(
        Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy]
    )
    xforms = UsdGeom.XformCache()
    M_root_inv = np.linalg.inv(np.array(xforms.GetLocalToWorldTransform(root)))
    structure = set(spec.get("structure") or [])
    containers = list(spec.get("containers") or [])

    def room_prim(prim) -> RoomPrim:
        path = str(prim.GetPath().MakeRelativePath(root.GetPath()))
        M_R_P = np.array(xforms.GetLocalToWorldTransform(prim)) @ M_root_inv
        M_R_parent = np.array(xforms.GetLocalToWorldTransform(prim.GetParent())) @ M_root_inv
        bound = cache.ComputeWorldBound(prim)
        box = bound.GetRange()
        if box.IsEmpty():
            corners = np.repeat(M_R_P[3:, :3], 8, axis=0)
        else:
            corners = transform_points(
                box_corners(box.GetMin(), box.GetMax()), np.array(bound.GetMatrix()) @ M_root_inv
            )
        return RoomPrim(path, corners, M_R_P, M_R_parent)

    def relative(prim) -> str:
        return str(prim.GetPath().MakeRelativePath(root.GetPath()))

    # Movable prims: children of the room and of its containers, except the containers and the structure.
    candidates = [child for child in root.GetChildren() if relative(child) not in containers]
    for container in containers:
        prim = stage.GetPrimAtPath(root.GetPath().AppendPath(container))
        assert prim.IsValid(), f"Container {container} is no prim of {spec['room']}"
        candidates += [child for child in prim.GetChildren() if relative(child) not in containers]
    prims = {}
    for prim in candidates:
        item = room_prim(prim)
        if item.path not in structure and prim.IsA(UsdGeom.Xformable):
            prims[item.path] = item

    walls = {}
    for name, wall in (spec.get("walls") or {}).items():
        bounds = room_prim(stage.GetPrimAtPath(root.GetPath().AppendPath(wall["prim"])))
        axis = int(np.argmin((bounds.hi - bounds.lo)[:2]))
        walls[name] = Wall(name, axis, float(bounds.lo[axis]), wall["interior"])

    by_name = {}
    for path in prims:
        by_name.setdefault(path.rsplit("/", 1)[-1], []).append(path)

    def unique(name: str, what: str) -> str:
        if name in prims:
            return name
        paths = by_name.get(name, [])
        assert len(paths) == 1, f"{what}: {name} matches {paths or 'no room prim'}"
        return paths[0]

    blocks = {}
    for name, entry in (spec.get("blocks") or {}).items():
        pieces = [unique(piece, f"Block {name}") for piece in entry["pieces"]]
        fixed = bool(entry.get("fixed", False))
        blocks[name] = Block(name, pieces, list(entry.get("walls", [])), members=list(pieces), fixed=fixed)
        assert not (fixed and blocks[name].walls), f"Block {name}: a fixed block takes no walls"
        unknown = set(blocks[name].walls) - set(walls)
        assert not unknown, f"Block {name}: unknown walls {sorted(unknown)}"
    if walls:
        lo = np.array([min(w.coord for w in walls.values() if w.axis == a) for a in (0, 1)])
        hi = np.array([max(w.coord for w in walls.values() if w.axis == a) for a in (0, 1)])
    else:
        movable = [name for name, block in blocks.items() if not block.fixed]
        assert not movable, f"Blocks {movable} need the room's walls; give walls or make the blocks fixed"
        clearance = float(spec.get("robot_clearance_m", DEFAULT_ROBOT_CLEARANCE_M))
        points = [prim.corners[:, :2] for prim in prims.values()]
        for scene in (scenes or {}).values():
            if "robot" in scene:
                xy = np.asarray(scene["robot"]["t_E_B"][:2], dtype=float)
                points.append(np.array([xy - clearance, xy + clearance]))
        lo, hi = np.vstack(points).min(axis=0), np.vstack(points).max(axis=0)
    surfaces = {}
    for name, entry in (spec.get("surfaces") or {}).items():
        path = unique(entry["prim"], f"Surface {name}")
        surfaces[name] = _mesh_surface(
            stage,
            root,
            M_root_inv,
            name,
            path,
            float(entry["z"]),
            float(spec.get("open_headroom_m", 0.5)),
            entry.get("x"),
            entry.get("y"),
        )

    room = Room(
        Path(spec["room"]),
        str(root.GetPath()),
        prims,
        walls,
        lo,
        hi,
        blocks,
        [],
        float(spec.get("wall_gap_m", DEFAULT_WALL_GAP_M)),
        float(spec.get("robot_clearance_m", DEFAULT_ROBOT_CLEARANCE_M)),
        surfaces,
        list(spec.get("fixtures") or []),
        [
            GroupSpec(name, list(entry["members"]), entry.get("yaw", "random"), entry.get("surfaces"))
            for name, entry in (spec.get("object_groups") or {}).items()
        ],
        object_yaw=spec.get("object_yaw", "random"),
        fill=float(spec.get("fill", 0.5)),
        low_obstacle_columns=bool(spec.get("low_obstacle_columns", True)),
    )
    assert room.object_yaw in ("random", "aligned"), f"object_yaw must be random or aligned, not {room.object_yaw}"
    for pattern in room.fixtures:
        assert any(_matches(path, [pattern]) for path in prims), f"Fixture {pattern} matches no room prim"
    room.arrangement = arrange(room, {path: (prim.lo, prim.hi) for path, prim in prims.items()})
    for path, block in room.arrangement.block_of.items():
        if path not in blocks[block].pieces:
            blocks[block].members.append(path)
    room.unassigned = list(room.arrangement.unassigned)
    for name, surface in surfaces.items():
        assert surface.prim in room.arrangement.block_of, f"Surface {name}: {surface.prim} is not furniture"

    starts = {}
    for scene in (scenes or {}).values():
        block = robot_block(room, scene)
        if block is not None:
            starts.setdefault(block, []).append(np.asarray(scene["robot"]["t_E_B"][:2], dtype=float))
    for block in blocks.values():
        footprint = [prims[p] for p in block.members if prims[p].hi[2] - prims[p].lo[2] >= FLAT_M]
        block.lo = np.maximum(np.min([p.lo[:2] for p in footprint], axis=0), lo)
        block.hi = np.minimum(np.max([p.hi[:2] for p in footprint], axis=0), hi)
        block.height = float(max(p.hi[2] for p in footprint))
        for xy in starts.get(block.name, []):
            block.lo = np.maximum(np.minimum(block.lo, xy - room.robot_clearance_m), lo)
            block.hi = np.minimum(np.maximum(block.hi, xy + room.robot_clearance_m), hi)
        block.nominal_wall = _nominal_wall(room, block)
    return room


def _mesh_surface(
    stage,
    root,
    M_root_inv,
    name: str,
    path: str,
    z: float,
    open_headroom: float,
    x_range: list[float] | None = None,
    y_range: list[float] | None = None,
) -> Surface:
    """Return the surface of a prim's upward mesh faces near height ``z`` and the free height above them.

    Faces come from meshes and from the boxes of visible implicit prims (cubes, cylinders); implicit colliders of
    guide purpose duplicate the visible geometry and are left out. ``x_range`` and ``y_range`` limit the surface to
    a part of those faces in the room frame, for example one side of a sink or the open bay of a cabinet run.
    """
    from pxr import Usd, UsdGeom

    xforms = UsdGeom.XformCache()
    triangles = []
    for prim in Usd.PrimRange(stage.GetPrimAtPath(root.GetPath().AppendPath(path))):
        if prim.IsA(UsdGeom.Gprim) and not prim.IsA(UsdGeom.Mesh):
            if UsdGeom.Imageable(prim).ComputePurpose() == UsdGeom.Tokens.guide:
                continue
            extent = UsdGeom.Boundable.ComputeExtentFromPlugins(UsdGeom.Boundable(prim), Usd.TimeCode.Default())
            if not extent:
                continue
            M = np.array(xforms.GetLocalToWorldTransform(prim)) @ M_root_inv
            corners = transform_points(box_corners(extent[0], extent[1]), M)
            faces = BOX_TRIANGLES if np.linalg.det(M[:3, :3]) > 0 else BOX_TRIANGLES[:, ::-1]
            triangles += list(corners[faces])
            continue
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mesh = UsdGeom.Mesh(prim)
        points = np.array(mesh.GetPointsAttr().Get() or [], dtype=float)
        if len(points) == 0:
            continue
        points = transform_points(points, np.array(xforms.GetLocalToWorldTransform(prim)) @ M_root_inv)
        indices = np.array(mesh.GetFaceVertexIndicesAttr().Get())
        start = 0
        for count in mesh.GetFaceVertexCountsAttr().Get():
            face = indices[start : start + count]
            start += count
            triangles += [points[[face[0], face[k], face[k + 1]]] for k in range(1, count - 1)]
    triangles = np.array(triangles)
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    nz = normals[:, 2] / np.maximum(lengths, 1e-12)
    heights = triangles[:, :, 2].mean(axis=1)
    top = (nz > 0.95) & (lengths > 1e-9) & (np.abs(heights - z) < SURFACE_FACE_M)
    limit_lo = np.array([x_range[0] if x_range else -np.inf, y_range[0] if y_range else -np.inf])
    limit_hi = np.array([x_range[1] if x_range else np.inf, y_range[1] if y_range else np.inf])
    top &= np.all((triangles[:, :, :2].min(axis=1) < limit_hi) & (triangles[:, :, :2].max(axis=1) > limit_lo), axis=1)
    assert top.any(), f"Surface {name}: {path} has no upward faces at z={z} within x={x_range}, y={y_range}"
    points = triangles[top].reshape(-1, 3)
    lo = np.maximum(points[:, :2].min(axis=0), limit_lo)
    hi = np.minimum(points[:, :2].max(axis=0), limit_hi)
    # The highest face in the band, so objects clear an uneven top such as a mattress.
    z = float(points[:, 2].max())
    # Faces above centred over the surface, and boards that span it, such as the ceiling of a cabinet run.
    centers = triangles.mean(axis=1)
    over = np.all((centers[:, :2] > lo) & (centers[:, :2] < hi), axis=1)
    over |= np.all(
        (triangles[:, :, :2].min(axis=1) <= lo + SPAN_MARGIN_M)
        & (triangles[:, :, :2].max(axis=1) >= hi - SPAN_MARGIN_M),
        axis=1,
    )
    above = (nz < -0.95) & (heights > z + 0.005) & over
    headroom = float(heights[above].min() - z) if above.any() else open_headroom
    return Surface(name, path, z, lo, hi, headroom)


def arrange(room: Room, boxes: dict[str, tuple[np.ndarray, np.ndarray]]) -> Arrangement:
    """Return how items rest, from their bounds.

    Args:
        room: Room with its blocks, surfaces, fixtures and object group specifications.
        boxes: Axis-aligned bounds of each item: room prim paths, and ``asset:<name>`` keys for scene assets with
            their own USD.

    Returns:
        Each item as furniture of a block (pieces, fixtures, items on pieces off their surfaces and everything on
        those), in an object group (an object on a surface and everything on it, merged by the group
        specifications), or unassigned.
    """
    pieces = {path: block.name for block in room.blocks.values() for path in block.pieces}
    supports = {key: _support(room, key, boxes, pieces) for key in boxes if key not in pieces}
    kinds: dict[str, tuple[str, str] | None] = dict.fromkeys(pieces)
    for path, block in pieces.items():
        kinds[path] = ("block", block)

    def kind(key: str, seen: frozenset) -> tuple[str, str] | None:
        if key in kinds:
            return kinds[key]
        support = supports[key]
        if support is None or key in seen:
            result = None
        elif support[0] == "block":
            result = support
        elif support[0] == "surface":
            prim = room.surfaces[support[1]].prim
            surface_kind = kind(prim, seen | {key}) if prim in boxes else None
            if _matches(key, room.fixtures):
                result = surface_kind
            else:
                result = ("group", key)
        else:
            result = kind(support[1], seen | {key})
        kinds[key] = result
        return result

    for key in boxes:
        kind(key, frozenset())
    block_of = {key: value[1] for key, value in kinds.items() if value and value[0] == "block"}
    roots = {key: value[1] for key, value in kinds.items() if value and value[0] == "group"}
    # Merge the roots of each specified group, and give single objects their rules.
    names = {root: root for root in set(roots.values())}
    rules = {}
    for spec in room.group_specs:
        matched = sorted({root for key, root in roots.items() if _matches(key, spec.members)})
        for root in matched:
            names[root] = spec.name if len(spec.members) > 1 or len(matched) > 1 else root
            rules[names[root]] = spec
    groups: dict[str, ObjectGroup] = {}
    group_of = {}
    for key in sorted(roots):
        name = names[roots[key]]
        group_of[key] = name
        if name not in groups:
            rule = rules.get(name)
            groups[name] = ObjectGroup(
                name,
                [],
                supports[roots[key]][1],
                rule.yaw if rule else room.object_yaw,
                rule.surfaces if rule else None,
            )
        groups[name].members.append(key)
    unassigned = sorted(key for key, value in kinds.items() if value is None)
    return Arrangement(block_of, groups, group_of, unassigned)


def _matches(key: str, patterns: list[str]) -> bool:
    """Return whether an item key's name matches any of the name patterns."""
    name = key.split(":", 1)[-1].rsplit("/", 1)[-1]
    return any(fnmatch.fnmatchcase(name, pattern) for pattern in patterns)


def _support(room: Room, key: str, boxes: dict, pieces: dict[str, str]) -> tuple[str, str] | None:
    """Return what an item rests on: ``("item", key)``, ``("surface", name)``, ``("block", name)`` or None.

    The smallest item it rests on or in wins, then the smallest surface, then the smallest piece, then a piece
    below it by up to ORIGIN_ABOVE_TOP_M; a floor item takes the block of the nearest piece. Furniture offering a
    surface, such as a mattress, supports only through its surfaces.
    """
    lo, hi = boxes[key]
    center = (lo + hi) / 2
    area = float(np.prod(hi[:2] - lo[:2]))
    best = None
    surface_prims = {surface.prim for surface in room.surfaces.values()}
    for other, (other_lo, other_hi) in boxes.items():
        if other == key or other in pieces or other in surface_prims:
            continue
        other_area = float(np.prod(other_hi[:2] - other_lo[:2]))
        if _rests_on_item(lo, hi, center, area, other_lo, other_hi, other_area):
            if best is None or other_area < best[0]:
                best = (other_area, other)
    if best is not None:
        return ("item", best[1])
    for name, surface in room.surfaces.items():
        inside = np.all(center[:2] >= surface.lo - SUPPORT_MARGIN_M) and np.all(
            center[:2] <= surface.hi + SUPPORT_MARGIN_M
        )
        if inside and surface.z - SURFACE_BELOW_M <= lo[2] <= surface.z + SUPPORT_TOP_M:
            if best is None or surface.area < best[0]:
                best = (surface.area, name)
    if best is not None:
        return ("surface", best[1])
    flat = hi[2] - lo[2] < FLAT_M
    bounds = [(p, boxes.get(p)) for p in pieces]
    block = _piece_block(room, center[:2], lo[2], lo[:2], hi[:2], flat, pieces=bounds)
    if block is None and not flat:
        # Held above its furniture, such as a pepper mill posed over a pan.
        block = _piece_block(room, center[:2], lo[2], lo[:2], hi[:2], top_margin=ORIGIN_ABOVE_TOP_M, pieces=bounds)
    return None if block is None else ("block", block)


def _rests_on_item(lo, hi, center, area, other_lo, other_hi, other_area) -> bool:
    """Return whether an item rests on or in another: above its bottom, or within its larger footprint.

    A support is at least half the item's footprint, so a box does not rest on the bulb inside it.
    """
    inside = np.all(center[:2] >= other_lo[:2] - SUPPORT_MARGIN_M) and np.all(
        center[:2] <= other_hi[:2] + SUPPORT_MARGIN_M
    )
    if not inside or lo[2] > other_hi[2] + SUPPORT_TOP_M or other_area < 0.5 * area:
        return False
    if lo[2] >= other_lo[2] + INSIDE_M:
        return True
    contained = np.all(lo[:2] >= other_lo[:2] - 0.01) and np.all(hi[:2] <= other_hi[:2] + 0.01)
    return bool(contained and lo[2] >= other_lo[2] - 0.02 and other_area > area)


def _piece_block(
    room: Room,
    center_xy,
    bottom_z,
    lo_xy,
    hi_xy,
    flat: bool = False,
    top_margin: float = SUPPORT_TOP_M,
    pieces: list[tuple[str, tuple | None]] | None = None,
) -> str | None:
    """Return the block of the smallest piece an item rests on or in, or of the piece next to a floor item.

    A flat floor item, such as a rug, stays where it is: furniture may stand on it. ``top_margin`` is how far above
    a piece's top ``bottom_z`` may lie. ``pieces`` gives piece bounds other than the room's.
    """
    block_by_piece = {path: block.name for block in room.blocks.values() for path in block.pieces}
    if pieces is None:
        pieces = [(path, None) for path in block_by_piece]
    bounds = [(path, box if box is not None else (room.prims[path].lo, room.prims[path].hi)) for path, box in pieces]
    best = None
    for path, (lo, hi) in bounds:
        inside = np.all(center_xy >= lo[:2] - SUPPORT_MARGIN_M) and np.all(center_xy <= hi[:2] + SUPPORT_MARGIN_M)
        if inside and lo[2] - 0.02 <= bottom_z <= hi[2] + top_margin:
            area = float(np.prod(hi[:2] - lo[:2]))
            if best is None or area < best[0]:
                best = (area, block_by_piece[path])
    if best is not None:
        return best[1]
    if bottom_z >= FLOOR_Z_M or flat:
        return None
    nearest = None
    for path, (lo, hi) in bounds:
        gap = float(np.linalg.norm(np.maximum(0.0, np.maximum(lo[:2] - hi_xy, lo_xy - hi[:2]))))
        if gap <= FLOOR_ITEM_REACH_M and (nearest is None or gap < nearest[0]):
            nearest = (gap, block_by_piece[path])
    return None if nearest is None else nearest[1]


def robot_block(room: Room, scene: dict) -> str | None:
    """Return the block a task's robot start moves with; the scene's file references must be absolute.

    It is the nominal block of the first success-condition object that a block carries (see success_objects, then
    in_place_objects), so a robot stays at the furniture it works at even when its objects go elsewhere; a task
    without one takes the nearest block within reach of its start.
    """
    assets = {asset["name"]: asset for asset in scene["assets"]}
    room_name = room_asset(scene, room.usd_path)
    success = scene["task"]["success"]
    for name in success_objects(success) + in_place_objects(success):
        block = asset_block(room, assets.get(name), room_name)
        if block is not None:
            return block
    xy = np.asarray(scene["robot"]["t_E_B"][:2], dtype=float)
    nearest = None
    for block in room.blocks.values():
        for path in block.pieces:
            piece = room.prims[path]
            gap = float(np.linalg.norm(np.maximum(0.0, np.maximum(piece.lo[:2] - xy, xy - piece.hi[:2]))))
            if gap <= ROBOT_REACH_M and (nearest is None or gap < nearest[0]):
                nearest = (gap, block.name)
    return None if nearest is None else nearest[1]


def asset_block(room: Room, asset: dict | None, room_name: str) -> str | None:
    """Return the block carrying a scene asset at the nominal layout: by its room prim path, else by its origin.

    ``room_name`` is the name of the scene's room asset (see room_asset).
    """
    if asset is None:
        return None
    if asset.get("parent_id") == room_name and asset.get("prim_path"):
        block = room.block_of_path(asset["prim_path"])
        if block is not None or asset.get("t_E_O") is None:
            return block
    if asset.get("t_E_O") is not None:
        return room.block_of_point(np.asarray(asset["t_E_O"], dtype=float))
    return None


def success_objects(node, keys=("subject_name", "object_name", "subject_names", "receiver_name", "target_name")):
    """Return the object names a success condition refers to under ``keys``, in order."""
    names = []
    if isinstance(node, dict):
        for key in keys:
            value = node.get(key)
            for name in [value] if isinstance(value, str) else value or []:
                if name not in names:
                    names.append(name)
        for value in node.values():
            for name in success_objects(value, keys):
                if name not in names:
                    names.append(name)
    elif isinstance(node, list):
        for value in node:
            for name in success_objects(value, keys):
                if name not in names:
                    names.append(name)
    return names


def in_place_objects(success) -> list[str]:
    """Return the objects a success condition checks only by their own state, such as a pump whose joint it reads.

    They are named by an ``asset_cfg`` and by none of success_objects's keys: the robot works at them where they are.
    """
    names = []

    def visit(node) -> None:
        if isinstance(node, dict):
            asset_cfg = node.get("asset_cfg")
            name = asset_cfg.get("name") if isinstance(asset_cfg, dict) else None
            if isinstance(name, str) and name not in names:
                names.append(name)
            for value in node.values():
                visit(value)
        elif isinstance(node, list):
            for value in node:
                visit(value)

    visit(success)
    roles = set(success_objects(success))
    return [name for name in names if name not in roles]


def _nominal_wall(room: Room, block: Block) -> str | None:
    """Return the allowed wall nearest to a wall block's pieces at the nominal layout."""
    if not block.walls:
        return None
    pieces = [room.prims[p] for p in block.pieces]
    lo = np.min([p.lo[:2] for p in pieces], axis=0)
    hi = np.max([p.hi[:2] for p in pieces], axis=0)
    gaps = {}
    for name in block.walls:
        wall = room.walls[name]
        side = hi[wall.axis] if wall.back[wall.axis] > 0 else lo[wall.axis]
        gaps[name] = abs(wall.coord - side)
    name = min(gaps, key=gaps.get)
    assert gaps[name] < 0.5, f"Block {block.name} stands {gaps[name]:.2f} m from its nearest wall {name}"
    return name


def load_scenes(spec: dict, tasks: list[str] | None = None) -> dict[str, dict]:
    """Return the task scene of each task (see task_scenes), all by default, with absolute file references."""
    from scene_builder.paths import scene_with_absolute_paths

    scenes = {}
    for task, path in task_scenes(spec).items():
        if tasks is None or task in tasks:
            scenes[task] = scene_with_absolute_paths(json.loads(path.read_text()), path.parent)
            room_asset(scenes[task], spec["room"])
    return scenes


def load_room_scene(spec: dict) -> tuple[dict, Path | None]:
    """Return the whole-room scene with absolute file references, and its file.

    Without a ``room_scene`` in the specification it is the room USD alone, and has no file.
    """
    from scene_builder.paths import scene_with_absolute_paths

    if spec["room_scene"] is None:
        return {"light": {}, "assets": [{"name": "room", "type": "background", "usd_path": spec["room"]}]}, None
    path = Path(spec["room_scene"])
    scene = scene_with_absolute_paths(json.loads(path.read_text()), path.parent)
    room_asset(scene, spec["room"])
    return scene, path
