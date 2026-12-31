# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Turn a solved layout into a room USD layer and a scene per task, and a preview drawing."""

from __future__ import annotations

import copy
import fnmatch
import functools
import numpy as np
from dataclasses import dataclass, field
from pathlib import Path

from scene_builder.paths import scene_with_absolute_paths
from sharpa_d01.scene_layout.objects import GroupPlacement, SurfaceSolves, group_box, layout_surfaces, place_groups
from sharpa_d01.scene_layout.room import (
    Arrangement,
    Room,
    arrange,
    asset_block,
    box_corners,
    in_place_objects,
    matrix_pose,
    pose_matrix,
    rigid,
    robot_block,
    room_asset,
    success_objects,
    transform_points,
)
from sharpa_d01.scene_layout.solve import BlockPlacement, move_matrix, rotated_footprint

SUBJECT_KEYS = ("subject_name", "subject_names", "object_name")
RECEIVER_KEYS = ("receiver_name", "target_name")
UNPLACED_ROUNDS = 3


@dataclass
class SceneLayout:
    """A scene's items at a layout: where each item is and how it moves."""

    boxes: dict[str, tuple[np.ndarray, np.ndarray]]
    """Bounds of each item at the scene's poses, before the layout moves it."""
    deltas: dict[str, np.ndarray]
    """Transform from each room prim's recorded pose to its pose in the scene."""
    keys: dict[str, str | None]
    """Item key of each scene asset; None for an asset that is part of a larger item or has no bounds."""
    arrangement: Arrangement
    moves: dict[str, np.ndarray]
    """Room-frame move of each item."""
    placements: dict[str, GroupPlacement] = field(default_factory=dict)
    """Object groups that went to a surface."""
    anchored: list[str] = field(default_factory=list)
    """Object groups that stayed with their furniture: the task's receivers, and groups no surface took."""


def block_moves(room: Room, placements: dict[str, BlockPlacement]) -> dict[str, np.ndarray]:
    """Return each block's room-frame move from its nominal pose to its placement."""
    return {name: move_matrix(room.blocks[name], placement) for name, placement in placements.items()}


def block_yaws(placements: dict[str, BlockPlacement]) -> dict[str, float]:
    """Return each block's yaw in degrees."""
    return {name: placement.yaw_deg for name, placement in placements.items()}


@functools.cache
def _stage(path: str):
    from pxr import Usd

    return Usd.Stage.Open(path)


def _prim_matrix(room: Room, prim_path: str) -> np.ndarray:
    """Return the recorded room-frame transform of a prim below the room's default prim."""
    from pxr import UsdGeom

    stage = _stage(str(room.usd_path))
    prim = stage.GetPrimAtPath(f"{room.default_prim}/{prim_path}")
    root = stage.GetPrimAtPath(room.default_prim)
    cache = UsdGeom.XformCache()
    return np.array(cache.GetLocalToWorldTransform(prim)) @ np.linalg.inv(
        np.array(cache.GetLocalToWorldTransform(root))
    )


@functools.cache
def _asset_corners(usd_path: str) -> np.ndarray:
    """Return the corners of an asset file's default prim bounds in its own frame."""
    from pxr import Usd, UsdGeom

    stage = _stage(usd_path)
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    box = cache.ComputeUntransformedBound(stage.GetDefaultPrim()).ComputeAlignedRange()
    return np.zeros((8, 3)) if box.IsEmpty() else box_corners(box.GetMin(), box.GetMax())


def scene_items(room: Room, scene: dict) -> tuple[dict, dict, dict, set[str]]:
    """Return a scene's item bounds, room prim deltas and asset keys (see SceneLayout), and its intangible prims.

    Intangible prims are those the scene declares without collision or as visual only; nothing can rest on them.
    Paths must be absolute.
    """
    room_name = room_asset(scene, room.usd_path)
    deltas = {path: np.eye(4) for path in room.prims}
    disabled = set()
    intangible = set()
    keys: dict[str, str | None] = {}
    own = {}
    for asset in scene["assets"]:
        name = asset["name"]
        if name == room_name:
            continue
        if asset.get("parent_id") == room_name and asset.get("prim_path"):
            path = asset["prim_path"]
            key = room.prim_key(path)
            exact = key is not None and path in (key, f"{key}/Asset")
            keys[name] = key if exact else None
            if exact and asset.get("enabled") is False:
                disabled.add(key)
            elif exact and (asset.get("collision_enabled") is False or asset.get("type") == "visual"):
                intangible.add(key)
            elif exact and asset.get("t_E_O") is not None:
                # The asset's pose in the scene, as a move of its room prim from where the room records it.
                M_usd = rigid(_prim_matrix(room, path))
                deltas[key] = np.linalg.inv(M_usd) @ pose_matrix(asset["t_E_O"], asset["q_E_O"])
        elif asset.get("usd_path") and asset.get("t_E_O") is not None and asset.get("enabled", True):
            keys[name] = f"asset:{name}"
            M = pose_matrix(asset["t_E_O"], asset.get("q_E_O", [1.0, 0.0, 0.0, 0.0]))
            M[:3, :3] *= np.asarray(asset.get("scale") or [1.0, 1.0, 1.0])[:, None]
            own[keys[name]] = transform_points(_asset_corners(asset["usd_path"]), M)
        else:
            keys[name] = None
    boxes = {}
    for path, prim in room.prims.items():
        if path not in disabled:
            corners = transform_points(prim.corners, deltas[path])
            boxes[path] = (corners.min(axis=0), corners.max(axis=0))
    for key, corners in own.items():
        boxes[key] = (corners.min(axis=0), corners.max(axis=0))
    return boxes, deltas, keys, intangible


def arrange_scene(
    room: Room,
    placements: dict[str, BlockPlacement],
    scene: dict,
    seed: int | None,
    objects: str = "random",
    solves: SurfaceSolves | None = None,
) -> SceneLayout:
    """Return where every item of a scene goes in a layout.

    Furniture moves with its block. In ``random`` mode each object group goes to a surface of the furniture the
    scene has with collision (see place_groups), except the groups holding the task's receivers and the objects it
    works on in place (see in_place_objects), which stay with their furniture with the robot; a task's subjects do
    not go to its receivers' furniture. In ``furniture`` mode every group stays with its furniture.

    Args:
        room: Room with its blocks and surfaces.
        placements: Placement of each block.
        scene: Scene with absolute file references.
        seed: Layout seed.
        objects: ``random`` or ``furniture``.
        solves: Arena results to reuse across the scenes of the layout.
    """
    boxes, deltas, keys, intangible = scene_items(room, scene)
    arrangement = arrange(room, boxes)
    moves = block_moves(room, placements)
    item_moves = {key: np.eye(4) for key in boxes}
    for key, block in arrangement.block_of.items():
        item_moves[key] = moves[block]
    success = scene.get("task", {}).get("success", {})
    receivers = {keys.get(name) for name in success_objects(success, RECEIVER_KEYS) + in_place_objects(success)}
    receivers -= {None}
    subjects = {keys.get(name) for name in success_objects(success, SUBJECT_KEYS)} - {None}
    receiver_prims = {name for name in success_objects(success, RECEIVER_KEYS)}
    free, anchored = [], []
    for name, group in arrangement.groups.items():
        if objects == "random" and not receivers.intersection(group.members):
            free.append(name)
        else:
            anchored.append(name)
    layout = SceneLayout(boxes, deltas, keys, arrangement, item_moves, anchored=anchored)
    for name in anchored:
        for key in arrangement.groups[name].members:
            item_moves[key] = moves[room.surface_block(arrangement.groups[name].surface)]
    if not free:
        return layout

    # Furniture a scene leaves out, or keeps without collision, offers no surface.
    surfaces = {
        name: surface
        for name, surface in layout_surfaces(room, moves).items()
        if room.surfaces[name].prim in boxes and room.surfaces[name].prim not in intangible
    }
    yaws_by_block = block_yaws(placements)
    group_boxes = {}
    for name in free:
        group = arrangement.groups[name]
        allowed = [
            surface
            for surface in surfaces
            if (group.surfaces is None or any(fnmatch.fnmatchcase(surface, p) for p in group.surfaces))
            # A task's subjects start away from the furniture they go to.
            and not (
                subjects.intersection(group.members) and room.prims[room.surfaces[surface].prim].name in receiver_prims
            )
        ]
        yaws = None
        if group.yaw == "aligned":
            # Turn with the furniture it goes to, relative to the furniture it came from.
            source = yaws_by_block[room.surface_block(group.surface)]
            yaws = {surface: (yaws_by_block[room.surface_block(surface)] - source) % 360.0 for surface in allowed}
        group_boxes[name] = group_box(name, [boxes[key] for key in group.members], allowed, yaws)
    seed = 0 if seed is None else seed
    for _ in range(UNPLACED_ROUNDS):
        obstacles = []
        for key, box in boxes.items():
            if arrangement.group_of.get(key) in group_boxes:
                continue
            corners = transform_points(box_corners(*box), item_moves[key])
            obstacles.append((corners.min(axis=0), corners.max(axis=0)))
        placed, unplaced = place_groups(
            surfaces, list(group_boxes.values()), obstacles, seed, solves, room.fill, room.low_obstacle_columns
        )
        # Groups no surface took stay with their furniture and are obstacles for the others.
        for name in unplaced:
            del group_boxes[name]
            layout.anchored.append(name)
            for key in arrangement.groups[name].members:
                item_moves[key] = moves[room.surface_block(arrangement.groups[name].surface)]
        if not unplaced:
            break
    for name in set(group_boxes) - set(placed):
        layout.anchored.append(name)
        for key in arrangement.groups[name].members:
            item_moves[key] = moves[room.surface_block(arrangement.groups[name].surface)]
    layout.placements = placed
    for name, placement in placed.items():
        for key in arrangement.groups[name].members:
            item_moves[key] = placement.move
    return layout


def write_room_layer(room: Room, layout: SceneLayout | dict[str, np.ndarray], path: Path) -> None:
    """Write a USD layer over the room that poses every room prim that a scene's layout moves.

    ``layout`` may also be the block moves alone, which move the furniture with everything on it.
    """
    from pxr import Gf, Sdf, Usd, UsdGeom

    if isinstance(layout, dict):
        poses = {}
        for name, block in room.blocks.items():
            for member in block.members:
                poses[member] = room.prims[member].M_R_P @ layout[name]
        for group in room.arrangement.groups.values():
            for member in group.members:
                poses[member] = room.prims[member].M_R_P @ layout[room.surface_block(group.surface)]
    else:
        poses = {
            key: room.prims[key].M_R_P @ layout.deltas[key] @ layout.moves[key]
            for key in layout.boxes
            if key in room.prims and not np.allclose(layout.deltas[key] @ layout.moves[key], np.eye(4), atol=1e-9)
        }
    path.parent.mkdir(parents=True, exist_ok=True)
    layer = Sdf.Layer.CreateNew(str(path))
    layer.subLayerPaths.append(str(room.usd_path))
    stage = Usd.Stage.Open(layer)
    stage.SetDefaultPrim(stage.GetPrimAtPath(room.default_prim))
    root = Sdf.Path(room.default_prim)
    for key, M_R_P in sorted(poses.items()):
        prim = room.prims[key]
        local = M_R_P @ np.linalg.inv(prim.M_R_parent)
        xformable = UsdGeom.Xformable(stage.OverridePrim(root.AppendPath(key)))
        xformable.ClearXformOpOrder()
        xformable.AddTransformOp().Set(Gf.Matrix4d(local.tolist()))
    layer.Save()


def layout_scene(
    room: Room,
    placements: dict[str, BlockPlacement],
    scene: dict,
    scene_dir: Path,
    room_layer: Path,
    seed: int | None = None,
    objects: str = "random",
    solves: SurfaceSolves | None = None,
) -> tuple[dict, SceneLayout]:
    """Return a scene in a layout, and where its items went; writes the scene's room layer to ``room_layer``.

    Args:
        room: Room with its blocks and surfaces.
        placements: Placement of each block.
        scene: A scene that loads the room; a scene without a task or robot (the whole room) works too.
        scene_dir: Directory of the scene file, against which its relative paths resolve.
        room_layer: Path of the room layer to write for the scene.
        seed: Layout seed.
        objects: ``random`` to put the objects on random surfaces, ``furniture`` to keep them on their furniture.
        solves: Arena results to reuse across the scenes of the layout.

    Returns:
        The scene with absolute file references; the robot start and every explicit pose are moved with the items
        they belong to, and per-reset placement randomization is off for the objects that went to a new surface.
        Also the scene's layout.
    """
    scene = scene_with_absolute_paths(scene, scene_dir)
    room_name = room_asset(scene, room.usd_path)
    nominal_assets = {asset["name"]: copy.deepcopy(asset) for asset in scene["assets"]}
    block = robot_block(room, scene) if "robot" in scene and "task" in scene else None
    layout = arrange_scene(room, placements, scene, seed, objects, solves)
    write_room_layer(room, layout, room_layer)
    moves = block_moves(room, placements)
    for asset in scene["assets"]:
        if asset["name"] == room_name:
            asset["usd_path"] = str(room_layer)
            continue
        if asset.get("t_E_O") is None:
            continue
        key = layout.keys.get(asset["name"])
        if key is None and asset.get("prim_path"):
            key = room.prim_key(asset["prim_path"])
        if key is not None and key in layout.moves:
            M = layout.moves[key]
        else:
            carrier = asset_block(room, nominal_assets[asset["name"]], room_name)
            M = moves[carrier] if carrier is not None else np.eye(4)
        T = pose_matrix(asset["t_E_O"], asset["q_E_O"]) @ M
        asset["t_E_O"], asset["q_E_O"] = matrix_pose(T)
    if block is not None:
        robot = scene["robot"]
        T = pose_matrix(robot["t_E_B"], robot["q_E_B"]) @ moves[block]
        robot["t_E_B"], robot["q_E_B"] = matrix_pose(T)
        viewer = scene.get("viewer")
        if viewer:
            for key in ("eye", "lookat"):
                if key in viewer:
                    viewer[key] = [float(v) for v in (np.array([*viewer[key], 1.0]) @ moves[block])[:3]]
    moved = {
        name
        for name, key in layout.keys.items()
        if key is not None and layout.arrangement.group_of.get(key) in layout.placements
    }
    _stop_placement_randomization(scene, moved)
    return scene, layout


def _stop_placement_randomization(scene: dict, names: set[str]) -> None:
    """Turn off per-reset placement offsets of assets that went to a new surface, and of their followers."""
    randomization = scene.get("randomization")
    if not randomization or not names:
        return
    rules = randomization.get("placement", {})
    for name, rule in rules.items():
        if name in names or rule.get("follow") in names:
            rule["enabled"] = False
    groups = randomization.get("pose_groups", {})
    for group in list(groups):
        for choice, offsets in groups[group].items():
            groups[group][choice] = {
                name: offset
                for name, offset in offsets.items()
                if name not in names and offset.get("follow") not in names and rules.get(name, {}).get("enabled", True)
            }
        if not any(groups[group].values()):
            del groups[group]


def plot_layout(
    room: Room,
    placements: dict[str, BlockPlacement],
    scenes: dict[str, dict],
    path: Path,
    title: str = "",
    objects: SceneLayout | None = None,
    views: tuple[str, ...] = ("top",),
) -> None:
    """Draw the layout from above, and with ``front`` in ``views`` also from the front (along +y).

    The top view shows the walls, block footprints with their pieces, objects and each task's robot start; the front
    view shows the pieces, the surfaces and the objects at their heights, so stacked surfaces such as shelf boards
    can be told apart.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon, Rectangle

    unknown = set(views) - {"top", "front"}
    assert not unknown and "top" in views, f"Preview views must include top and be top or front, got {list(views)}"
    moves = block_moves(room, placements)
    colors = plt.get_cmap("tab10")
    span = room.hi - room.lo + 0.4
    if "front" in views:
        heights = [room.prims[p].hi[2] for block in room.blocks.values() for p in block.members]
        top_z = max(heights, default=1.0) + 0.2
        size = (12.0, 12.0 * (span[1] + top_z + 0.2) / span[0] + 1.2)
        fig, (ax, front) = plt.subplots(
            2, 1, figsize=size, sharex=True, gridspec_kw={"height_ratios": [span[1], top_z + 0.2]}
        )
    else:
        fig, ax = plt.subplots(figsize=(6, 11) if span[1] >= span[0] else (11, 6))
        front = None
    if room.walls:
        ax.add_patch(Rectangle(room.lo, *(room.hi - room.lo), fill=False, lw=2.5, color="0.2"))
    for index, (name, block) in enumerate(room.blocks.items()):
        color = colors(index % 10)
        placement = placements[name]
        lo, hi = rotated_footprint(block, placement.yaw_deg)
        origin = np.array(placement.xy) + lo
        ax.add_patch(Rectangle(origin, *(hi - lo), fill=True, alpha=0.12, color=color, lw=0))
        ax.add_patch(Rectangle(origin, *(hi - lo), fill=False, ls="--", lw=1, color=color))
        for piece in block.pieces:
            ax.add_patch(
                Polygon(_footprint(room.prims[piece].lo, room.prims[piece].hi, moves[name]), color=color, alpha=0.6)
            )
            if front is not None:
                corners = transform_points(room.prims[piece].corners, moves[name])
                lo_xz, hi_xz = corners[:, [0, 2]].min(axis=0), corners[:, [0, 2]].max(axis=0)
                front.add_patch(Rectangle(lo_xz, *(hi_xz - lo_xz), color=color, alpha=0.25, lw=0))
        wall = "fixed" if block.fixed else placement.wall
        label = name if wall is None else f"{name}\n({wall})"
        ax.text(*(origin + (hi - lo) / 2), label, ha="center", va="center", fontsize=8)
    if objects is not None:
        for name, group in objects.arrangement.groups.items():
            moved = name in objects.placements
            for key in group.members:
                lo, hi = objects.boxes[key]
                corners = _footprint(lo, hi, objects.moves[key])
                ax.add_patch(
                    Polygon(corners, fill=moved, facecolor="k", edgecolor="k", alpha=0.7 if moved else 0.4, lw=0.5)
                )
                if front is not None:
                    corners = transform_points(box_corners(lo, hi), objects.moves[key])
                    lo_xz, hi_xz = corners[:, [0, 2]].min(axis=0), corners[:, [0, 2]].max(axis=0)
                    front.add_patch(
                        Rectangle(
                            lo_xz,
                            *(hi_xz - lo_xz),
                            fill=moved,
                            facecolor="k",
                            edgecolor="k",
                            alpha=0.7 if moved else 0.4,
                            lw=0.5,
                        )
                    )
    for task, scene in sorted(scenes.items()):
        robot = scene.get("robot")
        if robot is None:
            continue
        T = pose_matrix(robot["t_E_B"], robot["q_E_B"])
        heading = T[0, :2]
        ax.arrow(*T[3, :2], *(0.25 * heading), head_width=0.08, color="k", length_includes_head=True)
        ax.text(*(T[3, :2] + 0.05), task, fontsize=6)
    ax.set_xlim(room.lo[0] - 0.2, room.hi[0] + 0.2)
    ax.set_ylim(room.lo[1] - 0.2, room.hi[1] + 0.2)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title(title, fontsize=9)
    if front is not None:
        for name, surface in layout_surfaces(room, moves).items():
            front.plot([surface.lo[0], surface.hi[0]], [surface.z, surface.z], color="0.3", lw=0.8, ls=":")
            front.text(surface.lo[0], surface.z + 0.01, name, fontsize=5, color="0.3", va="bottom")
        front.set_ylim(-0.1, top_z)
        front.set_aspect("equal")
        front.set_xlabel("x (m)")
        front.set_ylabel("z (m)")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _footprint(lo, hi, M) -> np.ndarray:
    """Return the XY corners of a box's footprint after a move."""
    corners = np.array([[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]])
    return (np.c_[corners, np.zeros(4), np.ones(4)] @ M)[:, :2]


def layout_record(
    room: Room, placements: dict[str, BlockPlacement], seed: int | None, layouts: dict[str, SceneLayout]
) -> dict:
    """Return the layout as JSON: seed, each block's wall, yaw, pivot and members, and each scene's objects.

    Per scene, each object group that went to a surface records the surface, its yaw and the new position of its
    pivot; ``anchored`` lists the groups that stayed with their furniture.
    """
    blocks = {}
    for name, placement in placements.items():
        block = room.blocks[name]
        blocks[name] = {
            "wall": placement.wall,
            "yaw_deg": placement.yaw_deg,
            "pivot_xy": [float(v) for v in block.pivot],
            "xy": placement.xy,
            "members": sorted(block.members),
        }
    scenes = {}
    for scene, layout in layouts.items():
        objects = {}
        for name, placement in sorted(layout.placements.items()):
            group = layout.arrangement.groups[name]
            objects[name] = {
                "from": group.surface,
                "to": placement.surface,
                "yaw_deg": round(placement.yaw_deg, 2),
                "xyz": [round(v, 4) for v in placement.xyz],
                "members": group.members,
            }
        scenes[scene] = {"objects": objects, "anchored": sorted(layout.anchored)}
    return {
        "room": str(room.usd_path),
        "seed": seed,
        "blocks": blocks,
        "unassigned": sorted(room.unassigned),
        "scenes": scenes,
    }
