# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Draw a furniture layout of a scene's room and solve it with Arena's relation solver.

Each block becomes one placeable box. A wall block draws a wall, which fixes its yaw (back to the wall), and a
position along that wall; Arena places it with ``On(floor)`` and ``NextTo(wall)`` while keeping every block clear
of the others, the walls and the floor-standing prims outside blocks. A free-standing block draws a yaw and goes
anywhere on the floor. A fixed block keeps its pose and is an anchored obstacle for the others.
"""

from __future__ import annotations

import math
import numpy as np
from dataclasses import dataclass

from isaaclab_arena.relations.collision_mode import CollisionMode
from isaaclab_arena.relations.object_placer import ObjectPlacer
from isaaclab_arena.relations.object_placer_params import ObjectPlacerParams
from isaaclab_arena.relations.placement_asset import PlaceableAsset
from isaaclab_arena.relations.relation_solver_params import RelationSolverParams
from isaaclab_arena.relations.relations import IsAnchor, NextTo, On, PositionLimitsBox
from isaaclab_arena.utils.bounding_box import AxisAlignedBoundingBox
from isaaclab_arena.utils.pose import Pose
from sharpa_d01.scene_layout.room import Block, Room

WALL_THICKNESS_M = 0.05
SOLVER_PARAMS = dict(lr=0.05, max_iters=1500)
"""Adam step and iterations for room-scale distances; Arena's defaults suit tabletop layouts."""
IDENTITY_XYZW = (0.0, 0.0, 0.0, 1.0)
SLOT_TOLERANCE_M = 0.15
"""How far Arena may move a wall block from its drawn slot; Arena's initializer ignores the slot otherwise."""
FLOOR_CLEARANCE_M = 0.01
"""Arena On's default clearance, kept so its on_relation check passes."""


class FootprintBox(PlaceableAsset):
    """A box of fixed bounds about its origin that Arena's placer can position."""

    def __init__(self, name: str, lo, hi, position=None):
        super().__init__(name=name, collision_mode=CollisionMode.BBOX)
        self._bounds = AxisAlignedBoundingBox(min_point=tuple(lo), max_point=tuple(hi))
        if position is not None:
            self.set_initial_pose(
                Pose(position_xyz=tuple(position), rotation_xyzw=IDENTITY_XYZW), create_reset_event=False
            )
            self.add_relation(IsAnchor())

    def get_bounding_box(self) -> AxisAlignedBoundingBox:
        return self._bounds


@dataclass
class BlockPlacement:
    """Where a block goes: a yaw about its pivot and the new pivot position."""

    yaw_deg: float
    xy: list[float]
    wall: str | None = None
    cross_position: float | None = None


def rotated_footprint(block: Block, yaw_deg: float) -> tuple[np.ndarray, np.ndarray]:
    """Return a block's XY footprint about its pivot after a yaw by a multiple of 90 degrees."""
    corners = np.array([[block.lo[0], block.lo[1]], [block.hi[0], block.lo[1]], [block.hi[0], block.hi[1]]])
    corners = np.vstack([corners, [block.lo[0], block.hi[1]]]) - block.pivot
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    rotated = corners @ np.array([[c, s], [-s, c]])
    return rotated.min(axis=0), rotated.max(axis=0)


def wall_yaw_deg(room: Room, block: Block, wall: str) -> float:
    """Return the yaw that turns a block's back from its nominal wall to ``wall``."""
    nominal = room.walls[block.nominal_wall].back
    target = room.walls[wall].back
    return math.degrees(math.atan2(target[1], target[0]) - math.atan2(nominal[1], nominal[0])) % 360.0


def wall_span(room: Room, wall_name: str) -> tuple[int, float, float]:
    """Return the axis along a wall and the interior coordinates of its two ends."""
    axis = 1 - room.walls[wall_name].axis
    return axis, float(room.lo[axis]), float(room.hi[axis])


def draw_layout(room: Room, rng: np.random.Generator, max_draws: int = 5000) -> dict[str, dict]:
    """Draw each wall block's wall and slot along it, and each free-standing block's yaw; fixed blocks stay.

    The blocks on a wall take a random order and random gaps, which become their slots along it. Draws are
    repeated until the blocks fit along every wall and no two slots overlap, including across corners, across the
    room and with the fixed blocks.
    """
    wall_blocks = [name for name, block in room.blocks.items() if block.walls and not block.fixed]
    fixed = [(block.lo, block.hi) for block in room.blocks.values() if block.fixed]
    for _ in range(max_draws):
        walls = {name: str(rng.choice(room.blocks[name].walls)) for name in wall_blocks}
        yaws = {name: wall_yaw_deg(room, room.blocks[name], walls[name]) for name in wall_blocks}
        sizes = {name: rotated_footprint(room.blocks[name], yaws[name]) for name in wall_blocks}
        slots = {}
        fits = True
        for wall_name in room.walls:
            on_wall = [name for name in wall_blocks if walls[name] == wall_name]
            if not on_wall:
                continue
            axis, start, stop = wall_span(room, wall_name)
            lengths = [float(sizes[n][1][axis] - sizes[n][0][axis]) for n in on_wall]
            free = stop - start - sum(lengths)
            if free < 0.0:
                fits = False
                break
            order = rng.permutation(len(on_wall))
            gaps = rng.dirichlet(np.ones(len(on_wall) + 1)) * free
            cursor = start
            for i, index in enumerate(order):
                cursor += gaps[i]
                name = on_wall[index]
                center = cursor - sizes[name][0][axis]
                slots[name] = (center, _cross_position(room, wall_name, sizes[name], center))
                cursor += lengths[index]
        if fits:
            draws = {}
            for name in wall_blocks:
                wall = room.walls[walls[name]]
                lo, hi = sizes[name]
                along = np.zeros(2)
                along[1 - wall.axis] = slots[name][0]
                # Back against the wall, wall_gap_m away from it.
                if wall.back[wall.axis] > 0:
                    along[wall.axis] = wall.coord - room.wall_gap_m - hi[wall.axis]
                else:
                    along[wall.axis] = wall.coord + room.wall_gap_m - lo[wall.axis]
                draws[name] = {
                    "wall": walls[name],
                    "yaw_deg": yaws[name],
                    "cross_position": slots[name][1],
                    "slot_xy": [float(v) for v in along],
                }
            planned = [(draws[n]["slot_xy"] + sizes[n][0], draws[n]["slot_xy"] + sizes[n][1]) for n in wall_blocks]
            if any(_overlap(a, b) for i, a in enumerate(planned) for b in planned[i + 1 :]):
                # Deep blocks on opposite walls can meet across the room.
                continue
            if any(_overlap(a, b) for a in planned for b in fixed):
                continue
            for name, block in room.blocks.items():
                if block.fixed:
                    draws[name] = {"wall": None, "yaw_deg": 0.0, "cross_position": None}
                elif not block.walls:
                    draws[name] = {
                        "wall": None,
                        "yaw_deg": float(rng.choice([0.0, 90.0, 180.0, 270.0])),
                        "cross_position": None,
                    }
            return draws
    raise RuntimeError(f"No wall assignment fits the blocks after {max_draws} draws")


def _overlap(a: tuple[np.ndarray, np.ndarray], b: tuple[np.ndarray, np.ndarray]) -> bool:
    """Return whether two XY boxes overlap."""
    return bool(np.all(a[0] < b[1]) and np.all(b[0] < a[1]))


def _cross_position(room: Room, wall_name: str, size: tuple[np.ndarray, np.ndarray], center: float) -> float:
    """Return NextTo's cross_position_ratio that puts a block's pivot at ``center`` along a wall's box."""
    axis, start, stop = wall_span(room, wall_name)
    lo, hi = size
    # The wall boxes reach WALL_THICKNESS_M past the interior at both ends (see solve_layout).
    valid_min = start - WALL_THICKNESS_M - lo[axis]
    valid_max = stop + WALL_THICKNESS_M - hi[axis]
    t = (center - valid_min) / (valid_max - valid_min)
    return float(np.clip(2.0 * t - 1.0, -1.0, 1.0))


def solve_layout(room: Room, draws: dict[str, dict], seed: int) -> tuple[dict[str, BlockPlacement], bool]:
    """Place every block with Arena's ObjectPlacer for drawn walls, positions along them and yaws.

    Args:
        room: Room with its blocks.
        draws: Per block, from draw_layout or the nominal layout.
        seed: Placement seed of Arena's candidate initialization.

    Returns:
        The placement of each block, and whether Arena's validators accepted the layout.
    """
    floor = FootprintBox("floor", (*room.lo, -WALL_THICKNESS_M), (*room.hi, 0.0), (0.0, 0.0, 0.0))
    assets: list[PlaceableAsset] = [floor]
    walls = {}
    for name, wall in room.walls.items():
        lo = np.array([*room.lo - WALL_THICKNESS_M, 0.0])
        hi = np.array([*room.hi + WALL_THICKNESS_M, 3.0])
        outward = wall.back[wall.axis] > 0
        lo[wall.axis] = wall.coord if outward else wall.coord - WALL_THICKNESS_M
        hi[wall.axis] = wall.coord + WALL_THICKNESS_M if outward else wall.coord
        center = (lo + hi) / 2
        walls[name] = FootprintBox(f"wall_{name}", lo - center, hi - center, center)
        assets.append(walls[name])
    for prim in room.obstacles():
        center = (prim.lo + prim.hi) / 2
        assets.append(FootprintBox(f"obstacle_{prim.name}", prim.lo - center, prim.hi - center, center))
    boxes = {}
    for name, block in room.blocks.items():
        if block.fixed:
            center = np.array([*block.pivot, block.height / 2])
            lo, hi = np.array([*block.lo, 0.0]) - center, np.array([*block.hi, block.height]) - center
            assets.append(FootprintBox(f"fixed_{name}", lo, hi, center))
            continue
        lo, hi = rotated_footprint(block, draws[name]["yaw_deg"])
        box = FootprintBox(name, (*lo, 0.0), (*hi, block.height))
        box.add_relation(On(floor, edge_margin_m=0.0))
        limits = dict(z_min=0.0, z_max=2 * FLOOR_CLEARANCE_M)
        if draws[name].get("slot_xy") is not None:
            x, y = draws[name]["slot_xy"]
            limits.update(
                x_min=x - SLOT_TOLERANCE_M,
                x_max=x + SLOT_TOLERANCE_M,
                y_min=y - SLOT_TOLERANCE_M,
                y_max=y + SLOT_TOLERANCE_M,
            )
        box.add_relation(PositionLimitsBox(**limits))
        if draws[name]["wall"] is not None:
            wall = room.walls[draws[name]["wall"]]
            box.add_relation(
                NextTo(
                    walls[wall.name],
                    side=wall.interior,
                    distance_m=room.wall_gap_m,
                    cross_position_ratio=draws[name]["cross_position"],
                )
            )
        boxes[name] = box
        assets.append(box)
    params = ObjectPlacerParams(
        placement_seed=seed,
        solver_params=RelationSolverParams(verbose=False, save_position_history=False, **SOLVER_PARAMS),
    )
    result = ObjectPlacer(params).place(assets)[0]
    placements = {}
    for name, block in room.blocks.items():
        if block.fixed:
            placements[name] = BlockPlacement(0.0, [float(v) for v in block.pivot])
            continue
        x, y, _ = boxes[name].get_initial_pose().position_xyz
        draw = draws[name]
        placements[name] = BlockPlacement(draw["yaw_deg"], [float(x), float(y)], draw["wall"], draw["cross_position"])
    return placements, bool(result.success)


def random_layout(room: Room, seed: int, max_solves: int = 20) -> tuple[dict[str, BlockPlacement], int]:
    """Draw and solve layouts from ``seed`` until Arena accepts one.

    Returns:
        The accepted placements and the number of draws it took; 0 when every block is fixed.
    """
    if all(block.fixed for block in room.blocks.values()):
        return nominal_layout(room), 0
    rng = np.random.default_rng(seed)
    for attempt in range(1, max_solves + 1):
        draws = draw_layout(room, rng)
        placements, ok = solve_layout(room, draws, int(rng.integers(2**31)))
        if ok:
            return placements, attempt
    raise RuntimeError(f"Arena found no valid layout for seed {seed} in {max_solves} draws")


def nominal_layout(room: Room) -> dict[str, BlockPlacement]:
    """Return the placements that keep every block where the room has it."""
    return {
        name: BlockPlacement(0.0, [float(v) for v in block.pivot], block.nominal_wall)
        for name, block in room.blocks.items()
    }


def move_matrix(block: Block, placement: BlockPlacement) -> np.ndarray:
    """Return the room-frame transform taking a block from its nominal pose to its placement (row vectors)."""
    yaw = math.radians(placement.yaw_deg)
    c, s = math.cos(yaw), math.sin(yaw)
    to_pivot = np.eye(4)
    to_pivot[3, :2] = -block.pivot
    rotate = np.eye(4)
    rotate[:2, :2] = [[c, s], [-s, c]]
    to_target = np.eye(4)
    to_target[3, :2] = placement.xy
    return to_pivot @ rotate @ to_target
