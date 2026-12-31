# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Put object groups on furniture surfaces with Arena's relation solver.

Each group takes the first surface it fits on (footprint, headroom, the free area left on the surface) in its own
random order of surfaces, drawn with probabilities in proportion to their areas. The order depends only on the seed,
the group's name and the surfaces, so a group lands on the same surface in every scene of a layout unless that scene
fills it, rules it out or lacks it. Every surface is
then one Arena problem: the surface is an anchored slab, the furniture and fixed objects above it are anchored
obstacles (low ones, such as towels, as columns up to the headroom unless the specification turns that off), and
each group drawn for it is a box with ``On(surface)``. Arena's ObjectPlacer gives the boxes random
yaws (``random_yaw_init``; a fixed yaw for aligned groups and for groups that fit the surface only along its
axes), places them and validates on_relation and no_overlap. A surface Arena cannot solve gives back its largest
group, which draws again; a group with no surface left stays with its furniture.
"""

from __future__ import annotations

import math
import numpy as np
import zlib
from dataclasses import dataclass, field

from isaaclab_arena.relations.object_placer import ObjectPlacer
from isaaclab_arena.relations.object_placer_params import ObjectPlacerParams
from isaaclab_arena.relations.relation_solver_params import RelationSolverParams
from isaaclab_arena.relations.relations import On, RotateAroundSolution
from sharpa_d01.scene_layout.room import Room, box_corners, transform_points
from sharpa_d01.scene_layout.solve import FootprintBox

FILL = 0.5
"""Fraction of a surface's free area that drawn groups may cover, unless the specification gives fill."""
EDGE_MARGIN_M = 0.01
"""Inset of a group's footprint from a surface's edges."""
HEADROOM_GAP_M = 0.02
"""Gap kept between a group's top and the board above it."""
DROP_M = 0.003
"""Height above a surface at which a group's bottom is put."""
SLAB_M = 0.02
LOW_OBSTACLE_M = 0.05
"""Height above a surface below which an obstacle's top counts as low, such as a towel or a placemat."""
MAX_ROUNDS = 8
"""Rounds of solving and re-drawing the groups of failed surfaces."""


@dataclass
class LayoutSurface:
    """A surface at a furniture layout."""

    name: str
    lo: np.ndarray
    hi: np.ndarray
    """XY extent."""
    z: float
    headroom: float


@dataclass
class GroupBox:
    """An object group to place, about its pivot: the XY centre and the bottom of its bounds at the scene pose."""

    name: str
    pivot: np.ndarray
    size: np.ndarray
    """Width, depth and height of its bounds."""
    surfaces: list[str]
    """Surfaces it may go to."""
    yaws: dict[str, float] | None = None
    """Fixed yaw on each surface, for a group aligned with its furniture; None to let Arena draw it."""


@dataclass
class GroupPlacement:
    """Where a group goes: a surface, a yaw about its pivot and the new pivot position."""

    surface: str
    yaw_deg: float
    xyz: list[float]
    pivot: list[float]

    @property
    def move(self) -> np.ndarray:
        """Room-frame transform taking the group from its scene pose to its placement (row vectors)."""
        yaw = math.radians(self.yaw_deg)
        c, s = math.cos(yaw), math.sin(yaw)
        to_pivot = np.eye(4)
        to_pivot[3, :3] = -np.asarray(self.pivot)
        rotate = np.eye(4)
        rotate[:2, :2] = [[c, s], [-s, c]]
        to_target = np.eye(4)
        to_target[3, :3] = self.xyz
        return to_pivot @ rotate @ to_target


@dataclass
class SurfaceSolves:
    """Arena results by problem, reused across the scenes of a layout whose surfaces pose the same problem."""

    results: dict = field(default_factory=dict)
    solves: int = 0


def layout_surfaces(room: Room, moves: dict[str, np.ndarray]) -> dict[str, LayoutSurface]:
    """Return every surface moved with its furniture's block."""
    surfaces = {}
    for name, surface in room.surfaces.items():
        corners = box_corners([*surface.lo, surface.z], [*surface.hi, surface.z])
        moved = transform_points(corners, moves[room.surface_block(name)])
        surfaces[name] = LayoutSurface(
            name, moved[:, :2].min(axis=0), moved[:, :2].max(axis=0), surface.z, surface.headroom
        )
    return surfaces


def group_box(name: str, boxes: list[tuple[np.ndarray, np.ndarray]], surfaces: list[str], yaws=None) -> GroupBox:
    """Return a group's box from its members' bounds."""
    lo = np.min([box[0] for box in boxes], axis=0)
    hi = np.max([box[1] for box in boxes], axis=0)
    pivot = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])
    return GroupBox(name, pivot, hi - lo, surfaces, yaws)


def place_groups(
    surfaces: dict[str, LayoutSurface],
    groups: list[GroupBox],
    obstacles: list[tuple[np.ndarray, np.ndarray]],
    seed: int,
    solves: SurfaceSolves | None = None,
    fill: float = FILL,
    low_obstacle_columns: bool = True,
) -> tuple[dict[str, GroupPlacement], list[str]]:
    """Draw a surface for every group and place the groups of each surface with Arena.

    Args:
        surfaces: Surfaces at the layout.
        groups: Groups to place, each with the surfaces it may go to.
        obstacles: Bounds of everything that stays: furniture and fixed objects, at the layout.
        seed: Layout seed; each group's order of surfaces and each surface's Arena seed derive from it and their
            names.
        solves: Arena results to reuse; problems already solved are not solved again.
        fill: Fraction of each surface's free area that the groups drawn for it may cover.
        low_obstacle_columns: Whether obstacles less than LOW_OBSTACLE_M above a surface, such as towels or
            placemats, keep out a column up to its headroom; otherwise they are their own boxes.

    Returns:
        The placement of each placed group, and the names of the groups no surface took.
    """
    solves = solves if solves is not None else SurfaceSolves()
    near = {name: _obstacles_on(surface, obstacles) for name, surface in surfaces.items()}
    free_area = {name: _free_area(surface, near[name]) for name, surface in surfaces.items()}
    by_name = {group.name: group for group in groups}
    excluded = {group.name: set() for group in groups}
    names = sorted(surfaces)
    areas = np.array([float(np.prod(surfaces[name].hi - surfaces[name].lo)) for name in names])
    orders = {}
    for group in groups:
        # A permutation drawn in proportion to area: sort by u^(1/area) descending (Efraimidis and Spirakis).
        rng = np.random.default_rng([seed, zlib.crc32(group.name.encode())])
        keys = rng.random(len(names)) ** (1.0 / areas)
        orders[group.name] = [names[i] for i in np.argsort(-keys)]
    assigned: dict[str, str] = {}
    used = dict.fromkeys(surfaces, 0.0)
    unplaced = []

    def draw(group: GroupBox) -> None:
        area = float(group.size[0] * group.size[1])
        for name in orders[group.name]:
            allowed = name in group.surfaces and name not in excluded[group.name]
            if allowed and _fits(group, surfaces[name]) and used[name] + area <= fill * free_area[name]:
                assigned[group.name] = name
                used[name] += area
                return
        unplaced.append(group.name)

    for group in sorted(groups, key=lambda g: (-g.size[0] * g.size[1], g.name)):
        draw(group)
    placements: dict[str, GroupPlacement] = {}
    for _ in range(MAX_ROUNDS):
        failed = []
        for name, surface in surfaces.items():
            members = sorted(group for group, target in assigned.items() if target == name)
            if not members:
                continue
            result = _solve_surface(
                surface, [by_name[g] for g in members], near[name], seed, solves, low_obstacle_columns
            )
            if result is None:
                failed.append((name, members))
            else:
                placements.update(result)
        if not failed:
            return placements, unplaced
        for name, members in failed:
            largest = max(members, key=lambda g: (by_name[g].size[0] * by_name[g].size[1], g))
            del assigned[largest]
            used[name] -= float(by_name[largest].size[0] * by_name[largest].size[1])
            excluded[largest].add(name)
            draw(by_name[largest])
    raise RuntimeError(f"Arena could not place the objects of {[name for name, _ in failed]} in {MAX_ROUNDS} rounds")


def _obstacles_on(surface: LayoutSurface, obstacles) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return the obstacles that reach into the space above a surface, except the furniture holding it."""
    near = []
    for lo, hi in obstacles:
        # The prim offering the surface, or the frame under it (a bed under its mattress), encloses it.
        encloses = np.all(lo[:2] <= surface.lo + 0.02) and np.all(hi[:2] >= surface.hi - 0.02)
        overlaps = np.all(lo[:2] < surface.hi) and np.all(hi[:2] > surface.lo)
        reaches = lo[2] < surface.z + surface.headroom and hi[2] > surface.z + 0.005
        if overlaps and reaches and not encloses:
            near.append((lo, hi))
    return near


def _free_area(surface: LayoutSurface, near) -> float:
    """Return a surface's area minus what its obstacles cover."""
    area = float(np.prod(surface.hi - surface.lo))
    for lo, hi in near:
        overlap = np.clip(np.minimum(hi[:2], surface.hi) - np.maximum(lo[:2], surface.lo), 0.0, None)
        area -= float(np.prod(overlap))
    return max(area, 0.0)


def _fits(group: GroupBox, surface: LayoutSurface) -> bool:
    """Return whether a group fits on a surface along its axes and under the board above it."""
    if group.size[2] > surface.headroom - HEADROOM_GAP_M:
        return False
    room = surface.hi - surface.lo - 2 * EDGE_MARGIN_M
    yaws = [group.yaws[surface.name]] if group.yaws is not None else [0.0, 90.0]
    return any(np.all(_quarter_footprint(group, yaw) <= room) for yaw in yaws)


def _quarter_footprint(group: GroupBox, yaw_deg: float) -> np.ndarray:
    """Return a group's XY size after a yaw by a multiple of 90 degrees."""
    size = group.size[:2]
    return size if round(yaw_deg / 90) % 2 == 0 else size[::-1]


def _solve_surface(
    surface: LayoutSurface, groups: list[GroupBox], near, seed: int, solves: SurfaceSolves, low_obstacle_columns: bool
):
    """Place the groups drawn for one surface with Arena; return their placements, or None if Arena rejects them."""
    key = (
        surface.name,
        tuple(np.round([*surface.lo, *surface.hi, surface.z], 4)),
        tuple(tuple(np.round([*lo, *hi], 4)) for lo, hi in near),
        tuple((g.name, tuple(np.round(g.size, 4)), g.yaws and g.yaws[surface.name]) for g in groups),
        seed,
    )
    if key not in solves.results:
        solves.solves += 1
        arena_seed = zlib.crc32(f"{seed}/{surface.name}".encode())
        solves.results[key] = _arena_place(surface, groups, near, arena_seed, low_obstacle_columns)
    solved = solves.results[key]
    if solved is None:
        return None
    return {
        g.name: GroupPlacement(surface.name, yaw, [x, y, surface.z + DROP_M], [float(v) for v in g.pivot])
        for g, (x, y, yaw) in zip(groups, solved)
    }


def _arena_place(
    surface: LayoutSurface, groups: list[GroupBox], near, seed: int, low_obstacle_columns: bool = True
) -> list[tuple] | None:
    """Return each group's solved XY and yaw in degrees on a surface, or None if Arena's validators reject them."""
    slab = FootprintBox(
        f"surface_{surface.name}", (*surface.lo, surface.z - SLAB_M), (*surface.hi, surface.z), (0, 0, 0)
    )
    assets = [slab]
    for index, (lo, hi) in enumerate(near):
        if low_obstacle_columns and hi[2] < surface.z + LOW_OBSTACLE_M:
            # Nothing may stand on a low obstacle, but Arena's solver cannot push a box off one it overlaps by
            # millimetres; a column up to the headroom it can.
            hi = np.array([hi[0], hi[1], surface.z + surface.headroom])
        center = (lo + hi) / 2
        assets.append(FootprintBox(f"obstacle_{index}", lo - center, hi - center, center))
    room = surface.hi - surface.lo - 2 * EDGE_MARGIN_M
    yaw_ranges = {}
    boxes = []
    for index, group in enumerate(groups):
        half = group.size[:2] / 2
        box = FootprintBox(f"group_{index}", (-half[0], -half[1], 0.0), (half[0], half[1], group.size[2]))
        box.add_relation(On(slab, edge_margin_m=EDGE_MARGIN_M))
        yaw = group.yaws[surface.name] if group.yaws is not None else None
        if yaw is None and np.hypot(*group.size[:2]) > room.min():
            # Too long to turn freely on this surface: lie along whichever axis it fits.
            yaw = 0.0 if np.all(_quarter_footprint(group, 0) <= room) else 90.0
        if yaw is not None:
            box.add_relation(RotateAroundSolution(yaw_rad=math.radians(yaw)))
            yaw_ranges[box.name] = (0.0, 0.0)
        boxes.append(box)
        assets.append(box)
    params = ObjectPlacerParams(
        placement_seed=seed,
        random_yaw_init=True,
        yaw_ranges_rad=yaw_ranges,
        solver_params=RelationSolverParams(verbose=False, save_position_history=False),
    )
    result = ObjectPlacer(params).place(assets)[0]
    if not result.success:
        return None
    solved = []
    for box in boxes:
        x, y, _ = result.positions[box]
        solved.append((float(x), float(y), math.degrees(result.orientations.get(box, 0.0))))
    return solved
