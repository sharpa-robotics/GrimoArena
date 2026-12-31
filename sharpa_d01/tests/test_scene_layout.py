# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""CPU tests of scene layouts: furniture and objects, drawing, Arena solving and scene rewriting.

The Grimo room is the worked example; a small generated shop tests built-in furniture with only its objects moving.
"""

import json
import math
import numpy as np
from pathlib import Path

import pytest

from scene_builder.paths import scene_with_absolute_paths
from sharpa_d01.scene_layout.apply import arrange_scene, block_moves, layout_scene, write_room_layer
from sharpa_d01.scene_layout.objects import DROP_M, GroupBox, LayoutSurface, _arena_place
from sharpa_d01.scene_layout.room import (
    Block,
    Room,
    Wall,
    in_place_objects,
    load_room,
    load_scenes,
    load_spec,
    pose_matrix,
    robot_block,
    room_asset,
    task_scenes,
)
from sharpa_d01.scene_layout.solve import (
    BlockPlacement,
    draw_layout,
    move_matrix,
    nominal_layout,
    random_layout,
    rotated_footprint,
    solve_layout,
)

GRIMO_SPEC = Path(__file__).resolve().parents[2] / "projects" / "grimo" / "scenes" / "scene_layout.yaml"


@pytest.fixture(scope="module")
def spec():
    return load_spec(GRIMO_SPEC)


@pytest.fixture(scope="module")
def room(spec):
    return load_room(spec, load_scenes(spec))


def test_every_movable_prim_is_furniture_or_an_object(room):
    # Only the rug stays: furniture may stand on it.
    assert room.unassigned == ["Background/round_rug"]
    furniture = [member for block in room.blocks.values() for member in block.members]
    objects = [member for group in room.arrangement.groups.values() for member in group.members]
    assert len(furniture) == len(set(furniture)) and not set(furniture) & set(objects)
    assert sorted(furniture + objects + room.unassigned) == sorted(room.prims)
    # Fixtures, and items in drawers or hanging, are furniture.
    for path, block in [
        ("Background/Legacy/cooktop", "kitchen"),
        ("mini_fridge", "kitchen"),
        ("Background/Legacy/book_2_15", "bookcases"),
        ("bedside_metal_box", "bed"),
        ("hanger_2", "wardrobe"),
    ]:
        assert room.arrangement.block_of[path] == block
    groups = room.arrangement.groups
    assert groups[room.arrangement.group_of["hanger_1"]].surface == "white_shelf_2"
    # Whatever rests on an object moves with it.
    assert room.arrangement.group_of["rack_blue_plate"] == room.arrangement.group_of["Background/dish_rack"]
    assert room.arrangement.group_of["Background/kettle"] == "Background/kettle_power_base"
    # Objects belong to the block of the surface they rest on.
    assert room.block_of_path("Background/desk_book") == "study"
    assert room.block_of_path("Background/desk/Asset") == "study"


def test_surfaces_come_from_the_furniture_mesh(room, spec):
    shelf = room.surfaces["white_shelf_2"]
    np.testing.assert_allclose([shelf.lo, shelf.hi], [[-0.54, 5.21], [0.42, 5.79]], atol=0.01)
    # Up to the board above, 0.48 m higher, less its thickness.
    assert 0.4 < shelf.headroom < 0.48
    assert room.surfaces["desk"].headroom == spec["open_headroom_m"]
    assert {name: block.nominal_wall for name, block in room.blocks.items()} == {
        "kitchen": "south",
        "bed": "south",
        "wardrobe": "back",
        "bookcases": "back",
        "study": "north",
        "living": "north",
        "dining": None,
    }


def test_task_scenes_come_from_the_specification(spec):
    scenes = task_scenes(spec)
    assert len(scenes) == 24 and scenes["T01"].name == "T01_return_desk_stationery.json"
    # The whole-room scene is no task scene.
    assert Path(spec["room_scene"]).name == "room.json" and Path(spec["room_scene"]) not in scenes.values()


def test_robots_move_with_the_furniture_they_work_at(room, spec):
    scenes = load_scenes(spec, ["T01", "T06", "T21", "T23"])
    blocks = {task: robot_block(room, scene) for task, scene in scenes.items()}
    assert blocks == {"T01": "study", "T06": "kitchen", "T21": "study", "T23": "kitchen"}


def test_move_turns_a_block_about_its_pivot():
    block = Block("b", [], [], lo=np.array([0.0, 0.0]), hi=np.array([2.0, 1.0]))
    M = move_matrix(block, BlockPlacement(90.0, [5.0, 5.0]))
    np.testing.assert_allclose(np.array([1.0, 0.5, 0.0, 1.0]) @ M, [5.0, 5.0, 0.0, 1.0], atol=1e-9)
    # The corner 1 m along +x from the pivot ends 1 m along +y from the new position.
    np.testing.assert_allclose(np.array([2.0, 0.5, 0.3, 1.0]) @ M, [5.0, 6.0, 0.3, 1.0], atol=1e-9)
    lo, hi = rotated_footprint(block, 90.0)
    np.testing.assert_allclose([lo, hi], [[-0.5, -1.0], [0.5, 1.0]], atol=1e-9)


def test_drawn_slots_fit_the_room(room):
    for seed in range(5):
        draws = draw_layout(room, np.random.default_rng(seed))
        boxes = []
        for name, draw in draws.items():
            if draw["wall"] is None:
                continue
            assert draw["wall"] in room.blocks[name].walls
            lo, hi = rotated_footprint(room.blocks[name], draw["yaw_deg"])
            box = (np.array(draw["slot_xy"]) + lo, np.array(draw["slot_xy"]) + hi)
            assert np.all(box[0] >= room.lo - 1e-6) and np.all(box[1] <= room.hi + 1e-6), (seed, name)
            boxes.append(box)
        for i, a in enumerate(boxes):
            for b in boxes[i + 1 :]:
                assert not (np.all(a[0] < b[1]) and np.all(b[0] < a[1])), seed


def test_arena_solves_a_small_room():
    walls = {
        "east": Wall("east", 0, 3.0, "negative_x"),
        "west": Wall("west", 0, 0.0, "positive_x"),
        "north": Wall("north", 1, 4.0, "negative_y"),
        "south": Wall("south", 1, 0.0, "positive_y"),
    }
    blocks = {
        "shelf": Block("shelf", [], ["east", "west"], lo=np.array([2.5, 1.0]), hi=np.array([2.98, 2.0]), height=2.0),
        "table": Block("table", [], [], lo=np.array([1.0, 1.0]), hi=np.array([1.8, 1.6]), height=0.8),
    }
    blocks["shelf"].nominal_wall = "east"
    room = Room(None, "/Room", {}, walls, np.array([0.0, 0.0]), np.array([3.0, 4.0]), blocks, [], 0.02, 0.3)
    draws = {
        "shelf": {"wall": "west", "yaw_deg": 180.0, "cross_position": 0.0, "slot_xy": [0.26, 2.0]},
        "table": {"wall": None, "yaw_deg": 0.0, "cross_position": None},
    }
    placements, ok = solve_layout(room, draws, seed=0)
    assert ok
    shelf = placements["shelf"]
    lo, hi = rotated_footprint(blocks["shelf"], 180.0)
    # Back against the west wall, wall_gap_m from it.
    assert math.isclose(shelf.xy[0] + lo[0], 0.02, abs_tol=0.015)
    table_lo, table_hi = rotated_footprint(blocks["table"], 0.0)
    table = placements["table"]
    assert np.all(np.array(table.xy) + table_lo >= -1e-3) and np.all(np.array(table.xy) + table_hi <= [3.0, 4.0])


def test_nominal_layout_keeps_every_task_scene(room, spec, tmp_path):
    moves = block_moves(room, nominal_layout(room))
    for M in moves.values():
        np.testing.assert_allclose(M, np.eye(4), atol=1e-9)
    layer = tmp_path / "scene_layout.usda"
    write_room_layer(room, moves, layer)
    for task, path in task_scenes(spec).items():
        scene = json.loads(path.read_text())
        derived, _ = layout_scene(room, nominal_layout(room), scene, path.parent, layer, objects="furniture")
        expected = scene_with_absolute_paths(scene, path.parent)
        room_asset = next(a for a in expected["assets"] if a["name"] == "low_collision_room")
        room_asset["usd_path"] = str(layer)
        np.testing.assert_allclose(derived["robot"]["t_E_B"], expected["robot"]["t_E_B"], atol=1e-6)
        for got, want in zip(derived["assets"], expected["assets"]):
            if want.get("t_E_O") is not None:
                np.testing.assert_allclose(got["t_E_O"], want["t_E_O"], atol=1e-6, err_msg=f"{task} {want['name']}")
                # Same rotation, possibly with the opposite quaternion sign.
                assert abs(abs(np.dot(got["q_E_O"], want["q_E_O"])) - 1.0) < 1e-6, (task, want["name"])


def test_moved_scene_carries_robot_and_props(room, spec, tmp_path):
    placements = nominal_layout(room)
    placements["study"] = BlockPlacement(180.0, [-1.0, -3.0], "south")
    moves = block_moves(room, placements)
    layer = tmp_path / "scene_layout.usda"
    path = task_scenes(spec)["T01"]
    scene = json.loads(path.read_text())
    derived, _ = layout_scene(room, placements, scene, path.parent, layer, objects="furniture")
    nominal_robot = np.array([*scene["robot"]["t_E_B"], 1.0])
    np.testing.assert_allclose(derived["robot"]["t_E_B"], (nominal_robot @ moves["study"])[:3], atol=1e-6)
    glue = next(a for a in derived["assets"] if a["name"] == "prefilled_glue")
    nominal_glue = next(a for a in scene["assets"] if a["name"] == "prefilled_glue")
    np.testing.assert_allclose(glue["t_E_O"], (np.array([*nominal_glue["t_E_O"], 1.0]) @ moves["study"])[:3], atol=1e-6)
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(str(layer))
    desk = stage.GetPrimAtPath("/Room/Background/desk")
    M = np.array(UsdGeom.XformCache().GetLocalToWorldTransform(desk))
    np.testing.assert_allclose(M, room.prims["Background/desk"].M_R_P @ moves["study"], atol=1e-6)


def test_objects_go_to_surfaces_the_scene_has(room, spec, tmp_path):
    path = task_scenes(spec)["T13"]
    scene = scene_with_absolute_paths(json.loads(path.read_text()), path.parent)
    layout = arrange_scene(room, nominal_layout(room), scene, seed=3)
    placement = layout.placements["hanger_1"]
    surface = room.surfaces[placement.surface]
    # T13 leaves out the coffee table and keeps distant furniture without collision; neither can take the hanger.
    solid = {
        asset["name"]
        for asset in scene["assets"]
        if asset.get("enabled", True) and asset.get("collision_enabled", True) and asset.get("type") != "visual"
    }
    assert room.prims[surface.prim].name in solid
    lo, hi = layout.boxes["hanger_1"]
    corners = np.array([[x, y, z, 1.0] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    moved = (corners @ layout.moves["hanger_1"])[:, :3]
    assert math.isclose(moved[:, 2].min(), surface.z + DROP_M, abs_tol=1e-6)
    center = moved[:, :2].mean(axis=0)
    assert np.all(center >= surface.lo) and np.all(center <= surface.hi)

    derived, _ = layout_scene(
        room, nominal_layout(room), json.loads(path.read_text()), path.parent, tmp_path / "T13.usda", 3
    )
    hanger = next(a for a in derived["assets"] if a["name"] == "hanger_1")
    nominal = next(a for a in scene["assets"] if a["name"] == "hanger_1")
    T = pose_matrix(nominal["t_E_O"], nominal["q_E_O"]) @ layout.moves["hanger_1"]
    np.testing.assert_allclose(hanger["t_E_O"], T[3, :3], atol=1e-6)
    # The hanger starts on its new surface at every reset.
    assert derived["randomization"]["placement"]["hanger_1"]["enabled"] is False


def test_receivers_stay_with_their_furniture(room, spec):
    path = task_scenes(spec)["T12"]
    scene = scene_with_absolute_paths(json.loads(path.read_text()), path.parent)
    layout = arrange_scene(room, nominal_layout(room), scene, seed=0)
    tree = layout.arrangement.group_of["Background/mug_tree_stand"]
    assert tree in layout.anchored
    np.testing.assert_allclose(layout.moves["Background/mug_tree_stand"], np.eye(4), atol=1e-9)
    for mug in ("tree_red_mug", "tree_white_mug"):
        group = layout.arrangement.group_of[mug]
        # A subject does not start on its receivers' furniture (T12 names the dining table); with no other solid
        # surface in T12 the mugs stay where they are.
        if group in layout.placements:
            assert layout.placements[group].surface != "dining_table"
        else:
            assert group in layout.anchored


def _write_shop(directory: Path, room_t_E_O=None) -> Path:
    """Write a shop with a built-in counter, three objects on it and one task scene; return its specification."""
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.CreateNew(str(directory / "shop.usda"))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/Shop").GetPrim())
    for path, t, size in [
        ("/Shop/Floor", (1.0, 0.0, -0.05), (4.0, 3.0, 0.1)),
        ("/Shop/Counter", (1.0, 0.3, 0.45), (2.0, 0.6, 0.9)),
        ("/Shop/cup", (0.3, 0.3, 0.95), (0.08, 0.08, 0.1)),
        ("/Shop/box", (1.6, 0.3, 0.98), (0.2, 0.15, 0.16)),
        ("/Shop/pump", (0.6, 0.3, 0.97), (0.06, 0.06, 0.14)),
    ]:
        cube = UsdGeom.Cube.Define(stage, path)
        cube.CreateSizeAttr(1.0)
        cube.CreateExtentAttr([(-0.5, -0.5, -0.5), (0.5, 0.5, 0.5)])
        cube.AddTranslateOp().Set(t)
        cube.AddScaleOp().Set(size)
    stage.Save()
    room = {"name": "shop", "type": "background", "usd_path": "shop.usda"}
    if room_t_E_O is not None:
        room.update(t_E_O=room_t_E_O, q_E_O=[1.0, 0.0, 0.0, 0.0])
    assets = [room] + [
        {"name": name, "type": "rigid", "parent_id": "shop", "prim_path": name} for name in ("cup", "box", "pump")
    ]
    press = {"predicate": "joint_position_in_range", "asset_cfg": {"name": "pump"}, "min_position": 0.01}
    scene = {
        "light": {},
        "robot": {"t_E_B": [1.0, -0.6, 0.0], "q_E_B": [0.7071067812, 0.0, 0.0, 0.7071067812]},
        "assets": assets,
        "task": {"id": "S01", "success": {"all_of": [press]}},
    }
    (directory / "press_pump.json").write_text(json.dumps(scene))
    spec = {
        "room": "shop.usda",
        "scenes": "*.json",
        "structure": ["Floor"],
        "blocks": {"counter": {"pieces": ["Counter"], "fixed": True}},
        "surfaces": {
            "counter_left": {"prim": "Counter", "z": 0.9, "x": [0.0, 0.9]},
            "counter_right": {"prim": "Counter", "z": 0.9, "x": [1.1, 2.0]},
        },
    }
    (directory / "scene_layout.yaml").write_text(json.dumps(spec))
    return directory / "scene_layout.yaml"


def test_built_in_furniture_keeps_its_pose_and_objects_move(tmp_path):
    spec = load_spec(_write_shop(tmp_path))
    scenes = load_scenes(spec)
    # Task IDs come from task.id, not from the file name.
    assert list(scenes) == ["S01"]
    room = load_room(spec, scenes)
    assert room.blocks["counter"].fixed and not room.walls
    np.testing.assert_allclose(room.surfaces["counter_left"].hi, [0.9, 0.6], atol=1e-6)
    np.testing.assert_allclose(room.surfaces["counter_right"].lo, [1.1, 0.0], atol=1e-6)
    placements, solves = random_layout(room, seed=0)
    assert solves == 0 and placements["counter"].yaw_deg == 0.0
    scene = json.loads((tmp_path / "press_pump.json").read_text())
    assert in_place_objects(scene["task"]["success"]) == ["pump"]
    derived, layout = layout_scene(room, placements, scene, tmp_path, tmp_path / "rooms" / "S01.usda", seed=0)
    # The task presses the pump where it stands, so the pump and the robot stay; the other objects move.
    assert layout.arrangement.group_of["pump"] in layout.anchored
    np.testing.assert_allclose(layout.moves["pump"], np.eye(4), atol=1e-9)
    np.testing.assert_allclose(derived["robot"]["t_E_B"], scene["robot"]["t_E_B"], atol=1e-9)
    assert robot_block(room, scene_with_absolute_paths(scene, tmp_path)) == "counter"
    assert set(layout.placements) == {"cup", "box"}
    for name, placement in layout.placements.items():
        surface = room.surfaces[placement.surface]
        lo, hi = layout.boxes[name]
        corners = np.array([[x, y, z, 1.0] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        moved = (corners @ layout.moves[name])[:, :3]
        assert math.isclose(moved[:, 2].min(), surface.z + DROP_M, abs_tol=1e-6)
        assert np.all(moved[:, :2] >= surface.lo - 1e-3) and np.all(moved[:, :2] <= surface.hi + 1e-3), name
    assert derived["assets"][0]["usd_path"] == str(tmp_path / "rooms" / "S01.usda")


def test_room_must_sit_at_the_scene_origin(tmp_path):
    spec = load_spec(_write_shop(tmp_path, room_t_E_O=[1.0, 0.0, 0.0]))
    scene = json.loads((tmp_path / "press_pump.json").read_text())
    with pytest.raises(AssertionError, match="room at the scene origin"):
        room_asset(scene_with_absolute_paths(scene, tmp_path), spec["room"])


def test_objects_keep_off_low_obstacles():
    surface = LayoutSurface("counter", np.array([0.0, 0.0]), np.array([0.6, 0.4]), 0.9, 0.5)
    towel = (np.array([0.0, 0.0, 0.9]), np.array([0.35, 0.4, 0.905]))
    cup = GroupBox("cup", np.zeros(2), np.array([0.1, 0.1, 0.12]), ["counter"], yaws={"counter": 0.0})
    for seed in range(3):
        solved = _arena_place(surface, [cup], [towel], seed)
        assert solved is not None
        x, _, _ = solved[0]
        assert x - 0.05 >= 0.35 - 1e-3, f"seed {seed}: cup at x {x:.3f} stands on the towel"
