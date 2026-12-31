# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""CPU test of the Grimo evaluation setting: paired layouts, shared visual variants and the derived scenes."""

import json
import numpy as np
import yaml
from pathlib import Path

import pytest

from projects.grimo.evaluation.eval_setting import (
    floor_order,
    hex_to_linear,
    linear_to_lab,
    load_setting,
    surface_match,
)
from projects.grimo.evaluation.grimo_eval import scene_paths, setting_experiment


def _write_hdrs(directory, setting):
    directory.mkdir()
    for name in setting["conditions"]["C"]["hdr_files"]:
        (directory / name).write_bytes(b"")
    return directory


def _write_floors(directory, setting):
    directory.mkdir()
    for entry in setting["conditions"]["C"]["floor"]["textures"].values():
        (directory / entry["file"]).write_bytes(b"")
    return directory


def _generate(tmp_path, name, num_layouts=10, layouts_per_run=1):
    setting = load_setting("grimo24_v1")
    hdr_dir = tmp_path / "hdrs" if (tmp_path / "hdrs").exists() else _write_hdrs(tmp_path / "hdrs", setting)
    floor_dir = tmp_path / "floors" if (tmp_path / "floors").exists() else _write_floors(tmp_path / "floors", setting)
    return setting_experiment(
        "grimo24_v1",
        [],
        num_layouts,
        hdr_dir,
        tmp_path / name,
        "mobile_tactile",
        ["T01", "T24"],
        "localhost",
        8000,
        layouts_per_run,
        "",
        floor_dir=floor_dir,
    )


def _layout_seeds(record, task, condition):
    seeds = {}
    for run in record["runs"].values():
        if run["task"] == task and run["condition"] == condition:
            seeds.update(zip(run["layouts"], run["seeds"]))
    return seeds


def test_setting_covers_every_task():
    setting = load_setting("grimo24_v1")
    tasks = sorted(scene_paths())
    assert sorted(setting["time_limits"]) == tasks
    assert sorted(task for members in setting["categories"].values() for task in members) == tasks
    assert setting["layouts"] % setting["visual_variants"] == 0
    assert len(setting["conditions"]["B"]["lightings"]) == setting["visual_variants"]
    assert len(set(setting["conditions"]["C"]["hdr_files"])) == setting["visual_variants"]
    assert sorted(setting["conditions"]) == ["A", "B", "C"]


def test_conditions_share_layouts_and_repeat(tmp_path):
    config, record = _generate(tmp_path, "first")
    _, again = _generate(tmp_path, "second")
    seed_base = load_setting("grimo24_v1")["seed_base"]
    # A: one Run per layout; B and C: one Run per variant of 5 layouts.
    assert len(config["runs"]) == 2 * (10 + 2 + 2)
    for task in ("T01", "T24"):
        seeds = {layout: seed_base + layout for layout in range(10)}
        for condition in "ABC":
            assert _layout_seeds(record, task, condition) == seeds
    for name, run in record["runs"].items():
        assert {key: value for key, value in run.items() if key != "scene_config"} == {
            key: value for key, value in again["runs"][name].items() if key != "scene_config"
        }
    # Every task sees the same lighting and HDR per visual variant, and the variants differ.
    for condition, key in (("B", "panel_rgb"), ("C", "hdr")):
        for variant in range(2):
            assert (
                record["runs"][f"T01_{condition}_v{variant:02d}"][key]
                == record["runs"][f"T24_{condition}_v{variant:02d}"][key]
            )
        assert record["runs"][f"T01_{condition}_v00"][key] != record["runs"][f"T01_{condition}_v01"][key]


def test_derived_scenes(tmp_path):
    config, record = _generate(tmp_path, "scenes")
    setting = load_setting("grimo24_v1")
    room_name = setting["room"]["asset"]
    for name, run in record["runs"].items():
        scene = json.loads(Path(run["scene_config"]).read_text())
        assert scene["randomization"]["seed"] == run["seeds"][0]
        assert scene["randomization"].get("seed_per_env", False) == (len(run["layouts"]) > 1)
        assert scene["task"]["episode_length_s"] == setting["time_limits"][run["task"]]["limit_s"]
        num_envs = len(run["layouts"])
        assert config["runs"][name]["environment_builder"]["num_envs"] == num_envs
        assert config["runs"][name]["rollout_limit"] == {"num_episodes": num_envs}
        room = next(asset for asset in scene["assets"] if asset["name"] == room_name)
        hidden = [asset["prim_path"] for asset in scene["assets"] if asset["name"].startswith("eval_hidden_")]
        if run["condition"] == "B":
            layer = Path(room["usd_path"]).read_text()
            assert layer.count(f"float inputs:intensity = {run['panel_intensity']:.1f}") == 6
        elif run["condition"] == "A":
            assert room["usd_path"].endswith("room.usda")
        assert hidden == (setting["conditions"]["C"]["hidden_room_prims"] if run["condition"] == "C" else [])
        assert bool(scene["light"].get("texture_file")) == (run["condition"] == "C")
        for asset in scene["assets"]:
            if asset.get("visible_in_replay") is not None:
                assert asset.get("visible", True) == asset["visible_in_replay"]
                assert asset.get("enabled", True) or not asset["visible_in_replay"]
    yaml.safe_dump(config)


def test_condition_a_layouts_share_runs(tmp_path):
    config, record = _generate(tmp_path, "packed", num_layouts=10, layouts_per_run=4)
    assert record["camera_render"] == {"max_bounces": 4, "dlss_mode": "quality"}
    assert all(run["environment"]["camera_capture"]["export_render"] for run in config["runs"].values())
    assert sorted(name for name in record["runs"] if name.startswith("T01_A_")) == [
        "T01_A_l00-03",
        "T01_A_l04-07",
        "T01_A_l08-09",
    ]
    seed_base = record["setting"]["seed_base"]
    assert record["runs"]["T01_A_l08-09"]["seeds"] == [seed_base + 8, seed_base + 9]
    assert sorted(name for name in record["runs"] if name.startswith("T01_B_")) == ["T01_B_v00", "T01_B_v01"]
    assert record["runs"]["T01_B_v01"]["layouts"] == [5, 6, 7, 8, 9]


def test_condition_c_lays_a_floor(tmp_path):
    setting = load_setting("grimo24_v1")
    floor = setting["conditions"]["C"]["floor"]
    floor_dir = _write_floors(tmp_path / "floors", setting)
    _, record = setting_experiment(
        "grimo24_v1",
        ["C"],
        None,
        _write_hdrs(tmp_path / "hdrs", setting),
        tmp_path / "scenes",
        "mobile",
        ["T01", "T24"],
        "localhost",
        8000,
        1,
        "",
        floor_dir=floor_dir,
    )
    floors = [record["runs"][f"T01_C_v{variant:02d}"]["floor"] for variant in range(setting["visual_variants"])]
    # Every visual variant has its own floor, and every task sees the same floor per visual variant.
    assert len(floor["textures"]) == setting["visual_variants"]
    assert floors == list(floor["textures"])
    assert floors == [record["runs"][f"T24_C_v{variant:02d}"]["floor"] for variant in range(setting["visual_variants"])]
    for run in record["runs"].values():
        scene = json.loads(Path(run["scene_config"]).read_text())
        room = next(asset for asset in scene["assets"] if asset["name"] == setting["room"]["asset"])
        # The surface paint layer sits on the floor layer.
        layer = Path(room["usd_path"]).with_name(f"C_v{run['visual_variant']:02d}_room.usda").read_text()
        assert str((floor_dir / floor["textures"][run["floor"]]["file"]).resolve()) in layer
        assert "Collision" not in layer


def test_floors_are_never_reused():
    setting = load_setting("grimo24_v1")
    floor = setting["conditions"]["C"]["floor"]
    floors = floor_order(setting, floor)
    assert len(floors) == len(set(floors)) == setting["visual_variants"]
    too_few = {**floor, "textures": dict(list(floor["textures"].items())[: setting["visual_variants"] - 1])}
    with pytest.raises(AssertionError):
        floor_order(setting, too_few)


def test_condition_c_surface_colors_cover_every_task():
    setting = load_setting("grimo24_v1")
    paint = setting["conditions"]["C"]["surface_color"]
    assert sorted(paint["tasks"]) == sorted(scene_paths())
    for task, path in scene_paths().items():
        scene = json.loads(path.read_text())
        enabled = {asset["name"] for asset in scene["assets"] if asset.get("enabled", True)}
        assert set(paint["tasks"][task]["objects"]) <= enabled
        assert set(paint["tasks"][task]["surfaces"]) <= set(paint["surfaces"])
        for name, surfaces in paint["tasks"][task].get("extra_surfaces", {}).items():
            assert name in paint["tasks"][task]["objects"]
            assert set(surfaces) <= set(paint["surfaces"])


def test_condition_c_paints_the_support_surface(tmp_path):
    from pxr import Usd, UsdGeom, UsdPhysics, UsdShade

    from scene_builder.config import load_scene_config

    setting = load_setting("grimo24_v1")
    paint = setting["conditions"]["C"]["surface_color"]
    hdr_dir = _write_hdrs(tmp_path / "hdrs", setting)
    floor_dir = _write_floors(tmp_path / "floors", setting)
    config, record = setting_experiment(
        "grimo24_v1", ["C"], None, hdr_dir, tmp_path / "scenes", "mobile", sorted(paint["tasks"]), "localhost", 8000,
        1, "", floor_dir=floor_dir,
    )  # fmt: skip
    assert len(config["runs"]) == 24 * setting["visual_variants"]
    counts = {}
    for name, run in record["runs"].items():
        # Every visual variant, and so every HDR and floor, has two same, two near and one recorded surface.
        matches = [surface["match"] for surface in run["layout_surfaces"]]
        assert matches == paint["layout_matches"]
        assert sorted(matches) == ["near", "near", "recorded", "same", "same"]
        task_paint = paint["tasks"][run["task"]]
        for surface in run["layout_surfaces"]:
            counts.setdefault((run["task"], surface["match"]), []).append(surface["matched_object"])
            if surface["match"] == "recorded":
                assert surface["surfaces"] == [] and surface["surface_color"] is None
                continue
            assert surface["object_color"] == task_paint["objects"][surface["matched_object"]]
            painted, target = (linear_to_lab(hex_to_linear(surface[key])) for key in ("surface_color", "object_color"))
            if surface["match"] == "same":
                assert surface["surface_color"] == surface["object_color"]
            else:
                # Hex colors are rounded to 8 bits.
                low, high = paint["near_delta_e"]
                assert low - 1 < np.linalg.norm(painted - target) < high + 1
            # The cooktop only takes the colors a cooktop can have.
            on_cooktop = surface["matched_object"] in task_paint.get("extra_surfaces", {})
            assert ("cooktop_glass" in surface["surfaces"]) == on_cooktop
        if run["visual_variant"] > 0:
            continue
        # The room's paint layer sits on the variant's floor layer, and each environment binds its own materials.
        scene = json.loads(Path(run["scene_config"]).read_text())
        env_materials = scene.pop("env_materials")
        assert load_scene_config(run["scene_config"]).env_materials == env_materials
        room = next(asset for asset in scene["assets"] if asset["name"] == setting["room"]["asset"])
        floor_layer = Path(room["usd_path"]).with_name(f"C_v{run['visual_variant']:02d}_room.usda")
        stage, recorded_stage = Usd.Stage.Open(room["usd_path"]), Usd.Stage.Open(str(floor_layer))
        assert stage.GetPrimAtPath("/Room/EvalFloor/Floor")
        assert not stage.GetPrimAtPath("/Room/EvalFloor/Ground")
        for layout, surface, bindings in zip(run["layouts"], run["layout_surfaces"], env_materials, strict=True):
            painted = [prim_path for key in surface["surfaces"] for prim_path in paint["surfaces"][key]]
            assert len(bindings) == len(painted)
            assert set(bindings.values()) <= {f"{room['name']}/EvalSurface/Paint_l{layout:03d}"}
            for prim_path, target in zip(painted, bindings, strict=True):
                # A material subset has become a mesh of its own, as the renderer ignores materials bound to subsets.
                recorded_prim = recorded_stage.GetPrimAtPath(f"/Room/{prim_path}")
                prim = stage.GetPrimAtPath(target.replace(room["name"], "/Room", 1))
                assert prim.GetTypeName() == "Mesh", target
                assert not prim.HasAPI(UsdPhysics.CollisionAPI), target
                material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
                recorded, _ = UsdShade.MaterialBindingAPI(recorded_prim).ComputeBoundMaterial()
                assert material.GetPath() == recorded.GetPath(), target
                # The renderer overwrites this relationship.
                assert UsdShade.MaterialBindingAPI(prim).GetDirectBindingRel().GetTargets(), target
                if recorded_prim.IsA(UsdGeom.Subset):
                    faces = UsdGeom.Mesh(prim).GetFaceVertexCountsAttr().Get()
                    assert len(faces) == len(UsdGeom.Subset(recorded_prim).GetIndicesAttr().Get()), target
                    assert not stage.GetPrimAtPath(recorded_prim.GetParent().GetPath()).IsActive()
            if painted:
                shader = stage.GetPrimAtPath(f"/Room/EvalSurface/Paint_l{layout:03d}/Surface")
                color = np.array(shader.GetAttribute("inputs:diffuseColor").Get())
                assert np.allclose(color, hex_to_linear(surface["surface_color"]), atol=0.01)
    for (task, match), objects in counts.items():
        assert len(objects) == {"same": 20, "near": 20, "recorded": 10}[match]
        if match != "recorded":
            turns = [objects.count(name) for name in paint["tasks"][task]["objects"]]
            assert max(turns) - min(turns) <= 1


def test_near_surface_colors_differ_between_layouts():
    setting = load_setting("grimo24_v1")
    paint = setting["conditions"]["C"]["surface_color"]
    matches = [surface_match(setting, paint, "T01", layout) for layout in range(setting["layouts"])]
    near = [tuple(match.rgb) for match in matches if match.match == "near"]
    assert len(near) == len(set(near)) == 20


def test_development_matches_condition_a_scenery_and_time_with_independent_seed(tmp_path):
    from projects.grimo.evaluation.eval_setting import eval_runs
    from scene_builder.config import load_scene_config
    from sharpa_bench.agents.trial import development_scene

    setting = load_setting("grimo24_v1")
    for task, source in scene_paths().items():
        original = json.loads(source.read_text())
        path = development_scene(source, 51, tmp_path)
        load_scene_config(path)
        dev = json.loads(path.read_text())
        (run,) = eval_runs(setting, task, source, ["A"], 1, None, tmp_path, 1)
        assert dev["assets"] == run.scene["assets"]
        standalone = json.loads(development_scene(source, None, tmp_path).read_text())
        assert standalone["randomization"]["seed"] == original["randomization"]["seed"]
        assert standalone["task"] == dev["task"] == run.scene["task"]
        assert dev["task"] == {**original["task"], "episode_length_s": setting["time_limits"][task]["limit_s"]}
        assert dev["randomization"]["seed"] == 51
        assert run.scene["randomization"]["seed"] == setting["seed_base"]
        assert run.scene["task"]["episode_length_s"] == setting["time_limits"][task]["limit_s"]
        for before, after in zip(original["assets"], dev["assets"], strict=True):
            if not before.get("enabled", True) and before.get("visible_in_replay"):
                assert after["enabled"] and after["visible"] and after["collision_enabled"]
                assert after["type"] == "static" and after["static_scenery"]
                assert not after.get("replay_visual_only")
            else:
                assert after["type"] == before["type"]
                assert after.get("collision_enabled", True) == before.get("collision_enabled", True)


@pytest.mark.parametrize("task", ["T21", "T22"])
def test_static_scenery_bakes_pose_and_keeps_colliders(tmp_path, task):
    from pxr import Usd, UsdGeom, UsdPhysics

    from scene_builder.config import load_scene_config
    from scene_builder.usd_overrides import prepare_usd_assets
    from sharpa_bench.agents.trial import development_scene

    cfg = load_scene_config(development_scene(scene_paths()[task], 51, tmp_path))
    paths = prepare_usd_assets(cfg, tmp_path)
    stage = Usd.Stage.Open(paths["low_collision_room"])
    cabinet = next(a for a in cfg.assets if a.name == "cabinet_middle")
    prim = stage.GetPrimAtPath("/Asset/" + cabinet.prim_path)
    cache = UsdGeom.XformCache()
    door = cache.GetLocalToWorldTransform(prim.GetChild("DoorR")) * cache.GetLocalToWorldTransform(prim).GetInverse()
    if task == "T22":
        assert abs(door.ExtractRotation().GetAngle()) == pytest.approx(90, abs=1e-4)
    for item in cfg.assets:
        if not item.static_scenery or not item.parent_id:
            continue
        root = stage.GetPrimAtPath("/Asset/" + item.prim_path)
        children = list(Usd.PrimRange(root))
        assert not any(p.IsA(UsdPhysics.Joint) or p.HasAPI(UsdPhysics.RigidBodyAPI) for p in children), item.name
        if any(p.IsA(UsdGeom.Mesh) for p in children):
            assert any(
                p.HasAPI(UsdPhysics.CollisionAPI) and UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get()
                for p in children
            ), item.name
