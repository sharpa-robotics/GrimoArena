# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Configuration and replay contracts without a running simulator."""

import json
from copy import deepcopy
from dataclasses import asdict
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from scene_builder.config import AppearanceCfg, PlacementCfg, RandomizationCfg, load_scene_config
from scene_builder.snapshot import prepare_replay_snapshot, replay_build_key


def recording():
    scene = {
        "assets": [{
            "name": "mug",
            "enabled": True,
            "type": "rigid",
            "usd_path": "mug.usd",
            "material_paths": ["visual"],
            "material": {"color": [0.2, 0.3, 0.4]},
            "t_E_O": [1, 2, 3],
            "q_E_O": [1, 0, 0, 0],
        }],
        "light": {"enabled": True, "intensity": 1000, "color": [1, 1, 1]},
    }
    cfg = RandomizationCfg(
        enabled=True,
        appearance={"mug": AppearanceCfg(roughness=(0, 1), color_rgb=[[1, 0, 0], [0, 1, 0]])},
    )
    scene["randomization"] = asdict(cfg)
    return {
        "scene": scene,
        "scene_state": {
            "scene": deepcopy(scene),
            "reset_epoch": 5,
            "materials": {"mug": {"color": [0.2, 0.3, 0.4], "roughness": 0.5}},
        },
    }


def test_randomization_defaults_and_invalid_ranges(tmp_path):
    assert not RandomizationCfg().enabled
    for value in ([2, 1], [0, float("nan")], [True, 1]):
        with pytest.raises(ValueError):
            PlacementCfg(offset_x_m=value)
    with pytest.raises(ValueError):
        PlacementCfg(yaw_offset_deg=(-181, 181))
    with pytest.raises(ValueError):
        AppearanceCfg(roughness=(-0.1, 1))
    path = tmp_path / "scene.json"
    path.write_text(
        json.dumps({
            "assets": [],
            "light": {},
            "randomization": {
                "enabled": True,
                "seed": 9,
                "placement": {"robot": {"yaw_offset_deg": [-10, 10]}},
            },
        })
    )
    cfg = load_scene_config(path).randomization
    assert cfg.placement["robot"].yaw_offset_deg == (-10, 10)
    assert cfg.seed == 9


@pytest.mark.parametrize(
    "enabled,robot_enabled,mug_enabled", [(False, True, True), (True, False, False), (True, False, True)]
)
def test_disabled_placement_targets_keep_nominal_pose_and_reset(enabled, robot_enabled, mug_enabled):
    from isaaclab_arena.tests.dummy_object import DummyObject
    from isaaclab_arena.utils.bounding_box import AxisAlignedBoundingBox
    from isaaclab_arena.utils.pose import Pose
    from scene_builder.config import SceneAssetCfg, SceneCfg, SceneLightCfg
    from scene_builder.placement import attach_placement

    cfg = SceneCfg(
        assets=[
            SceneAssetCfg(name=name, usd_path=f"{name}.usd", type=kind, t_E_O=[0, 0, 0], q_E_O=[1, 0, 0, 0])
            for name, kind in (("ground", "static"), ("mug", "rigid"))
        ],
        light=SceneLightCfg(),
        relations=[
            {"subject": "ground", "kind": "is_anchor"},
            {"subject": "robot", "kind": "on", "reference": "ground"},
            {"subject": "mug", "kind": "on", "reference": "ground"},
        ],
        randomization=RandomizationCfg(
            enabled=enabled,
            placement={"robot": PlacementCfg(enabled=robot_enabled), "mug": PlacementCfg(enabled=mug_enabled)},
        ),
    )
    objects = {
        name: DummyObject(name, AxisAlignedBoundingBox((0, 0, 0), (1, 1, 1)), initial_pose=Pose.identity())
        for name in ("ground", "mug", "robot")
    }
    robot = objects.pop("robot")
    robot.event_config = SimpleNamespace(reset_robot=SimpleNamespace(params={}))
    with patch("isaaclab_arena.relations.warp_mesh_manager.WarpMeshAndSphereCache") as geometry:
        geometry.return_value.get_collision_mesh.return_value = None
        params = attach_placement(SimpleNamespace(assets=objects), robot, cfg)
    assert robot.is_anchor
    assert robot.has_pose_reset_event
    assert robot.event_config.reset_robot.params == {}
    assert robot.get_initial_pose() == Pose.identity()
    if enabled and mug_enabled:
        assert params is not None and params.resolve_on_reset
        assert set(params.yaw_ranges_rad) == {"mug"}
        assert not objects["mug"].is_anchor
    else:
        assert params is None
        assert objects["mug"].is_anchor
        assert objects["mug"].has_pose_reset_event


def test_embedded_randomization_resources_are_relative_to_scene(tmp_path, monkeypatch):
    resources = tmp_path / "resources"
    resources.mkdir()
    for name in ("wood.mdl", "studio.hdr"):
        (resources / name).touch()
    path = tmp_path / "scene.json"
    data = {
        "assets": [],
        "light": {},
        "randomization": {
            "enabled": True,
            "appearance": {"mug": {"materials": [{"mdl_path": "resources/wood.mdl"}]}},
            "light": {"texture_files": ["resources/studio.hdr"]},
        },
    }
    path.write_text(json.dumps(data))
    monkeypatch.chdir(resources)
    cfg = load_scene_config(path)
    assert cfg.randomization.appearance["mug"].materials == [{"mdl_path": str(resources / "wood.mdl")}]
    assert cfg.randomization.light["texture_files"] == [str(resources / "studio.hdr")]
    # Snapshot serialization must retain the complete, reloadable configuration.
    path.write_text(json.dumps(asdict(cfg)))
    assert load_scene_config(path) == cfg


@pytest.mark.parametrize(
    "value",
    [
        None,
        "random.yaml",
        [],
        {"unknown": True},
        {"placement": {"robot": {"yaw_offset_deg": [20, -20]}}},
    ],
)
def test_invalid_embedded_randomization_is_rejected(tmp_path, value):
    path = tmp_path / "scene.json"
    path.write_text(json.dumps({"assets": [], "light": {}, "randomization": value}))
    with pytest.raises(ValueError, match="Invalid D01 scene configuration"):
        load_scene_config(path)


def test_replay_draw_is_stable_and_preserves_layout():
    source = recording()
    original = deepcopy(source)
    args = dict(mode="random", seed=123, variant_id="a", recording_id="source1")
    first = prepare_replay_snapshot(source, **args)
    assert first == prepare_replay_snapshot(source, **args)
    assert source == original
    assert first["replay_scene_state"]["scene"]["assets"] == source["scene"]["assets"]
    assert "randomization" not in first["replay_scene_state"]["scene"]
    assert first["replay_scene_state"]["scene"]["relations"] == []
    assert first["replay_scene_state"]["scene"]["object_references"] == []
    changed = prepare_replay_snapshot(source, **dict(args, recording_id="source2"))
    assert first["replay_scene_state"]["materials"] != changed["replay_scene_state"]["materials"]
    assert replay_build_key(first) == replay_build_key(changed)
    recorded = prepare_replay_snapshot(source, **dict(args, mode="recorded"))
    assert recorded["replay_scene_state"]["materials"] == source["scene_state"]["materials"]


def test_existing_traces_keep_their_saved_randomization():
    source = recording()
    legacy = deepcopy(source)
    legacy["scene_state"]["randomization"] = legacy["scene_state"]["scene"].pop("randomization")
    args = dict(mode="random", seed=123, variant_id="a", recording_id="source1")
    assert (
        prepare_replay_snapshot(legacy, **args)["replay_scene_state"]
        == prepare_replay_snapshot(source, **args)["replay_scene_state"]
    )


def test_replay_randomization_is_independent_of_online_enabled():
    source = recording()
    source["scene_state"]["scene"]["randomization"]["enabled"] = False
    original = deepcopy(source)
    args = dict(seed=42, variant_id="offline", recording_id="source")
    random = prepare_replay_snapshot(source, mode="random", **args)
    recorded = prepare_replay_snapshot(source, mode="recorded", **args)
    assert random["replay_scene_state"]["materials"] != source["scene_state"]["materials"]
    assert random["replay_appearance"]["sampled_channels"] == ["mug.color", "mug.roughness"]
    draws = random["replay_appearance"]["samples"]
    assert draws["mug.color"]["value"] == random["replay_scene_state"]["materials"]["mug"]["color"]
    assert draws["mug.roughness"]["value"] == random["replay_scene_state"]["materials"]["mug"]["roughness"]
    assert draws["mug.color"]["seed"] != draws["mug.roughness"]["seed"]
    assert recorded["replay_scene_state"]["materials"] == source["scene_state"]["materials"]
    assert source == original


def test_replay_override_replaces_rules_and_recorded_ignores_it():
    source = recording()
    original = deepcopy(source)
    rules = {"appearance": {"mug": {"color_rgb": [[0, 0, 1]]}}, "light": {"intensity": [321, 321]}}
    args = dict(seed=42, variant_id="override", recording_id="source", appearance_rules=rules)
    result = prepare_replay_snapshot(source, mode="random", **args)
    actual = result["replay_scene_state"]
    assert actual["materials"]["mug"] == {"color": [0, 0, 1], "roughness": 0.5}
    assert actual["scene"]["light"]["intensity"] == 321
    assert actual["scene"]["assets"] == source["scene_state"]["scene"]["assets"]
    recorded = prepare_replay_snapshot(source, mode="recorded", **args)
    assert recorded["replay_scene_state"]["materials"] == original["scene_state"]["materials"]
    assert recorded["replay_scene_state"]["scene"]["light"]["intensity"] == 1000
    assert source == original
    assert rules["appearance"]["mug"] == {"color_rgb": [[0, 0, 1]]}


@pytest.mark.parametrize("rules", [{}, {"appearance": {"mug": {"enabled": False, "color_rgb": [[1, 1, 1]]}}}])
def test_empty_or_disabled_override_keeps_recorded_appearance(rules):
    source = recording()
    result = prepare_replay_snapshot(
        source, mode="random", seed=42, variant_id="empty", recording_id="source", appearance_rules=rules
    )
    assert result["replay_scene_state"]["materials"] == source["scene_state"]["materials"]
    assert result["replay_appearance"]["sampled_channels"] == []


def test_override_targets_must_exist_in_recording():
    with pytest.raises(ValueError, match="unknown.*material_paths"):
        prepare_replay_snapshot(
            recording(),
            mode="random",
            seed=42,
            variant_id="bad",
            recording_id="source",
            appearance_rules={"appearance": {"unknown": {"color_rgb": [[1, 1, 1]]}}},
        )


def test_build_key_keeps_static_geometry_and_shared_resources():
    source = recording()
    changed = deepcopy(source)
    changed["scene_state"]["reset_epoch"] += 1
    assert replay_build_key(source) == replay_build_key(changed)
    changed["scene"]["light"]["intensity"] += 1
    assert replay_build_key(source) != replay_build_key(changed)


def test_prepared_build_key_keeps_channels_that_are_not_restored():
    def prepare(source):
        return prepare_replay_snapshot(source, mode="recorded", seed=42, variant_id="", recording_id="a")

    source = recording()
    key = replay_build_key(prepare(source))
    changed = deepcopy(source)
    state = changed["scene_state"]
    asset = state["scene"]["assets"][0]
    # Both build-time and sampled colors will be overwritten on each trajectory.
    asset["material"]["color"] = [0, 0, 0]
    state["materials"]["mug"]["color"] = [1, 1, 1]
    assert replay_build_key(prepare(changed)) == key
    asset["material"]["metallic"] = 0.7  # Not among this trace's restored channels.
    assert replay_build_key(prepare(changed)) != key

    contact = deepcopy(source)
    scene = contact["scene_state"]["scene"]
    scene["contact_materials"] = {"lit": {"material": "mug/D01Material", "on_contact": {"color": [1, 0, 0]}}}
    old_key = replay_build_key(prepare(contact))
    scene["assets"][0]["material"]["color"] = [0, 0, 0]
    assert replay_build_key(prepare(contact)) != old_key

    changed = deepcopy(source)
    state = changed["scene_state"]
    # Two objects can use the same relative prim path. Their target names still matter.
    second = dict(state["scene"]["assets"][0], name="second")
    state["scene"]["assets"].append(second)
    old_key = replay_build_key(prepare(changed))
    state["materials"]["second"] = state["materials"].pop("mug")
    assert replay_build_key(prepare(changed)) != old_key

    legacy = deepcopy(source)
    del legacy["scene_state"]
    old_key = replay_build_key(prepare(legacy))
    legacy["scene"]["assets"][0]["material"]["color"] = [0, 0, 1]
    assert replay_build_key(prepare(legacy)) != old_key
