# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Check opt-in source USD display without binding it to a room name."""

import json
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from scene_builder.config import load_scene_config, scene_config_path


def test_default_scene_is_grimo_t01():
    assert scene_config_path() == Path(__file__).parents[2] / "projects/grimo/scenes/T01_return_desk_stationery.json"
    assert load_scene_config().task["id"] == "T01"


def test_a_model_left_as_an_lfs_pointer_says_how_to_download_it(tmp_path):
    model = tmp_path / "room.usda"
    path = tmp_path / "scene.json"
    path.write_text(json.dumps({"assets": [{"name": "room", "usd_path": "room.usda"}], "light": {}}))
    with pytest.raises(ValueError, match="USD missing.*git lfs pull"):
        load_scene_config(path)
    model.write_text("version https://git-lfs.github.com/spec/v1\noid sha256:0\nsize 1\n")
    with pytest.raises(ValueError, match="room: USD not downloaded.*git lfs pull"):
        load_scene_config(path)
    model.write_text("#usda 1.0\n")
    assert load_scene_config(path).assets[0].usd_path == str(model)


def test_dependency_paths_are_relative_to_scene_file(tmp_path):
    mdl = tmp_path / "mdl"
    mdl.mkdir()
    path = tmp_path / "scene.json"
    path.write_text(json.dumps({"assets": [], "light": {}, "dependency_search_paths": ["mdl"]}))
    assert load_scene_config(path).dependency_search_paths == [str(mdl)]
    mdl.rmdir()
    with pytest.raises(ValueError, match="missing"):
        load_scene_config(path)


def test_contact_pair_can_change_a_third_objects_material(tmp_path):
    base = Path(__file__).parents[2] / "projects/grimo/scenes/T14_install_light_bulb.json"
    scene = json.loads(base.read_text())
    for asset in scene["assets"]:
        if asset.get("usd_path"):
            asset["usd_path"] = str((base.parent / asset["usd_path"]).resolve())
    rule = scene["contact_materials"]["bulb_lit"]
    del rule["point_in_cylinder"]
    rule.update(first="bulb_storage_box", second="lamp_stand", release_substeps=None)
    path = tmp_path / "scene.json"
    path.write_text(json.dumps(scene))
    cfg = load_scene_config(path)
    assert cfg.contact_materials["bulb_lit"].material == "light_bulb/GlobeMaterial"
    rule["second"] = "missing/tip"
    path.write_text(json.dumps(scene))
    with pytest.raises(ValueError, match="unknown or disabled asset"):
        load_scene_config(path)


def test_source_usd_options_work_with_arbitrary_asset_names():
    asset = replace(load_scene_config().assets[0], name="warehouse", viewer_source_usd=True, preserve_lights=True)
    with TemporaryDirectory() as directory:
        root = Path(directory)
        (root / "warehouse.usda").touch()
        entry = asdict(asset)
        entry["usd_path"] = "warehouse.usda"
        path = root / "scene.json"
        path.write_text(json.dumps({"assets": [entry], "light": {"enabled": False}}))
        loaded = load_scene_config(path).assets[0]
        assert loaded.name == "warehouse"
        assert loaded.viewer_source_usd and loaded.preserve_lights
        assert loaded.usd_path == str(root / "warehouse.usda")


@pytest.mark.parametrize("asset_type", ["rigid", "articulation", "visual"])
def test_source_usd_display_requires_static_geometry(asset_type):
    with pytest.raises(ValueError, match="requires a static asset"):
        replace(load_scene_config().assets[0], type=asset_type, viewer_source_usd=True)


def test_articulation_preserves_per_link_mass():
    asset = replace(load_scene_config().assets[0], type="articulation", viewer_source_usd=False)
    assert asset.mass_kg is None
    with pytest.raises(ValueError, match="requires a rigid or kinematic asset"):
        replace(asset, mass_kg=1.0)


@pytest.mark.parametrize("field", ["viewer_source_usd", "preserve_lights"])
def test_display_flags_reject_non_boolean_values(field):
    with pytest.raises(ValueError, match="must be booleans"):
        replace(load_scene_config().assets[0], **{field: "false"})
