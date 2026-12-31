# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Check the scene handed to the interactive D01 preview without starting a simulator."""

import asyncio
import json
import numpy as np
import struct
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from scene_builder.config import load_scene_config
from sharpa_d01.preview import task_preview


def _preview(tmp_path, scene_config=None):
    args = SimpleNamespace(
        scene_config=scene_config,
        scene="T16_tongs_food_to_pot.json",
        steps=3000,
        window_width=1280,
        window_height=720,
        preview_fps=30,
        render_quality="full",
        realtime=True,
        joint_panel_port=8791,
    )
    with patch.object(task_preview.tempfile, "mkdtemp", return_value=str(tmp_path)):
        return task_preview.PreviewSupervisor(args)


def test_custom_scene_uses_its_own_viewer_and_joint_panel(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(task_preview, "TASKS", tmp_path / "no_grimo")
    scene = tmp_path / "new room.json"
    config = {
        "viewer": {"eye": [1, 2, 3], "lookat": [0, 0, 1]},
        "assets": [
            {"name": "room", "type": "background"},
            {"name": "cabinet", "type": "articulation"},
            {"name": "cup", "type": "rigid"},
            {"name": "wall"},
            {"name": "hidden", "type": "rigid", "visible": False},
        ],
    }
    scene.write_text(json.dumps(config))
    preview = _preview(tmp_path, scene.relative_to(tmp_path))
    assert preview.paths == {scene.name}
    assert preview.initial_scene == scene.name
    entry = preview.state()["scenes"][0]
    assert entry["dynamic"] == [{"name": "cabinet", "jointed": True}, {"name": "cup", "jointed": False}]
    assert entry["static"] == ["wall"]
    command = preview.preview_command(preview.initial_scene)
    assert command[command.index("--scene_config") + 1] == str(scene)
    assert command[command.index("--preview") + 1] == "third_person"
    assert command[command.index("--viz") + 1] == "ovrtx"
    assert command[command.index("--joint_panel_port") + 1] == "8791"
    assert "--preview_eye" not in command and "--preview_lookat" not in command
    assert "--no-realtime" not in command
    assert command[command.index("--render-quality") + 1] == "full"
    assert command[command.index("--physics-solver") + 1] == "mujoco_cpu"
    preview.args.realtime = False
    command = preview.preview_command(preview.initial_scene, physics_solver="mujoco_warp", render_quality="performance")
    assert "--no-realtime" in command
    assert command[command.index("--physics-solver") + 1] == "mujoco_warp"
    assert command[command.index("--render-quality") + 1] == "performance"


def test_custom_scene_without_viewer_follows_robot_pose(tmp_path):
    scene = tmp_path / "room.json"
    robot = {"t_E_B": [4, 2, 0], "q_E_B": [0.5**0.5, 0, 0, 0.5**0.5]}
    scene.write_text(json.dumps({"robot": robot, "assets": []}))
    preview = _preview(tmp_path, scene)
    command = preview.preview_command(preview.initial_scene)
    eye = command.index("--preview_eye") + 1
    lookat = command.index("--preview_lookat") + 1
    assert list(map(float, command[eye : eye + 3])) == pytest.approx([5.9, 0.6, 1.85])
    assert list(map(float, command[lookat : lookat + 3])) == pytest.approx([4.0, 2.45, 0.9])


def test_grimo_picker_keeps_full_room_and_initial_task(tmp_path):
    preview = _preview(tmp_path)
    assert preview.scenes[0]["path"] == task_preview.FULL_ROOM
    assert preview.initial_scene == "T16_tongs_food_to_pot.json"
    assert preview.initial_scene in preview.paths
    for entry in preview.scenes[1:]:
        assert entry["name_en"] == entry["task"]["name"]
    command = preview.preview_command(preview.initial_scene)
    assert command[command.index("--scene_config") + 1] == str(task_preview.TASKS / preview.initial_scene)


@pytest.mark.parametrize(
    ("address", "expected"),
    [
        (("127.0.0.1", 9412), "http://127.0.0.1:9412"),
        (("0.0.0.0", 9413), "http://127.0.0.1:9413"),
        (("::", 9414, 0, 0), "http://[::1]:9414"),
    ],
)
def test_web_button_uses_browser_address_of_task_picker(address, expected):
    assert task_preview._browser_url(address) == expected


def test_simulator_receives_picker_url_across_scene_reloads(tmp_path, toy_scene):
    preview = _preview(tmp_path, toy_scene)
    preview.web_url = "http://127.0.0.1:19995"
    with patch.object(task_preview, "stop_child"), patch.object(asyncio, "create_subprocess_exec") as start:
        asyncio.run(preview.switch(toy_scene.name))
        asyncio.run(preview.switch(toy_scene.name, {"seed": 15}))
    assert start.await_count == 2
    for call in start.await_args_list:
        assert call.kwargs["env"][task_preview.WEB_PANEL_URL_ENV] == preview.web_url


def test_physics_switch_preserves_layout_and_quality_and_stops_before_starting(tmp_path, toy_scene):
    preview = _preview(tmp_path, toy_scene)
    events = []

    async def stop(child):
        events.append(("stop", child))

    async def launch(*command, **kwargs):
        events.append(("start", command, kwargs["env"]))
        return SimpleNamespace(returncode=None)

    async def check():
        await preview.switch(toy_scene.name)
        await preview.switch(toy_scene.name, {"seed": 15})
        previous, layout = preview.child, preview.layout
        prior_command = events[-1][1]
        await preview.switch(toy_scene.name, revision=2, physics_solver="mujoco_warp", render_quality="performance")
        assert events[-2] == ("stop", previous)
        _, command, env = events[-1]
        assert env[task_preview.PREVIEW_REVISION_ENV] == "3"
        assert command[command.index("--physics-solver") + 1] == "mujoco_warp"
        assert command[command.index("--render-quality") + 1] == "performance"
        assert command[command.index("--scene_config") + 1] == prior_command[prior_command.index("--scene_config") + 1]
        assert preview.layout == layout and preview.layout["seed"] == 15
        assert preview.state()["physics_solver"] == "mujoco_warp"
        await preview.switch(toy_scene.name, revision=3, physics_solver="mujoco_warp")
        with pytest.raises(task_preview.web.HTTPConflict):
            await preview.switch(toy_scene.name, revision=2, physics_solver="mujoco_cpu")
        with pytest.raises(ValueError):
            await preview.switch(toy_scene.name, revision=3, physics_solver="fast")
        assert len(events) == 6 and preview.revision == 3
        await preview.switch(toy_scene.name, revision=3, physics_solver="mujoco_cpu")
        assert preview.revision == 4 and preview.state()["physics_solver"] == "mujoco_cpu"
        assert preview.render_quality == "performance"

    with patch.object(task_preview, "stop_child", stop), patch.object(asyncio, "create_subprocess_exec", launch):
        asyncio.run(check())


def test_web_mesh_uses_link_local_geometry_and_omits_collision_proxies(tmp_path):
    from pxr import Usd, UsdGeom, UsdPhysics

    from sharpa_d01.preview.preview_robot import robot_mesh_bytes

    path = tmp_path / "web.usda"
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(stage, 0.01)
    link = UsdGeom.Xform.Define(stage, "/base/neck_link_3")
    link.AddTranslateOp().Set((300, 0, 80))
    UsdPhysics.RigidBodyAPI.Apply(link.GetPrim())
    joint = UsdPhysics.RevoluteJoint.Define(stage, "/neck_joint_3")
    joint.CreateBody1Rel().SetTargets([link.GetPath()])
    for purpose in ("render", "proxy"):
        mesh = UsdGeom.Mesh.Define(stage, link.GetPath().AppendChild(purpose))
        mesh.CreatePurposeAttr(purpose)
        mesh.AddTranslateOp().Set((0, 0, 10))
        mesh.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (1, 2, 0), (0, 2, 0)])
        mesh.CreateFaceVertexCountsAttr([4])
        mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    stage.GetRootLayer().Save()
    data = robot_mesh_bytes(path)
    offset = 4 + struct.unpack_from("<I", data)[0]
    header = json.loads(data[4:offset])
    (part,) = header["draws"]
    assert (part["link"], part["joint"], part["count"]) == ("neck_link_3", "neck_joint_3", 6)
    assert header["vertices"] == 4
    vertices = np.frombuffer(data, "<f4", count=24, offset=offset).reshape(4, 6)
    np.testing.assert_allclose(vertices[:, :3].min(axis=0), (0, 0, 0.1))
    np.testing.assert_allclose(vertices[:, :3].max(axis=0), (0.01, 0.02, 0.1))
    np.testing.assert_allclose(vertices[:, 5], 1)
    assert set(np.frombuffer(data, "<u4", offset=offset + vertices.nbytes)) == set(range(4))


@pytest.fixture
def toy_scene(tmp_path):
    source = tmp_path / "toy.json"
    (tmp_path / "toy.usda").touch()
    config = {
        "assets": [{"name": "toy", "type": "rigid", "usd_path": "toy.usda"}],
        "light": {"enabled": False},
        "task": {"name": "Toy box", "id": "P02", "instruction": "Move the toy."},
        "randomization": {
            "enabled": True,
            "placement_mode": "uniform",
            "placement": {"toy": {"offset_x_m": [-0.02, 0.02]}},
        },
    }
    source.write_text(json.dumps(config))
    return source


def test_custom_task_title_is_independent_of_instruction(tmp_path, toy_scene):
    entry = _preview(tmp_path, toy_scene).scenes[0]
    assert entry["name_en"] == entry["name_zh"] == entry["task"]["name"] == "Toy box"
    assert entry["task"]["instruction"] == "Move the toy."
    assert entry["translations"] == {}


def test_local_translations_do_not_replace_authored_task_text(tmp_path, toy_scene):
    translations = {"en": {"Toy box": "Box of toys"}, "zh": {"Move the toy.": "Translated instruction."}}
    path = toy_scene.parent / "i18n" / toy_scene.name
    path.parent.mkdir()
    path.write_text(json.dumps(translations))
    entry = _preview(tmp_path, toy_scene).scenes[0]
    assert entry["translations"] == translations
    assert entry["task"] == json.loads(toy_scene.read_text())["task"]


def test_randomization_copy_keeps_asset_references_and_original_task(tmp_path, toy_scene):
    original = toy_scene.read_bytes()
    entry = _preview(tmp_path, toy_scene).scenes[0]
    assert entry["id"] == "P02" and entry["task"]["instruction"] == "Move the toy."
    assert entry["randomization"]["placement"]["toy"]["offset_x_m"] == [-0.02, 0.02]
    changes = {"seed": 17, "placement": {"toy": {"offset_x_m": [-0.01, 0], "yaw_offset_deg": [-90, 90]}}}
    target, rules = task_preview.preview_randomization(toy_scene, tmp_path, changes)
    assert target != toy_scene and target.name == toy_scene.name
    assert toy_scene.read_bytes() == original
    assert "viewer" not in json.loads(target.read_text())
    assert rules["seed"] == 17
    result = load_scene_config(target)
    assert result.assets == load_scene_config(toy_scene).assets
    assert result.task == entry["task"]
    assert result.randomization.placement["toy"].offset_x_m == (-0.01, 0)
    assert result.randomization.placement["toy"].yaw_offset_deg == (-90, 90)


@pytest.mark.parametrize(
    "changes",
    [
        {"seed": -1},
        {"enabled": 1},
        {"placement": {"other": {}}},
        {"placement": {"toy": {"usd_path": "elsewhere.usda"}}},
        {"placement": {"toy": {"offset_x_m": [1, 0]}}},
        {"placement": {"toy": {"offset_y_m": [float("nan"), 1]}}},
        {"placement": {"toy": {"yaw_offset_deg": [-180, 181]}}},
    ],
)
def test_invalid_randomization_does_not_stop_the_running_preview(toy_scene, tmp_path, changes):
    preview = _preview(tmp_path, toy_scene)
    preview.current = toy_scene.name
    with patch.object(task_preview, "stop_child") as stop, pytest.raises(ValueError):
        asyncio.run(preview.switch(toy_scene.name, changes))
    stop.assert_not_called()
    assert preview.layout is None and not preview.switching
