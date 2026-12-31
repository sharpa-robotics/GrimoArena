# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Contracts for complete rooms, capture pruning, replay scenery and independent reset draws."""

import json
import numpy as np
import torch
from collections import Counter
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from scipy.spatial.transform import Rotation
from weakref import ref

import pytest
from pxr import Gf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade

from scene_builder.config import (
    PlacementCfg,
    RandomizationCfg,
    SceneAssetCfg,
    SceneCfg,
    SceneLightCfg,
    load_scene_config,
    set_randomization_seed,
)
from scene_builder.snapshot import prepare_replay_snapshot, replay_build_key
from scene_builder.uniform_placement import RootPoseSampler, _separation
from scene_builder.usd_overrides import prepare_usd_assets

SCENES = Path(__file__).parents[1] / "scenes"
ENABLED = {
    "T13": {
        "desk",
        "wood_bookcase_1",
        "wood_bookcase_2",
        "white_shelf",
        "white_wardrobe",
        "mattress",
        "hanger_1",
        "hanger_2",
        "office_chair",
        "bed_frame",
        "bedside_table",
    },
    "T22": {
        "bulb_storage_box",
        "light_bulb",
        "desk",
        "wood_bookcase_1",
        "wood_bookcase_2",
        "white_shelf",
        "white_wardrobe",
        "mattress",
        "floor_storage_box",
        "bed_frame",
    },
    "T23": {
        "dining_table",
        "coffee_table",
        "red_drink_can",
        "silver_drink_can",
        "cabinet_middle_right_door",
        "mattress",
        "serving_tray",
        "red_chair",
        "blue_chair",
        "sofa",
        "bed_frame",
        "tray_white_mug",
        "cabinet_middle",
        "cabinet_left",
        "cabinet_right",
        "mini_fridge",
    },
    "T24": {
        "dining_table",
        "coffee_table",
        "cooktop",
        "hanging_frying_pan",
        "red_chair",
        "blue_chair",
        "cabinet_middle",
        "cabinet_left",
        "cabinet_right",
        "mini_fridge",
    },
}


def test_grimo_tasks_load():
    room_usd = SCENES.parents[2] / "sharpa_d01/assets/real2sim_kosmo/room.usda"
    for number in range(1, 25):
        task_id = f"T{number:02d}"
        (scene_path,) = SCENES.glob(f"{task_id}_*.json")
        cfg = load_scene_config(scene_path)
        if number <= 12:
            assert cfg.task is not None and cfg.task["id"] == task_id
        assert Path(cfg.assets[0].usd_path) == room_usd
        assert cfg.assets[0].preserve_lights and cfg.light.enabled and cfg.light.intensity == 1500
        assert not cfg.assets[0].viewer_source_usd
        assert not cfg.dependency_search_paths

    room = load_scene_config(SCENES / "room.json")
    assert Path(room.assets[0].usd_path).parent.name == "real2sim_kosmo"


def test_static_room_preview_keeps_lights_and_colliders(tmp_path):
    cfg = load_scene_config(SCENES / "static_room.json")
    (room,) = cfg.assets
    paths = prepare_usd_assets(cfg, tmp_path)
    stage = Usd.Stage.Open(paths[room.name])
    assert any(p.HasAPI(UsdPhysics.CollisionAPI) for p in stage.Traverse())
    assert sum(p.IsA(UsdLux.RectLight) for p in stage.Traverse()) == 6
    assert not any(
        p.IsA(UsdPhysics.Joint) or p.HasAPI(UsdPhysics.RigidBodyAPI) or p.HasAPI(UsdPhysics.ArticulationRootAPI)
        for p in stage.Traverse()
    )


def test_build_scene_opens_each_referenced_parent_once(tmp_path, monkeypatch):
    from scene_builder.builder import build_scene

    source = tmp_path / "furniture.usda"
    stage = Usd.Stage.CreateNew(str(source))
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/Furniture").GetPrim())
    for name in ("Top", "Leg"):
        UsdGeom.Xform.Define(stage, f"/Furniture/{name}")
    stage.GetRootLayer().Save()

    parents = [
        SceneAssetCfg(name=name, usd_path=str(source), type="background") for name in ("table", "bench", "stand")
    ]
    children = [
        SceneAssetCfg(name="table_top", parent_id="table", prim_path="Top"),
        SceneAssetCfg(name="bench_top", parent_id="bench", prim_path="Top"),
        SceneAssetCfg(name="table_leg", parent_id="table", prim_path="Leg"),
    ]
    cfg = SceneCfg(assets=parents + children, light=SceneLightCfg(enabled=False))
    opened_layers = Counter()
    stage_refs = []
    open_stage = Usd.Stage.Open

    def track_open(path):
        parent_stage = open_stage(path)
        opened_layers[Path(path).name] += 1
        stage_refs.append(ref(parent_stage))
        return parent_stage

    monkeypatch.setattr(Usd.Stage, "Open", staticmethod(track_open))
    # Backgrounds can open their own layers while creating their spawn configurations.
    build_scene(SceneCfg(assets=parents, light=cfg.light))
    expected_opens = opened_layers + Counter({"table.usda": 1, "bench.usda": 1})
    for offset in (0, 10):
        for i, child in enumerate(children, start=1):
            child.t_E_O = [offset + i, 0, 0]
            child.q_E_O = [1, 0, 0, 0]
        opened_layers.clear()
        scene = build_scene(cfg)
        assert opened_layers == expected_opens
        for child in children:
            asset = scene.assets[child.name]
            assert asset.prim_path_in_parent_usd == f"/Asset/{child.prim_path}"
            assert asset.get_initial_pose().position_xyz == pytest.approx(child.t_E_O)
        assert all(stage_ref() is None for stage_ref in stage_refs)


def test_t14_passive_trigger_starts_at_the_visible_socket_floor():
    cfg = load_scene_config(SCENES / "T14_install_light_bulb.json")
    rule = cfg.contact_materials["bulb_lit"]
    stand = next(asset for asset in cfg.assets if asset.name == rule.first)
    assert stand.type == "kinematic" and cfg.randomization.placement[stand.name].enabled
    assert Path(stand.usd_path).name == "lamp_stand_no_cord.usdz"
    stage = Usd.Stage.Open(stand.usd_path)
    root = stage.GetDefaultPrim()
    assert not root.GetPrimAtPath("SocketContact")
    socket = UsdGeom.Mesh(root.GetPrimAtPath("ReviewedVisual/mesh_011"))
    T_S_M = np.asarray(UsdGeom.XformCache().ComputeRelativeTransform(socket.GetPrim(), root)[0])
    vertices_S = np.asarray(socket.GetPointsAttr().Get()) @ T_S_M[:3, :3] + T_S_M[3, :3]
    # The underside and the visible floor each have one vertex on the bore axis.
    centers_S = vertices_S[np.linalg.norm(vertices_S[:, :2], axis=1) < 0.001]
    assert centers_S.shape == (2, 3)
    cylinder = rule.point_in_cylinder
    top_S = [*cylinder.center_xy, cylinder.z_range[1]]
    np.testing.assert_allclose(top_S, centers_S[centers_S[:, 2].argmax()], atol=1e-6)
    assert cylinder.z_range[0] < centers_S[:, 2].min()
    assert rule.second == "light_bulb" and cylinder.point_xyz == (0, 0, 0)


@pytest.mark.parametrize(
    ("body_type", "enabled", "interval"), [("kinematic", True, 1), ("kinematic", False, 2), ("rigid", True, 2)]
)
def test_mjwarp_imports_active_kinematic_poses_every_substep(body_type, enabled, interval):
    from isaaclab.envs import ManagerBasedRLEnvCfg
    from isaaclab.scene import InteractiveSceneCfg
    from isaaclab.sim import SimulationCfg
    from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg

    from sharpa_d01.config import RenderCfg, load_robot_config
    from sharpa_d01.environment import configure_simulation

    cfg = ManagerBasedRLEnvCfg(
        scene=InteractiveSceneCfg(num_envs=1, env_spacing=1.0),
        sim=SimulationCfg(physics=NewtonCfg(solver_cfg=MJWarpSolverCfg(update_data_interval=2))),
    )
    configure_simulation(
        cfg,
        physics=load_robot_config().physics,
        render=RenderCfg(),
        scene_metadata={"scene": {"assets": [{"name": "lamp_stand", "type": body_type, "enabled": enabled}]}},
    )
    assert cfg.sim.physics.solver_cfg.update_data_interval == interval


def test_sources_and_unique_bindings():
    parent = SceneAssetCfg(name="room", usd_path="room.usda", type="background")
    child = SceneAssetCfg(name="cup", parent_id="room", prim_path="Props/Cup", type="rigid")
    SceneCfg(light=SceneLightCfg(), assets=[child, parent])
    for changes in ({"usd_path": "extra.usd"}, {"prim_path": "/Cup"}, {"prim_path": "../Cup"}):
        with pytest.raises(ValueError):
            SceneAssetCfg(**(asdict(child) | changes))
    duplicate = SceneAssetCfg(**(asdict(child) | {"name": "cup2"}))
    with pytest.raises(ValueError):
        SceneCfg(light=SceneLightCfg(), assets=[parent, child, duplicate])
    with pytest.raises(ValueError):
        SceneCfg(light=SceneLightCfg(), assets=[child])


def _sampler(box_enabled=True, lid_enabled=True, extra=False):
    q = Rotation.from_euler("xyz", [12, -8, 23], degrees=True).as_quat().tolist()
    poses = {"box": [1, 2, 3, *q], "lid": [1.2, 1.8, 3.4, *q]}
    rules = {
        "box": PlacementCfg(
            enabled=box_enabled, offset_x_m=(-0.05, 0.05), offset_y_m=(-0.05, 0.05), yaw_offset_deg=(-30, 30)
        ),
        "lid": PlacementCfg(enabled=lid_enabled, follow="box"),
    }
    if extra:
        poses["other"] = poses["box"]
        rules["other"] = rules["box"]
    return RootPoseSampler(poses, rules, 42)


def test_bound_materials_are_defined(tmp_path):
    """The renderer loses an undefined material, such as one below an ``over``, in all but the first environment."""
    checked = set()
    for path in sorted(SCENES.glob("T*.json")):
        cfg = load_scene_config(str(path))
        usd_paths = prepare_usd_assets(cfg, tmp_path)
        for asset in cfg.assets:
            if asset.parent_id is not None or not asset.enabled or asset.name in checked:
                continue
            checked.add(asset.name)
            stage = Usd.Stage.Open(str(usd_paths[asset.name]))
            for prim in stage.Traverse():
                for material in UsdShade.MaterialBindingAPI(prim).GetDirectBindingRel().GetTargets():
                    assert stage.GetPrimAtPath(material).IsDefined(), f"{asset.name}: {prim.GetPath()} -> {material}"
    assert "bulb_storage_box" in checked


@pytest.mark.parametrize(("kinematic", "box_lift", "lid_lift"), [("box", 0, 0), ("lid", 0.003, 0)])
def test_kinematic_placement_height(kinematic, box_lift, lid_lift):
    sampler = _sampler(extra=True)
    sampler.set_footprints({}, [], 0.003, {kinematic})
    pose = sampler.sample([0])[0]
    for name, lift in (("box", box_lift), ("lid", lid_lift), ("other", 0.003)):
        assert pose[name][2] == pytest.approx(sampler.poses[name][2] + lift)


def test_uniform_streams_bounds_nominal_and_follow():
    sampler = _sampler()
    separate = _sampler(extra=True)
    for _ in range(50):
        rows = sampler.sample([0, 1])
        assert rows[0] == {k: v for k, v in separate.sample([0])[0].items() if k != "other"}
        assert rows[1] == {k: v for k, v in separate.sample([1])[0].items() if k != "other"}
        for row in rows:
            nominal = sampler.poses["box"]
            np.testing.assert_array_less(np.abs(np.array(row["box"][:2]) - nominal[:2]), [0.050001, 0.050001])
            assert row["box"][2] == nominal[2]
            delta = Rotation.from_quat(row["box"][3:]) * Rotation.from_quat(nominal[3:]).inv()
            angles = delta.as_euler("xyz", degrees=True)
            np.testing.assert_allclose(angles[:2], 0, atol=1e-10)
            assert abs(angles[2]) <= 30
            offset = np.array(sampler.poses["lid"][:3]) - nominal[:3]
            np.testing.assert_allclose(np.array(row["lid"][:3]) - row["box"][:3], delta.apply(offset))
            np.testing.assert_allclose(row["box"][3:], row["lid"][3:])
    assert _sampler().sample([0]) == _sampler().sample([0])
    assert _sampler().sample([0])[0] != _sampler().sample([1])[0]


def test_grouped_posture_and_recorded_draws_are_reproducible():
    q = [0, 0, 0, 1]
    poses = {"can": [1, 2, 3, *q], "robot": [0, 0, 0, *q]}
    rules = {"can": PlacementCfg(offset_x_m=(-0.05, 0.05), yaw_offset_deg=(-30, 30))}
    side = {"can": {"rotation_xyz_deg": [90, 0, 0], "offset_xyz_m": [0, 0, -0.03]}}
    groups = {"posture": {"upright": {}, "sideways": side}}
    sampler = RootPoseSampler(poses, rules, 42, groups)
    recorded = []
    sampler.add_listener(lambda rows, ids: recorded.extend(rows))
    seen = set()
    for index in range(12):
        row = sampler.sample([2])[0]
        sample = recorded[-1]
        assert row == sample["poses_xyzw"]
        group = sample["pose_groups"]["posture"]
        item = sample["placement"]["can"]
        assert item["draw_index"] == group["draw_index"] == index
        # Reconstruct both draws using only the recorded seeds, indices and scene rules.
        generator = torch.Generator().manual_seed(group["seed"])
        choices = sorted(groups["posture"])
        assert choices[torch.randint(2, (index + 1,), generator=generator)[-1]] == group["choice"]
        generator.manual_seed(item["seed"])
        x, _, yaw = torch.rand((index + 1, 3), generator=generator)[-1]
        assert item["offset_x_m"] == pytest.approx(float(x * 0.1 - 0.05))
        assert item["yaw_offset_deg"] == pytest.approx(float(yaw * 60 - 30))
        sideways = group["choice"] == "sideways"
        seen.add(group["choice"])
        assert group["offsets"] == (side if sideways else {})
        np.testing.assert_allclose(row["can"][:3], [1 + item["offset_x_m"], 2, 3 - 0.03 * sideways])
        angles = Rotation.from_quat(row["can"][3:]).as_euler("xyz", degrees=True)
        np.testing.assert_allclose(angles, [90 * sideways, 0, item["yaw_offset_deg"]], atol=1e-8)
    assert seen == set(choices)
    for replay in (recorded[-1], recorded[-1]["poses_xyzw"]):
        sampler.set_replay_sampler(lambda count, ids: [replay])
        assert sampler.sample([2])[0] == row


def test_swapped_contents_follow_both_sampled_holders():
    q = [0, 0, 0, 1]
    poses = {"left": [0, 0, 0, *q], "right": [1, 0, 0, *q], "pen": [0, 0, 0.1, *q], "glue": [1, 0, 0.2, *q]}
    rules = {
        "left": {"offset_x_m": [-0.05, 0.05]},
        "right": {"offset_y_m": [-0.05, 0.05]},
        "pen": {"follow": "left"},
        "glue": {"follow": "right"},
    }
    groups = {"contents": {"authored": {}, "swap": {"pen": {"follow": "right"}, "glue": {"follow": "left"}}}}
    cfg = RandomizationCfg(placement_mode="uniform", placement=rules, pose_groups=groups)
    sampler = RootPoseSampler(poses, cfg.placement, cfg.seed, groups)
    draws = []
    sampler.add_listener(lambda rows, ids: draws.extend(rows))
    seen = set()
    for _ in range(12):
        for row, draw in zip(sampler.sample([1, 0]), draws[-2:], strict=True):
            choice = draw["pose_groups"]["contents"]["choice"]
            seen.add(choice)
            for name, height in (("pen", 0.1), ("glue", 0.2)):
                holder = (groups["contents"][choice].get(name) or rules[name])["follow"]
                assert draw["placement"][name] == {"follow": holder}
                np.testing.assert_allclose(row[name][:3], np.add(row[holder][:3], [0, 0, height]))
    assert seen == {"swap", "authored"}


def test_impossible_layout_records_only_applied_offsets_and_pose_groups(monkeypatch):
    monkeypatch.setattr("scene_builder.uniform_placement.MAX_PLACEMENT_ATTEMPTS", 2)
    q = [0, 0, 0, 1]
    poses = {"a": [0, 0, 0.8, *q], "b": [0.5, 0, 0.8, *q], "pen": [0, 0, 0.85, *q], "robot": [0, 0, 0, *q]}
    rules = {
        "a": {"offset_x_m": [0.5, 0.5]},
        "b": {},
        "pen": {"follow": "a", "yaw_offset_deg": [45, 45]},
        "robot": {"offset_x_m": [0.25, 0.25]},
    }
    offsets = {"robot": {"offset_xyz_m": [0, 1, 0]}, "pen": {"follow": "b"}}
    groups = {"layout": {"swap": offsets}}
    cfg = RandomizationCfg(placement_mode="uniform", placement=rules, pose_groups=groups)
    sampler = RootPoseSampler(poses, cfg.placement, cfg.seed, groups)
    box = np.array([[x, y, z] for x in (-0.05, 0.05) for y in (-0.05, 0.05) for z in (0, 0.05)])
    sampler.set_footprints({"a": box, "b": box}, [], 0.0)
    draws = []
    sampler.add_listener(lambda rows, ids: draws.extend(rows))
    row = sampler.sample([0])[0]
    recorded = draws[-1]
    assert recorded["nominal_fallback"] and recorded["unresolved_conflicts"] == [["a", "b"]]
    assert recorded["placement_attempts"] == 2
    for name in ("a", "b", "pen"):
        assert row[name] == poses[name]
        item = recorded["placement"][name]
        assert item["offset_x_m"] == item["offset_y_m"] == item["yaw_offset_deg"] == 0
        assert item["draw_index"] == 1 and isinstance(item["seed"], int)
    assert recorded["placement"]["pen"]["follow"] == "a"
    assert row["robot"][:3] == [0.25, 1, 0] and recorded["placement"]["robot"]["offset_x_m"] == 0.25
    group = recorded["pose_groups"]["layout"]
    assert group["choice"] is None and group["offsets"] == {"robot": offsets["robot"]}
    assert group["draw_index"] == 1 and isinstance(group["seed"], int)


@pytest.mark.parametrize(
    ("dx", "conflicts"),
    [(0.0, []), (0.014, [["cap", "pen"]]), (-0.3, [["left", "pen"]]), (0.5, [["loose", "pen"]])],
)
def test_swapped_contents_check_other_objects_and_allow_tightly_packed_siblings(dx, conflicts, monkeypatch):
    q = [0, 0, 0, 1]
    x_positions = {"left": 0, "right": 0.3, "pen": 0, "cap": 0.324, "loose": 0.8}
    poses = {name: [x, 0, 0.8, *q] for name, x in x_positions.items()}
    rules = {"pen": {"follow": "left", "offset_x_m": [dx, dx]}, "cap": {"follow": "right"}, "loose": {}}
    groups = {"contents": {"swapped": {"pen": {"follow": "right"}}}}
    cfg = RandomizationCfg(placement_mode="uniform", placement=rules, pose_groups=groups)
    sampler = RootPoseSampler(poses, cfg.placement, cfg.seed, groups)
    box = np.array([[x, y, z] for x in (-0.01, 0.01) for y in (-0.01, 0.01) for z in (0, 0.05)])
    sampler.set_footprints(dict.fromkeys(poses, box), [], 0.0)
    monkeypatch.setattr("scene_builder.uniform_placement.MAX_PLACEMENT_ATTEMPTS", 1)
    draws = []
    sampler.add_listener(lambda rows, ids: draws.extend(rows))
    applied = sampler.sample([0])[0]
    assert draws[0].get("unresolved_conflicts", []) == conflicts
    if not conflicts:
        np.testing.assert_allclose(applied["pen"][:3], poses["right"][:3])


def test_follower_offsets_are_drawn_inside_the_leader():
    q_box = Rotation.from_euler("z", -40, degrees=True).as_quat().tolist()
    poses = {"box": [1, 2, 0.8, *q_box], "bulb": [1, 2, 0.85, 0, 0, 0, 1]}
    rules = {
        "box": {"offset_x_m": [-0.1, 0.1], "yaw_offset_deg": [-45, 45]},
        "bulb": {
            "follow": "box",
            "offset_x_m": [-0.02, 0.02],
            "offset_y_m": [-0.05, 0.05],
            "yaw_offset_deg": [-20, 20],
        },
    }
    cfg = RandomizationCfg(placement_mode="uniform", placement=rules)
    sampler = RootPoseSampler(poses, cfg.placement, cfg.seed)
    draws = []
    sampler.add_listener(lambda rows, ids: draws.extend(rows))
    for _ in range(20):
        row = sampler.sample([0])[0]
        item = draws[-1]["placement"]["bulb"]
        assert item["follow"] == "box"
        # Express the bulb in the sampled box frame: it must equal the drawn in-box offset.
        T_box = Rotation.from_quat(row["box"][3:])
        t_box_bulb = T_box.inv().apply(np.subtract(row["bulb"][:3], row["box"][:3]))
        np.testing.assert_allclose(t_box_bulb, [item["offset_x_m"], item["offset_y_m"], 0.05], atol=1e-9)
        q_box_bulb = T_box.inv() * Rotation.from_quat(row["bulb"][3:])
        expected = Rotation.from_euler("z", 40 + item["yaw_offset_deg"], degrees=True)
        np.testing.assert_allclose((q_box_bulb * expected.inv()).magnitude(), 0, atol=1e-9)
    # A follower without its own range still takes no draw.
    assert "lid" not in _sampler()._uniform_samplers


def test_overlap_rejection_keeps_boxes_apart_and_off_fixed_shapes():
    q = [0, 0, 0, 1]
    poses = {"pen": [0.0, 0.0, 0.8, *q], "cup": [0.3, 0.0, 0.8, *q], "plate": [0.0, 0.3, 0.8, *q]}
    wide = {"offset_x_m": [-0.25, 0.25], "offset_y_m": [-0.25, 0.25], "yaw_offset_deg": [-180, 180]}
    cfg = RandomizationCfg(placement_mode="uniform", placement={name: wide for name in poses})
    sampler = RootPoseSampler(poses, cfg.placement, cfg.seed)

    def box(dx, dy, dz):
        return np.array([[x, y, z] for x in (-dx, dx) for y in (-dy, dy) for z in (0, dz)])

    footprints = {"pen": box(0.08, 0.008, 0.02), "cup": box(0.04, 0.04, 0.1), "plate": box(0.1, 0.1, 0.02)}
    # A fixed wall on one side, and the table the objects already rest on (overlapping at nominal, so ignored).
    wall = (np.array([[0.4, -1], [0.5, -1], [0.5, 1], [0.4, 1]]), (0.5, 1.5))
    table = (np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]), (0.7, 0.81))
    sampler.set_footprints(footprints, [wall, table], 0.003)
    draws = []
    sampler.add_listener(lambda rows, ids: draws.extend(rows))
    for _ in range(30):
        row = sampler.sample([0])[0]
        assert "unresolved_conflicts" not in draws[-1]
        shapes = {name: sampler._footprint_at(name, row[name]) for name in poses}
        names = sorted(poses)
        for i, a in enumerate(names):
            assert row[a][2] == pytest.approx(0.803)
            assert _separation(shapes[a][0], wall[0]) >= 0
            for b in names[i + 1 :]:
                assert _separation(shapes[a][0], shapes[b][0]) >= 0.01
    assert max(d["placement_attempts"] for d in draws) > 1
    # A small table under the plate only: the plate must stay over it, the others are not supported anywhere.
    small_table = (np.array([[-0.15, 0.15], [0.15, 0.15], [0.15, 0.45], [-0.15, 0.45]]), (0.7, 0.8))
    sampler.set_footprints(footprints, [small_table], 0.003)
    assert set(sampler._supports) == {"plate"}
    for _ in range(20):
        row = sampler.sample([0])[0]
        center = sampler._footprint_center("plate", row["plate"])
        assert -0.15 <= center[0] <= 0.15 and 0.15 <= center[1] <= 0.45
        # The halfway probes keep most of the plate on the table, not just its centre.
        hull = sampler._footprint_at("plate", row["plate"])[0]
        assert np.all(np.abs((hull + center) / 2 - [0.0, 0.3]) <= 0.15 + 1e-9)


@pytest.mark.parametrize(
    "groups",
    [
        {"empty": {"default": {}}},
        {"a": {"x": {"can": {}}}, "b": {"y": {"can": {}}}},
        {"a": {"x": {"can": {"rotation_xyz_deg": [90, 0, float("nan")]}}}},
        {"a": {"x": {"can": {"follow": "holder"}}}},
    ],
)
def test_invalid_pose_groups(groups):
    with pytest.raises(ValueError):
        RandomizationCfg(placement_mode="uniform", pose_groups=groups)


@pytest.mark.parametrize("box,lid", [(False, False), (False, True), (True, False)])
def test_follow_switches(box, lid):
    sampler = _sampler(box, lid)
    row = sampler.sample([0])[0]
    assert ("box" in row) == box
    assert ("lid" in row) == lid
    if lid:
        np.testing.assert_allclose(row["lid"], sampler.poses["lid"])


@pytest.mark.parametrize(
    ("task", "nearby_props"),
    [
        ("T13", set()),
        (
            "T22",
            {f"book_1_{i:02d}" for i in range(1, 8)}
            | {f"book_2_{i:02d}" for i in range(1, 16)}
            | {"room_floor_storage_box", "floor_storage_box_lid", "office_chair", "shelf_tray"},
        ),
        (
            "T23",
            {
                "spice_rack",
                "spice_bottle_1_1",
                "spice_bottle_1_2",
                "spice_bottle_1_3",
                "spice_bottle_2_1",
                "spice_bottle_2_2",
                "spice_bottle_2_3",
                "kitchen_tongs",
            },
        ),
        (
            "T24",
            {"pepper_mill_cap", "frying_pan", "rolling_pin", "fried_egg", "pan_toast", "pepper_mill", "utensil_stand"},
        ),
    ],
)
def test_task_capture_and_replay_layers(task, nearby_props, tmp_path):
    cfg = load_scene_config(next(SCENES.glob(task + "_*.json")))
    parent = cfg.assets[0]
    children = cfg.assets[1:]
    assert parent.type == "background"
    assert {a.name for a in children if a.enabled} == ENABLED[task]
    hidden_in_replay = nearby_props | {
        "lamp_stand",
        "room_light_bulb" if task == "T22" else "light_bulb",
        "bedside_metal_box",
        "shelf_storage_box",
        "shelf_storage_box_lid",
    }
    assert {a.name for a in cfg.assets if not a.visible_in_replay} == hidden_in_replay
    assert set(cfg.randomization.placement) == {"robot"} | {a.name for a in children if a.type == "rigid"}
    assert cfg.randomization.placement_mode == "uniform"
    capture = tmp_path / "capture"
    capture.mkdir()
    parent.viewer_source_usd = True  # Older scene declarations still use this option.
    paths = prepare_usd_assets(cfg, capture)
    stage = Usd.Stage.Open(paths[parent.name])
    hidden_furniture = {
        "T13": {"desk", "bedside_table", "wood_bookcase_1", "wood_bookcase_2"},
        "T22": {"bed_frame", "mattress"},
        "T23": {"mini_fridge", "sofa", "blue_chair"},
        "T24": {"mini_fridge", "red_chair", "blue_chair", "coffee_table"},
    }.get(task, set())
    for item in children:
        if item.parent_id is None:
            asset_stage = Usd.Stage.Open(paths[item.name])
            prim = asset_stage.GetDefaultPrim()
        else:
            prim = stage.GetPrimAtPath("/Asset/" + item.prim_path)
        assert bool(prim and prim.IsActive()) == item.enabled
        if item.enabled:
            hidden = UsdGeom.Imageable(prim).ComputeVisibility() == UsdGeom.Tokens.invisible
            assert hidden == (item.name in hidden_furniture), item.name
        assert item.t_E_O is not None  # Disabled scenery is frozen as well.
    original = {"scene": asdict(cfg)}
    replay = prepare_replay_snapshot(original, mode="recorded", seed=42, variant_id="a", recording_id="x")
    assert original["scene"]["assets"][1]["enabled"] == cfg.assets[1].enabled
    actual = replay["replay_scene_state"]["scene"]
    replay_json = tmp_path / "replay.json"
    replay_json.write_text(json.dumps(actual))
    replay_cfg = load_scene_config(replay_json)
    replay_dir = tmp_path / "replay"
    replay_dir.mkdir()
    paths = prepare_usd_assets(replay_cfg, replay_dir)
    stage = Usd.Stage.Open(paths[parent.name])
    for item in replay_cfg.assets[1:]:
        if item.parent_id is None:
            asset_stage = Usd.Stage.Open(paths[item.name])
            prim = asset_stage.GetDefaultPrim()
        else:
            prim = stage.GetPrimAtPath("/Asset/" + item.prim_path)
        assert bool(prim and prim.IsActive()) == item.enabled
        assert item.enabled == (item.name in ENABLED[task] or item.visible_in_replay)
        if not item.enabled:
            continue
        if item.name in hidden_furniture:
            assert UsdGeom.Imageable(prim).ComputeVisibility() == UsdGeom.Tokens.inherited
        if item.name not in ENABLED[task]:
            assert item.replay_visual_only
            assert all(
                not p.HasAPI(api)
                for p in Usd.PrimRange(prim)
                for api in (
                    UsdPhysics.RigidBodyAPI,
                    UsdPhysics.ArticulationRootAPI,
                    UsdPhysics.CollisionAPI,
                )
            )
    random = prepare_replay_snapshot(original, mode="random", seed=42, variant_id="a", recording_id="x")
    assert random["replay_scene_state"] == replay["replay_scene_state"]


def test_replay_visibility_retains_motion_and_old_defaults():
    scene = asdict(load_scene_config(SCENES / "T10_plate_to_rack.json"))
    plate = next(a for a in scene["assets"] if a["name"] == "counter_pink_plate")
    plate["visible_in_replay"] = False
    snapshot = {"scene": scene}
    result = prepare_replay_snapshot(snapshot, mode="recorded", seed=0, variant_id="", recording_id="")
    actual = next(a for a in result["replay_scene_state"]["scene"]["assets"] if a["name"] == plate["name"])
    assert actual["enabled"] and actual["type"] == "rigid" and not actual["visible"]
    assert not actual["replay_visual_only"]
    changed = deepcopy(result)
    changed["replay_scene_state"]["scene"]["assets"][1]["visible"] = False
    assert replay_build_key(result) != replay_build_key(changed)
    for item in scene["assets"]:
        item.pop("visible_in_replay")
    old = prepare_replay_snapshot(snapshot, mode="recorded", seed=0, variant_id="", recording_id="")
    assert old["replay_scene_state"]["scene"]["assets"] == scene["assets"]


@pytest.mark.parametrize("body_type", ["rigid", "kinematic"])
def test_environment_pose_collision_and_visual_are_independent(tmp_path, body_type):
    source = tmp_path / "source.usda"
    stage = Usd.Stage.CreateNew(str(source))
    root = UsdGeom.Xform.Define(stage, "/Room").GetPrim()
    stage.SetDefaultPrim(root)
    prop = UsdGeom.Cube.Define(stage, "/Room/Prop").GetPrim()
    UsdGeom.Xformable(prop).AddTranslateOp().Set(Gf.Vec3d(1, 2, 3))
    UsdPhysics.CollisionAPI.Apply(prop)
    stage.GetRootLayer().Save()
    cfg = SceneCfg(
        light=SceneLightCfg(),
        assets=[
            SceneAssetCfg(name="room", usd_path=str(source), type="background", t_E_O=[10, 0, 0], q_E_O=[1, 0, 0, 0]),
            SceneAssetCfg(
                name="prop",
                parent_id="room",
                prim_path="Prop",
                type=body_type,
                mass_kg=2,
                t_E_O=[4, 5, 6],
                q_E_O=[1, 0, 0, 0],
                visible=False,
                collision_enabled=True,
            ),
        ],
    )
    output = tmp_path / "runtime"
    output.mkdir()
    paths = prepare_usd_assets(cfg, output)
    runtime = Usd.Stage.Open(paths["room"])
    prop = runtime.GetPrimAtPath("/Asset/Prop")
    np.testing.assert_allclose(UsdGeom.XformCache().GetLocalToWorldTransform(prop).ExtractTranslation(), [-6, 5, 6])
    assert UsdGeom.Imageable(prop).ComputeVisibility() == "invisible"
    assert UsdPhysics.CollisionAPI(prop).GetCollisionEnabledAttr().Get()
    assert UsdPhysics.RigidBodyAPI(prop).GetKinematicEnabledAttr().Get() == (body_type == "kinematic")
    assert UsdPhysics.MassAPI(prop).GetMassAttr().Get() == 2


def test_supplemental_cabinet_bakes_open_door_and_preserves_root(tmp_path):
    cfg = load_scene_config(next(SCENES.glob("T22_*.json")))
    capture = tmp_path / "capture"
    capture.mkdir()
    prepare_usd_assets(cfg, capture)
    original = {"scene": asdict(cfg)}
    replay = prepare_replay_snapshot(original, mode="recorded", seed=42, variant_id="a", recording_id="x")
    path = tmp_path / "replay.json"
    path.write_text(json.dumps(replay["replay_scene_state"]["scene"]))
    replay_cfg = load_scene_config(path)
    cabinet = next(a for a in replay_cfg.assets if a.name == "cabinet_middle")
    assert cabinet.initial_joint_positions["HingeR"] == pytest.approx(np.pi / 2)
    output = tmp_path / "replay"
    output.mkdir()
    paths = prepare_usd_assets(replay_cfg, output)
    stage = Usd.Stage.Open(paths["low_collision_room"])
    prim = stage.GetPrimAtPath("/Asset/" + cabinet.prim_path)
    door = prim.GetChild("DoorR")
    assert door
    # The source door is aligned to the cabinet at zero; the supplement must be 90 degrees open.
    relative = (
        UsdGeom.XformCache().GetLocalToWorldTransform(door)
        * UsdGeom.XformCache().GetLocalToWorldTransform(prim).GetInverse()
    )
    assert abs(relative.ExtractRotation().GetAngle()) == pytest.approx(90, abs=1e-4)
    assert all(not p.IsA(UsdPhysics.Joint) for p in Usd.PrimRange(prim))
    assert all(not s.startswith(("Physics", "Physx")) for p in Usd.PrimRange(prim) for s in p.GetAppliedSchemas())


def test_supplemental_bedside_table_keeps_cabinet_at_its_scene_pose(tmp_path):
    cfg = load_scene_config(SCENES / "T01_return_desk_stationery.json")
    room = cfg.assets[0]
    cabinet = next(item for item in cfg.assets if item.name == "bedside_table")
    cfg.assets = [room, cabinet]
    cabinet.enabled = True
    cabinet.replay_visual_only = True
    travel = cabinet.initial_joint_positions["bedside_drawer"]
    drawer_positions = []
    for opening in (0.0, travel):
        cabinet.initial_joint_positions["bedside_drawer"] = opening
        output = tmp_path / str(opening)
        output.mkdir()
        paths = prepare_usd_assets(cfg, output)
        stage = Usd.Stage.Open(paths[room.name])
        prim = stage.GetPrimAtPath("/Asset/" + cabinet.prim_path)
        cache = UsdGeom.XformCache()
        M_O_R = cache.GetLocalToWorldTransform(prim).GetInverse()
        body = prim.GetChild("bedside_table")
        M_O_B = cache.GetLocalToWorldTransform(body) * M_O_R
        np.testing.assert_allclose(np.asarray(M_O_B), np.eye(4), atol=1e-6)
        drawer = prim.GetChild("bedside_drawer")
        M_O_D = cache.GetLocalToWorldTransform(drawer) * M_O_R
        drawer_positions.append(np.asarray(M_O_D.ExtractTranslation()))
    assert np.linalg.norm(drawer_positions[1] - drawer_positions[0]) == pytest.approx(travel)


def test_workspace_survives_environment_configuration_copy():
    from scene_builder.usd_overrides import SceneUsdWorkspace

    workspace = SceneUsdWorkspace()
    copied = deepcopy(workspace)
    path = Path(workspace.name) / "delayed.usda"
    path.write_text("renderer still needs this")
    del workspace
    assert path.read_text() == "renderer still needs this"
    del copied
    assert not path.exists()


def test_numeric_material_accepts_integer_json_values():
    from scene_builder.appearance import material_spawner

    cfg = material_spawner({"color": [1, 0, 0], "roughness": 1, "metallic": 0})
    assert cfg.diffuse_color == (1.0, 0.0, 0.0)
    assert all(type(value) is float for value in cfg.diffuse_color)
    assert type(cfg.roughness) is float and type(cfg.metallic) is float


ENV_PLACEMENTS = [((0, 0, 0), (0, 0, 0)), ((15, -7.5, 0), (0, 0, 0)), ((15, -7.5, 0), (15, -7.5, 0))]
"""(t_W_E, t_U_E): environment 0 in the simulation world and in the USD stage. Newton keeps cloned environment
prims at the stage origin, so the two can differ."""


def _env_stage(t_U_E):
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, "/Env").AddTranslateOp().Set(Gf.Vec3d(*t_U_E))
    return stage


@pytest.mark.parametrize("t_W_E, t_U_E", ENV_PLACEMENTS)
def test_placement_footprints_respect_usd_collision_flags(monkeypatch, t_W_E, t_U_E):
    from types import SimpleNamespace

    import isaaclab.sim as sim_utils

    from scene_builder.uniform_placement import DirectPlacementVariation

    stage = _env_stage(t_U_E)
    robot_path = "/Env/robot"
    UsdGeom.Xform.Define(stage, robot_path)

    def cube(path, x, collision):
        shape = UsdGeom.Cube.Define(stage, path)
        shape.GetSizeAttr().Set(1.0)
        shape.AddTranslateOp().Set(Gf.Vec3d(x, 0, 0))
        if collision is not None:
            api = UsdPhysics.CollisionAPI.Apply(shape.GetPrim())
            if not collision:
                api.CreateCollisionEnabledAttr(False)

    cube("/Env/prop/active", 0, True)
    cube("/Env/prop/disabled", 3, False)
    cube("/Env/disabled_prop/shape", 0, False)
    cube("/Env/visual_prop/shape", 0, None)
    cube("/Env/fixed", 4, True)
    cube("/Env/disabled_fixed", 8, False)
    monkeypatch.setattr(sim_utils, "find_first_matching_prim", stage.GetPrimAtPath)

    class Scene(dict):
        env_origins = torch.tensor([t_W_E], dtype=torch.float32)
        articulations = {}

    scene = Scene()
    for name in ("prop", "disabled_prop", "visual_prop", "robot"):
        scene[name] = SimpleNamespace(cfg=SimpleNamespace(prim_path=f"/Env/{name}"))
    origin = [0, 0, 0, 0, 0, 0, 1]
    poses = dict.fromkeys(("prop", "disabled_prop", "visual_prop", "absent_leader"), origin)
    variation = DirectPlacementVariation(poses, {}, seed=42)
    variation._load_footprints(SimpleNamespace(scene=scene))
    sampler = variation.sampler
    assert set(sampler.footprints) == {"prop", "visual_prop"}
    assert sampler.footprints["prop"][:, 0].max() == pytest.approx(0.5)
    assert sampler._conflicts({"prop": [4, *origin[1:]]}, {}) == [("prop", "fixed")]
    assert sampler._conflicts({"prop": [8, *origin[1:]]}, {}) == []


@pytest.mark.parametrize("t_W_E, t_U_E", ENV_PLACEMENTS)
@pytest.mark.parametrize("collider_on_body", [True, False])
def test_placement_uses_reset_pose_of_articulated_collider(monkeypatch, collider_on_body, t_W_E, t_U_E):
    from types import SimpleNamespace

    import isaaclab.sim as sim_utils

    from scene_builder.uniform_placement import DirectPlacementVariation

    stage = _env_stage(t_U_E)
    robot_path = "/Env/robot"
    UsdGeom.Xform.Define(stage, robot_path)
    prop = UsdGeom.Xform.Define(stage, "/Env/prop")
    prop.AddTranslateOp().Set(Gf.Vec3d(-3, 0, 0))
    prop_collider = UsdGeom.Cube.Define(stage, "/Env/prop/collider")
    prop_collider.CreateSizeAttr(0.1)
    UsdPhysics.CollisionAPI.Apply(prop_collider.GetPrim())
    UsdGeom.Xform.Define(stage, "/Env/cabinet")
    door_path = "/Env/cabinet/door"
    if not collider_on_body:
        UsdGeom.Xform.Define(stage, door_path)
    door_collider = UsdGeom.Cube.Define(stage, door_path if collider_on_body else door_path + "/collider")
    UsdPhysics.CollisionAPI.Apply(door_collider.GetPrim())
    UsdPhysics.RigidBodyAPI.Apply(stage.GetPrimAtPath(door_path))
    monkeypatch.setattr(sim_utils, "find_first_matching_prim", stage.GetPrimAtPath)

    q_E_O = [0, 0, 0, 1]
    T_E_prop = [-3, 0, 0, *q_E_O]
    T_W_door_reset = torch.tensor([[[3 + t_W_E[0], t_W_E[1], t_W_E[2], *q_E_O]]], dtype=torch.float32)

    class Scene(dict):
        env_origins = torch.tensor([t_W_E], dtype=torch.float32)
        articulations = {
            "cabinet": SimpleNamespace(
                cfg=SimpleNamespace(prim_path="/Env/cabinet"),
                body_names=["door"],
                data=SimpleNamespace(body_link_pose_w=SimpleNamespace(torch=T_W_door_reset)),
            )
        }

    scene = Scene(
        prop=SimpleNamespace(cfg=SimpleNamespace(prim_path="/Env/prop")),
        robot=SimpleNamespace(cfg=SimpleNamespace(prim_path=robot_path)),
    )
    variation = DirectPlacementVariation({"prop": T_E_prop}, {}, seed=42)
    variation._load_footprints(SimpleNamespace(scene=scene))
    assert variation.sampler._conflicts({"prop": [0, 0, 0, *q_E_O]}, {}) == []
    assert variation.sampler._conflicts({"prop": [3, 0, 0, *q_E_O]}, {}) == [("prop", "fixed")]


@pytest.mark.parametrize("t_W_E, t_U_E", ENV_PLACEMENTS)
def test_placement_detects_overlap_with_an_articulated_target(monkeypatch, t_W_E, t_U_E):
    from types import SimpleNamespace

    import isaaclab.sim as sim_utils

    from scene_builder.uniform_placement import DirectPlacementVariation

    stage = _env_stage(t_U_E)
    UsdGeom.Xform.Define(stage, "/Env/robot")
    for name, x in (("kettle", 0.0), ("base", 1.0)):
        root = UsdGeom.Xform.Define(stage, f"/Env/{name}")
        root.AddTranslateOp().Set(Gf.Vec3d(x, 0, 0))
        shape = UsdGeom.Cube.Define(stage, f"/Env/{name}/collider")
        shape.CreateSizeAttr(0.2)
        UsdPhysics.CollisionAPI.Apply(shape.GetPrim())
    UsdPhysics.RigidBodyAPI.Apply(stage.GetPrimAtPath("/Env/kettle"))
    monkeypatch.setattr(sim_utils, "find_first_matching_prim", stage.GetPrimAtPath)

    q_E_O = [0, 0, 0, 1]
    T_W_kettle_reset = torch.tensor([[[*t_W_E, *q_E_O]]], dtype=torch.float32)

    class Scene(dict):
        env_origins = torch.tensor([t_W_E], dtype=torch.float32)
        articulations = {
            "kettle": SimpleNamespace(
                cfg=SimpleNamespace(prim_path="/Env/kettle"),
                body_names=["kettle"],
                data=SimpleNamespace(body_link_pose_w=SimpleNamespace(torch=T_W_kettle_reset)),
            )
        }

    scene = Scene(
        kettle=Scene.articulations["kettle"],
        base=SimpleNamespace(cfg=SimpleNamespace(prim_path="/Env/base")),
        robot=SimpleNamespace(cfg=SimpleNamespace(prim_path="/Env/robot")),
    )
    poses = {"kettle": [0, 0, 0, *q_E_O], "base": [1, 0, 0, *q_E_O]}
    variation = DirectPlacementVariation(poses, {}, seed=42)
    variation._load_footprints(SimpleNamespace(scene=scene))
    sampler = variation.sampler
    assert sampler.footprints["kettle"].min(axis=0) == pytest.approx([-0.1, -0.1, -0.1])
    assert sampler.footprints["kettle"].max(axis=0) == pytest.approx([0.1, 0.1, 0.1])
    assert sampler._conflicts({"kettle": [0, 0, 0, *q_E_O]}, {}) == []
    assert sampler._conflicts({"kettle": [0.95, 0, 0, *q_E_O]}, {}) == [("base", "kettle")]


def test_placement_without_randomization_is_the_closest_in_range():
    q = [0, 0, 0, 1]
    poses = {"can": [1, 2, 3, *q], "robot": [0, 0, 0, *q]}
    rules = {
        "can": PlacementCfg(offset_x_m=(-0.05, 0.05), yaw_offset_deg=(-30, 30)),
        "robot": PlacementCfg(offset_x_m=(0.1, 0.2)),
    }
    groups = {"posture": {"sideways": {"can": {"offset_xyz_m": [0, 0, -0.03]}}, "upright": {}}}
    sampler = RootPoseSampler(poses, rules, 42, groups)
    recorded = []
    sampler.add_listener(lambda rows, ids: recorded.extend(rows))
    sampler.randomize = False
    for _ in range(2):
        row = sampler.sample([0])[0]
        assert row["can"] == pytest.approx(poses["can"])
        assert row["robot"][:3] == pytest.approx([0.1, 0, 0])
        assert recorded[-1]["pose_groups"]["posture"]["choice"] == "upright"
    # Fixed placements take no draw, so the random sequence starts as if they had not happened.
    sampler.randomize = True
    assert sampler.sample([0])[0] == RootPoseSampler(poses, rules, 42, groups).sample([0])[0]


def test_seed_per_env_matches_one_environment_runs():
    poses = {"can": [1, 2, 3, 0, 0, 0, 1], "robot": [0, 0, 0, 0, 0, 0, 1]}
    rules = {
        "can": PlacementCfg(offset_x_m=(-0.05, 0.05), yaw_offset_deg=(-30, 30)),
        "robot": PlacementCfg(offset_x_m=(0.1, 0.2)),
    }
    groups = {"posture": {"sideways": {"can": {"offset_xyz_m": [0, 0, -0.03]}}, "upright": {}}}
    shared = RootPoseSampler(poses, rules, 100, groups, seed_per_env=True)
    alone = [RootPoseSampler(poses, rules, 100 + env_id, groups) for env_id in range(3)]
    for _ in range(3):
        rows = shared.sample([0, 1, 2])
        assert rows[1] != rows[2]
        for env_id, row in enumerate(rows):
            assert row == alone[env_id].sample([0])[0]


def test_offsets_follow_the_robot_heading():
    heading = np.radians(115)
    q_E_H = Rotation.from_euler("z", heading)
    rules = {
        "can": PlacementCfg(offset_x_m=(-0.14, 0.08), offset_y_m=(-0.3, 0.2), yaw_offset_deg=(-30, 30)),
        "lid": PlacementCfg(follow="can", offset_x_m=(-0.02, 0.02)),
        "robot": PlacementCfg(offset_x_m=(-0.1, 0.0)),
    }
    side = {"can": {"rotation_xyz_deg": [-90, 20, 0], "offset_xyz_m": [0.1, 0.2, -0.03]}}
    groups = {"posture": {"upright": {}, "sideways": side}}
    q = Rotation.from_euler("z", 25, degrees=True).as_quat().tolist()
    poses_H = {"can": [1, 2, 3, *q], "lid": [1, 2, 3.2, *q], "robot": [0.3, 0, 0, 0, 0, 0, 1]}
    poses_E = {}
    for name, pose in poses_H.items():
        poses_E[name] = [*q_E_H.apply(pose[:3]), *(q_E_H * Rotation.from_quat(pose[3:])).as_quat()]
    unturned = RootPoseSampler(poses_H, rules, 42, groups)
    turned = RootPoseSampler(poses_E, rules, 42, groups, robot_heading_rad=heading)
    for _ in range(20):
        row_H, row_E = unturned.sample([0])[0], turned.sample([0])[0]
        for name, pose in row_H.items():
            np.testing.assert_allclose(row_E[name][:3], q_E_H.apply(pose[:3]), atol=1e-9)
            error = (q_E_H * Rotation.from_quat(pose[3:])).inv() * Rotation.from_quat(row_E[name][3:])
            assert error.magnitude() < 1e-7


ROOM_SCENES = sorted(SCENES.glob("T*.json")) + sorted(SCENES.glob("base/*_room.json"))


@pytest.mark.parametrize("path", ROOM_SCENES, ids=lambda path: path.stem)
def test_rooms_stay_at_the_origin(path):
    cfg = load_scene_config(path)
    room = next(item for item in cfg.assets if item.name in ("low_collision_room", "real2sim"))
    assert room.t_E_O == [0, 0, 0] and room.q_E_O == [1, 0, 0, 0]
    assert cfg.robot is not None


@pytest.mark.parametrize("path", sorted(SCENES.glob("T*.json")), ids=lambda path: path.stem[:3])
def test_random_ranges_contain_the_default_placement(path):
    for name, rule in load_scene_config(path).randomization.placement.items():
        for bounds in (rule.offset_x_m, rule.offset_y_m, rule.yaw_offset_deg):
            assert bounds[0] <= 0.0 <= bounds[1], f"{name}: {bounds}"


def test_collection_seed_skips_evaluation_seeds(monkeypatch):
    from scene_builder import config

    span = len(config.EVALUATION_SEEDS)
    expected = {
        0: 0,
        config.EVALUATION_SEEDS.start - 1: config.EVALUATION_SEEDS.start - 1,
        config.EVALUATION_SEEDS.start: config.EVALUATION_SEEDS.stop,
        2**31 - span - 1: 2**31 - 1,
    }
    for drawn, seed in expected.items():
        monkeypatch.setattr(config.secrets, "randbelow", lambda limit, drawn=drawn: drawn)
        assert config.collection_seed() == seed


def test_randomization_seed_replaces_the_scene_seed_and_its_layouts():
    path = SCENES / "T04_return_desk_books_to_shelf.json"
    scene = load_scene_config(path)
    assert set_randomization_seed(scene, None).randomization.seed == 42
    assert set_randomization_seed(scene, 1234).randomization.seed == 1234
    with pytest.raises(AssertionError):
        set_randomization_seed(scene, 2**31)
    first, same, other = _sampler(), _sampler(), _sampler()
    other.seed = 1234
    draws = [sampler.sample([0])[0]["box"] for sampler in (first, same, other)]
    assert draws[0] == draws[1] and draws[0] != draws[2]
