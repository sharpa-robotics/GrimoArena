# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Check task success blocks, their combinators and the asset names they reference, without a simulator."""

import json
import torch
from pathlib import Path
from types import SimpleNamespace

import pytest

from isaaclab_arena.tasks.task_success import (
    TaskSuccessWindow,
    all_of,
    any_of,
    at_least,
    contact_material_active,
    negate,
    points_in_separate_boxes,
    stage_scores,
    validate_task_success,
)
from scene_builder.config import load_scene_config

SCENES = Path(__file__).parents[1] / "scenes"
NAME_KEYS = ("subject_name", "receiver_name", "object_name", "target_name")


def _term(values):
    return SimpleNamespace(func=lambda env: torch.tensor(values), params={})


def test_combinators_apply_per_environment():
    yes_no, no_yes = _term([True, False]), _term([False, True])
    assert all_of(None, [yes_no, no_yes]).tolist() == [False, False]
    assert any_of(None, [yes_no, no_yes]).tolist() == [True, True]
    assert negate(None, yes_no).tolist() == [False, True]
    three = [_term([True, True, False]), _term([True, False, False]), _term([True, True, False])]
    assert at_least(None, 2, three).tolist() == [True, True, False]
    assert at_least(None, 3, three).tolist() == [True, False, False]


@pytest.mark.parametrize(
    "milestones, scores",
    [
        ([], [1.0]),
        ([{"name": "a"}, {"name": "b"}], [0.25, 0.25, 0.5]),
        ([{"name": "a"}, {"name": "b", "scored": False}, {"name": "c"}], [0.25, 0.0, 0.25, 0.5]),
        ([{"name": "a", "scored": False}], [0.0, 1.0]),
    ],
)
def test_stage_scores_give_success_one_and_split_half_among_scored_milestones(milestones, scores):
    assert stage_scores({"success": {"milestones": milestones}}) == scores


def test_window_reports_stage_steps_and_score():
    value = torch.zeros(1, 3)
    env = SimpleNamespace(
        num_envs=1, device="cpu", arena_world=SimpleNamespace(get_root_linear_velocity_w=lambda _: value)
    )

    def slow(threshold):
        return {"predicate": "velocity_below_threshold", "subject_name": "bowl", "linear_velocity_threshold": threshold}

    task = {
        "id": "test",
        "success": {
            "milestones": [{"name": "below_three", "hold_s": 1, "all_of": [slow(3)]}],
            "hold_s": 1,
            "all_of": [slow(1)],
        },
    }
    window = TaskSuccessWindow(env, task, step_dt=1)
    for speed in (5, 2, 2, 0):
        value[0, 0] = speed
        window.observe_step()
    assert window.stage_steps == {"below_three": 2, "success": 4}
    assert window.score == 1.0


@pytest.mark.parametrize("required, success_step", [(False, 2), (True, None), (None, None)])
def test_only_required_milestones_gate_success(required, success_step):
    value = torch.zeros(1, 3)
    env = SimpleNamespace(
        num_envs=1, device="cpu", arena_world=SimpleNamespace(get_root_linear_velocity_w=lambda _: value)
    )

    def slow(threshold):
        return {"predicate": "velocity_below_threshold", "subject_name": "bowl", "linear_velocity_threshold": threshold}

    # The milestone never holds: it may block success only when it is part of the success condition, as every
    # milestone is in scenes that predate "required" (None: the key is absent).
    never = {"name": "never", "hold_s": 1, "all_of": [slow(-1)]}
    if required is not None:
        never["required"] = required
    task = {"id": "test", "success": {"milestones": [never], "hold_s": 1, "all_of": [slow(1)]}}
    window = TaskSuccessWindow(env, task, step_dt=1)
    for speed in (5, 0, 0):
        value[0, 0] = speed
        window.observe_step()
    assert window.stage_steps == {"never": None, "success": success_step}
    assert window.score == (0.0 if success_step is None else 1.0)


def test_contact_material_active_reads_each_environment():
    materials = SimpleNamespace(names=("door_light", "bulb_lit"), remaining=torch.tensor([[2, 0], [0, 4]]))
    env = SimpleNamespace(device="cpu", d01_contact_materials=materials)
    assert contact_material_active(env, "bulb_lit").tolist() == [False, True]


def test_points_in_separate_boxes_include_boundaries_and_reject_any_shared_hit():
    boxes = [[[0, 0, 0], [2, 1, 1]], [[1, 0, 0], [3, 1, 1]], [[4, 0, 0], [5, 1, 1]]]
    # Rows cover opposite boundaries, the same box, a shared hit in overlapping boxes,
    # multiple disjoint hits, and either point outside all boxes.
    first_x = [0, 0, 1, 1, -1, 0]
    second_x = [5, 0, 3, 4, 4, 6]
    poses = {}
    for name, x in [("first", first_x), ("second", second_x), ("rack", [0] * len(first_x))]:
        poses[name] = torch.tensor([[v, 0, 0, 0, 0, 0, 1] for v in x], dtype=torch.float32)
    env = SimpleNamespace(arena_world=SimpleNamespace(get_pose_w=poses.__getitem__))
    result = points_in_separate_boxes(env, ["first", "second"], "rack", boxes)
    assert result.tolist() == [True, False, False, True, False, False]


def test_t12_requires_thirty_consecutive_steps_with_both_mugs_settled():
    task = load_scene_config(SCENES / "T12_hang_mug_on_rack.json").task
    # Only the final condition is under test here.
    task["success"].pop("milestones", None)
    poses = {
        "mug_tree_stand": torch.tensor([[0, 0, 0, 0, 0, 0, 1.0]]),
        "tree_red_mug": torch.tensor([[0.02, 0, 0.06, 0, 0, 0, 1.0]]),
        "tree_white_mug": torch.tensor([[0.13, 0, 0.06, 0, 0, 0, 1.0]]),
    }
    settled_speed = task["success"]["max_speed_mps"]
    speeds = {name: torch.tensor([[settled_speed, 0, 0]]) for name in ("tree_red_mug", "tree_white_mug")}
    world = SimpleNamespace(get_pose_w=poses.__getitem__, get_root_linear_velocity_w=speeds.__getitem__)
    window = TaskSuccessWindow(SimpleNamespace(num_envs=1, device="cpu", arena_world=world), task, 1 / 30)
    for step in range(1, 61):
        speeds["tree_white_mug"][0, 0] = settled_speed + 0.001 if step == 30 else settled_speed
        window.observe_step()
        assert window.first_success_step == (60 if step == 60 else None)


@pytest.mark.parametrize(
    "settled_from, stop_step, first_success_step, timed_out",
    [
        (99, 140, 100, False),
        (119, 140, 120, False),
        (120, 140, None, True),
        (129, 140, None, True),
        (99, 99, None, False),
    ],
)
def test_trajectory_success_requires_the_full_hold_before_stop_or_timeout(
    settled_from, stop_step, first_success_step, timed_out
):
    velocity = torch.ones((1, 3))
    env = SimpleNamespace(
        num_envs=1,
        device="cpu",
        arena_world=SimpleNamespace(get_root_linear_velocity_w=lambda _: velocity),
    )
    task = {
        "id": "test",
        "episode_length_s": 120,
        "success": {
            "hold_s": 2,
            "all_of": [{
                "predicate": "velocity_below_threshold",
                "subject_name": "bowl",
                "linear_velocity_threshold": 0.05,
            }],
        },
    }
    window = TaskSuccessWindow(env, task, step_dt=1)
    for step in range(1, stop_step + 1):
        velocity.fill_(int(step < settled_from))
        window.observe_step()

    assert window.first_success_step == first_success_step
    assert window.success is (first_success_step is not None)
    assert window.timed_out is timed_out


@pytest.mark.parametrize(
    "success, message",
    [
        ({"all_of": []}, "at least one condition"),
        ({"all_of": [{"predicate": "teleport"}]}, "unknown predicate"),
        ({"all_of": [{"predicate": "point_in_box", "not": {}}]}, "exactly one of"),
        ({"all_of": [{"not": {"predicate": "point_in_box"}, "extra": 1}]}, "takes no other keys"),
        ({"hold_s": 0, "all_of": [{"predicate": "point_in_box"}]}, "hold_s"),
        ({"settle": ["apple"], "all_of": [{"predicate": "point_in_box"}]}, "unknown keys"),
        ({"milestones": [{"name": "a", "hold_s": 0.5}], "all_of": [{"predicate": "point_in_box"}]}, "at least one"),
        (
            {
                "milestones": [{"name": "a", "settled": [], "all_of": [{"predicate": "point_in_box"}]}],
                "all_of": [{"predicate": "point_in_box"}],
            },
            "takes only name, hold_s, scored, required and all_of",
        ),
        (
            {"milestones": [{"all_of": [{"predicate": "point_in_box"}]}], "all_of": [{"predicate": "point_in_box"}]},
            "name",
        ),
        (
            {
                "milestones": [{"name": "Door open", "all_of": [{"predicate": "point_in_box"}]}],
                "all_of": [{"predicate": "point_in_box"}],
            },
            "snake_case",
        ),
        (
            {
                "milestones": [{"name": "success", "all_of": [{"predicate": "point_in_box"}]}],
                "all_of": [{"predicate": "point_in_box"}],
            },
            "unique",
        ),
        ({"all_of": [{"at_least": 2, "of": [{"predicate": "point_in_box"}]}]}, "between 1 and 1"),
        ({"all_of": [{"at_least": 1, "any_of": []}]}, "exactly one of"),
    ],
)
def test_invalid_success_blocks_are_rejected(success, message):
    with pytest.raises(AssertionError, match=message):
        validate_task_success(success)


def _referenced_names(node):
    if "predicate" in node:
        names = [node[key] for key in NAME_KEYS if key in node]
        names.extend(node.get("subject_names", []))
        names += [value["name"] for key, value in node.items() if key.endswith("_cfg") and isinstance(value, dict)]
        return names
    kind = next(iter(node))
    children = {"not": [node.get("not")], "at_least": node.get("of")}.get(kind) or node[kind]
    return [name for child in children for name in _referenced_names(child)]


@pytest.mark.parametrize("path", sorted(SCENES.glob("T*.json")), ids=lambda path: path.stem[:3])
def test_success_conditions_name_loaded_scene_assets(path):
    task = load_scene_config(path).task
    if "success" not in task:
        pytest.skip("task has no success block")
    assets = {asset["name"]: asset for asset in json.loads(path.read_text(encoding="utf-8"))["assets"]}
    success = task["success"]
    nodes = list(success["all_of"])
    for milestone in success.get("milestones", []):
        nodes += milestone["all_of"]
    names = [name for node in nodes for name in _referenced_names(node)] + success.get("settled", [])
    for name in names:
        assert name in assets and assets[name].get("enabled", True), f"{path.name}: {name} is not a loaded asset"
    for name in success.get("settled", []):
        assert assets[name]["type"] in ("rigid", "kinematic", "articulation"), f"{path.name}: no velocity for {name}"


def test_capture_pose_checks_match_independent_box_and_tilts():
    from isaaclab_arena.progress_tracking.progress_tracker import _create_predicate_from_config
    from isaaclab_arena.tasks.task_success import make_success_criteria

    task = load_scene_config(SCENES / "T23_serve_cups.json").task
    rules = task["success"]["all_of"]
    rules[0]["subject_offset_xyz"] = [0.01, -0.02, 0]
    rules[1]["subject_axis"] = [0, 0, 3]
    num_envs = 512
    generator = torch.Generator().manual_seed(28)
    poses = {}
    for name, z in (("coffee_table", 0), ("serving_tray", 0.458), ("tray_white_mug", 0.47)):
        pose = torch.randn(num_envs, 7, generator=generator, dtype=torch.float64) * 0.01
        pose[:, 2] += z
        pose[:, 6] += 1
        pose[:, 3:] = torch.nn.functional.normalize(pose[:, 3:])
        poses[name] = pose
    # Turn half the trays around the vertical axis to exercise antiparallel X axes.
    poses["serving_tray"][::2, 3:] = torch.tensor([0.0, 0.0, 1.0, 0.0], dtype=torch.float64)
    world = SimpleNamespace(
        get_pose_w=poses.__getitem__, get_root_linear_velocity_w=lambda name: poses[name][:, :3] * 0
    )
    env = SimpleNamespace(num_envs=num_envs, device="cpu", arena_world=world)

    def evaluate(combine):
        criteria = make_success_criteria(task, 1 / 30, combine_pose_checks=combine)
        # The first predicate of the first sequence: the success condition when milestones only score.
        term = next(iter(criteria.canonical_predicate_sequences.values()))[0][0].predicate
        return _create_predicate_from_config(term, env)(env)

    expected = evaluate(False)
    assert expected.any() and not expected.all()
    assert torch.equal(evaluate(True), expected)
