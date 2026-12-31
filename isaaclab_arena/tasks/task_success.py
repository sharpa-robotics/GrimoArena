# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Validate a scene task's success block and build Arena completion criteria from it.

The block combines Arena spatial and articulation predicates with ``all_of``, ``any_of`` and ``not``; listed
objects must also be slow, and the whole condition must hold for ``hold_s`` seconds::

    "success": {
      "hold_s": 1.0,
      "settled": ["apple"],
      "all_of": [
        {"predicate": "point_in_box", "subject_name": "apple", "receiver_name": "mini_fridge",
         "min_xyz": [-0.19, -0.165, 0.02], "max_xyz": [0.19, 0.1, 0.46]},
        {"not": {"predicate": "is_away_from_rest_openness", "asset_cfg": {"name": "mini_fridge"},
                 "rest_openness": 0.0, "min_openness_change": 0.03}}
      ]
    }

``at_least`` counts its ``of`` conditions, e.g. ``{"at_least": 2, "of": [...]}`` for two of three bottles placed.

``milestones`` optionally lists named stages, in order, each holding for its own ``hold_s``. They score progress:
success scores 1; a failed episode scores up to 0.5, split equally among its reached milestones that are not marked
``"scored": false``. Only milestones marked ``"required": true`` belong to the success condition: they must be
reached, in order, before the final condition counts, e.g. a joint opened and then closed again::

    "milestones": [{"name": "door_opened", "hold_s": 0.2, "required": true, "all_of": [...]}]

The other milestones never delay or prevent success. Scenes written before ``required`` existed name it on no
milestone; there every milestone belongs to the success condition, as it did then.
"""

from __future__ import annotations

import importlib
import inspect
import math
import re
from itertools import groupby

PREDICATES = {
    "body_tilt_axis_aligned": "isaaclab_arena.tasks.task_success:body_tilt_axis_aligned",
    "contact_material_active": "isaaclab_arena.tasks.task_success:contact_material_active",
    "depth_in_range": "isaaclab_arena.tasks.predicates.spatial:depth_in_range",
    "is_away_from_rest_openness": "isaaclab_arena.tasks.predicates.articulations:is_away_from_rest_openness",
    "joint_position_in_range": "isaaclab_arena.tasks.task_success:joint_position_in_range",
    "lateral_in_proximity": "isaaclab_arena.tasks.predicates.spatial:lateral_in_proximity",
    "object_in_target_aabb": "isaaclab_arena.tasks.predicates.spatial:object_in_target_aabb",
    "objects_in_proximity": "isaaclab_arena.tasks.predicates.spatial:objects_in_proximity",
    "point_in_box": "isaaclab_arena.tasks.task_success:point_in_box",
    "points_in_separate_boxes": "isaaclab_arena.tasks.task_success:points_in_separate_boxes",
    "tilt_axis_aligned": "isaaclab_arena.tasks.predicates.spatial:tilt_axis_aligned",
    "velocity_below_threshold": "isaaclab_arena.tasks.predicates.spatial:velocity_below_threshold",
}
"""Predicates a success block may name, as ``module:function``."""

SUCCESS_KEYS = {"hold_s", "settled", "max_speed_mps", "all_of", "milestones"}
MILESTONE_KEYS = {"name", "hold_s", "all_of", "scored", "required"}
SUCCESS_STAGE = "success"
"""Stage name of the final condition."""
SUCCESS_SEQUENCE = "success"
"""Progress sequence of the required milestones and the final condition, when other milestones exist."""
STAGES_SEQUENCE = "stages"
"""Progress sequence of every milestone and the final condition, when some milestones are not required."""
MILESTONE_SCORE = 0.5
"""Progress score shared by the scored milestones; success adds the rest up to 1."""
DEFAULT_HOLD_S = 1.0
DEFAULT_MAX_SPEED_MPS = 0.05
DEFAULT_TASK_TIMEOUT_S = 120.0


def task_timeout_s(task: dict) -> float:
    """Return the task's time limit in simulation seconds."""
    return task.get("episode_length_s", DEFAULT_TASK_TIMEOUT_S)


class TaskSuccessWindow:
    """Judge completed control steps, optionally allowing unlimited practice while retaining all stage holds."""

    def __init__(self, env, task: dict, step_dt: float, *, enforce_timeout: bool = True):
        import torch

        from isaaclab_arena.progress_tracking.progress_tracker import ProgressTracker

        assert env.num_envs == 1, "A trajectory success window requires one environment"
        self._env = env
        self._enforce_timeout = enforce_timeout
        self.deadline_steps = math.ceil(task_timeout_s(task) / step_dt)
        criteria = make_success_criteria(task, step_dt, combine_pose_checks=True)
        self._progress = ProgressTracker([criteria], 1, env.device, env=env)
        self._step_index = torch.zeros(1, dtype=torch.long, device=env.device)
        self._steps = 0
        self._stage_names = stage_names(task)
        milestones = task["success"].get("milestones", [])
        self._required_names = [stage["name"] for stage in milestones if stage.get("required")] + [SUCCESS_STAGE]
        self.first_success_step: int | None = None

    def stage_progress(self) -> dict[str, dict]:
        """Read hold counters in task order, using the success sequence for mandatory stages.

        Optional milestones can lag behind the success sequence. Missing an optional stage
        must not hide a later required stage's completion in a live inspector.
        """
        rows = {}
        for row in self._progress.get_consecutive_step_summary(0):
            gate = row["sequence_name"] == SUCCESS_SEQUENCE
            names = self._required_names if gate else self._stage_names
            name = names[row["predicate_index"]]
            if gate or name not in rows:
                rows[name] = {
                    key: row[key] for key in ("status", "consecutive_steps", "required_steps", "first_satisfied_step")
                }
        return {name: rows[name] for name in self._stage_names}

    @property
    def stage_steps(self) -> dict[str, int | None]:
        """Return the step at which each stage was first completed, or None, keyed by stage name in order."""
        steps = dict.fromkeys(self._stage_names)
        for event in self._progress.get_events()[0]:
            if event.sequence_name != SUCCESS_SEQUENCE:
                steps[self._stage_names[event.predicate_index]] = event.step
            elif steps[SUCCESS_STAGE] is None and f"name='{SUCCESS_STAGE}'" in event.predicate_name:
                steps[SUCCESS_STAGE] = event.step
        return steps

    @property
    def score(self) -> float:
        """Return the progress score of the stages completed so far, in [0, 1]."""
        return self._progress.get_state()[0].overall_score

    @property
    def success(self) -> bool:
        """Return whether the task completed within the time limit."""
        return self.first_success_step is not None

    @property
    def timed_out(self) -> bool:
        """Return whether the deadline was reached before the task completed."""
        return self._enforce_timeout and self._steps >= self.deadline_steps and not self.success

    def observe_step(self) -> None:
        """Observe a completed control step and retain the first in-time success."""
        if self.success or self.timed_out:
            return
        self._steps += 1
        self._step_index.fill_(self._steps)
        self._progress.step(self._env, step_index=self._step_index)
        if bool(self._progress.is_complete()[0]):
            self.first_success_step = self._steps


def validate_task_success(success, project: str | None = None) -> None:
    """Check a success block's keys, values and condition tree without importing the simulator.

    project names the task's project; every project shares these predicates, so it does not change the check.
    """
    assert isinstance(success, dict), "task.success must be an object"
    unknown = set(success) - SUCCESS_KEYS
    assert not unknown, f"task.success has unknown keys {sorted(unknown)}"
    for key in ("hold_s", "max_speed_mps"):
        value = success.get(key, 1.0)
        assert isinstance(value, (int, float)) and math.isfinite(value) and value > 0, f"task.success.{key} must be > 0"
    settled = success.get("settled", [])
    assert isinstance(settled, list) and all(
        isinstance(name, str) and name for name in settled
    ), "task.success.settled must list object names"
    _validate_conditions(success.get("all_of"), "task.success")
    milestones = success.get("milestones", [])
    assert isinstance(milestones, list), "task.success.milestones must be a list"
    for index, milestone in enumerate(milestones):
        where = f"task.success.milestones[{index}]"
        assert (
            isinstance(milestone, dict) and not set(milestone) - MILESTONE_KEYS
        ), f"{where} takes only name, hold_s, scored, required and all_of"
        name = milestone.get("name")
        assert isinstance(name, str) and re.fullmatch(
            r"[a-z][a-z0-9_]*", name
        ), f"{where}.name must be an English snake_case name"
        value = milestone.get("hold_s", 1.0)
        assert isinstance(value, (int, float)) and math.isfinite(value) and value > 0, f"{where}.hold_s must be > 0"
        assert isinstance(milestone.get("scored", True), bool), f"{where}.scored must be true or false"
        assert isinstance(milestone.get("required", False), bool), f"{where}.required must be true or false"
        _validate_conditions(milestone.get("all_of"), where)
    names = stage_names({"success": success})
    assert len(set(names)) == len(names), f"task.success stage names must be unique and not {SUCCESS_STAGE!r}"


def _validate_conditions(conditions, where: str) -> None:
    assert isinstance(conditions, list) and conditions, f"{where}.all_of must list at least one condition"
    for index, node in enumerate(conditions):
        _validate_node(node, f"{where}.all_of[{index}]")


def _validate_node(node, where: str) -> None:
    assert isinstance(node, dict), f"{where} must be an object"
    kinds = node.keys() & {"all_of", "any_of", "at_least", "not", "predicate"}
    assert len(kinds) == 1, f"{where} needs exactly one of all_of, any_of, at_least, not or predicate"
    (kind,) = kinds
    if kind == "predicate":
        assert node["predicate"] in PREDICATES, f"{where}: unknown predicate {node['predicate']!r}"
        return
    if kind == "at_least":
        assert set(node) == {"at_least", "of"}, f"{where}: at_least takes only of"
        children = node["of"]
        assert isinstance(children, list) and children, f"{where}.of must list at least one condition"
        count = node["at_least"]
        assert isinstance(count, int) and 1 <= count <= len(
            children
        ), f"{where}.at_least must be between 1 and {len(children)}"
        for index, child in enumerate(children):
            _validate_node(child, f"{where}.of[{index}]")
        return
    assert set(node) == {kind}, f"{where}: {kind} takes no other keys"
    if kind == "not":
        _validate_node(node["not"], f"{where}.not")
        return
    children = node[kind]
    assert isinstance(children, list) and children, f"{where}.{kind} must list at least one condition"
    for index, child in enumerate(children):
        _validate_node(child, f"{where}.{kind}[{index}]")


def make_success_criteria(task: dict, step_dt: float, *, combine_pose_checks: bool = False):
    """Return the Arena completion criteria for a validated task block.

    Args:
        task: Scene task with ``id`` and a ``success`` block.
        step_dt: Control step in seconds, which converts ``hold_s`` to steps.
        combine_pose_checks: Share pose reads across adjacent spatial checks.

    Returns:
        One CompletionCriteria named after the task id. Its ordered predicates are the milestones and then the
        final condition, each weighted by its stage score. When some milestones are not required, that sequence
        is STAGES_SEQUENCE and only scores; SUCCESS_SEQUENCE, the required milestones and then the final
        condition, completes the criteria as well.
    """
    from isaaclab.managers import TerminationTermCfg

    from isaaclab_arena.progress_tracking.completion_criteria import CompletionCriteria, CriteriaCompletionMode
    from isaaclab_arena.tasks.predicates.temporal import TrueForConsecutiveStepsCfg

    def sequence(stages, scores):
        predicates = []
        for stage, score in zip(stages, scores):
            hold_steps = math.ceil(stage.get("hold_s", DEFAULT_HOLD_S) / step_dt)
            conditions = make_condition_term({"all_of": stage["all_of"]}).params["conditions"]
            if combine_pose_checks:
                conditions = _combine_pose_checks(conditions)
            # The stage name labels the predicate in Arena's progress events.
            params = {"name": stage["name"], "conditions": conditions}
            condition = TerminationTermCfg(func=stage_reached, params=params)
            predicates.append((TrueForConsecutiveStepsCfg(predicate=condition, required_steps=hold_steps), score))
        return predicates

    success = task["success"]
    milestones = success.get("milestones", [])
    final = {**success, "name": SUCCESS_STAGE, "all_of": final_conditions(success)}
    staged = sequence(milestones + [final], stage_scores(task))
    required = [milestone for milestone in milestones if milestone.get("required", False)]
    legacy = not any("required" in milestone for milestone in milestones)
    if legacy or len(required) == len(milestones):
        return CompletionCriteria(name=task["id"], predicate_sequence=staged)
    gate = sequence(required + [final], [0.0] * len(required) + [1.0])
    return CompletionCriteria(
        name=task["id"],
        predicate_sequences={SUCCESS_SEQUENCE: gate, STAGES_SEQUENCE: staged},
        logical=CriteriaCompletionMode.ANY,
    )


def stage_names(task: dict) -> list[str]:
    """Return the task's stage names in order: its milestones, then ``success``."""
    return [milestone["name"] for milestone in task["success"].get("milestones", [])] + [SUCCESS_STAGE]


def stage_scores(task: dict) -> list[float]:
    """Return each stage's share of the progress score, in stage order; the shares sum to 1."""
    milestones = task["success"].get("milestones", [])
    scored = sum(milestone.get("scored", True) for milestone in milestones)
    share = MILESTONE_SCORE / scored if scored else 0.0
    return [share if milestone.get("scored", True) else 0.0 for milestone in milestones] + [1.0 - share * scored]


def final_conditions(success: dict) -> list[dict]:
    """Return the final conditions including the configured settling checks."""
    max_speed = success.get("max_speed_mps", DEFAULT_MAX_SPEED_MPS)
    settled = [
        {"predicate": "velocity_below_threshold", "subject_name": name, "linear_velocity_threshold": max_speed}
        for name in success.get("settled", [])
    ]
    return success["all_of"] + settled


def make_condition_term(node: dict, project: str | None = None):
    """Return a termination term for a condition node; Arena resolves its scene references when the task starts.

    project names the task's project; every project shares these predicates, so it does not change the term.
    """
    from isaaclab.managers import SceneEntityCfg, TerminationTermCfg

    if "all_of" in node or "any_of" in node:
        kind = "all_of" if "all_of" in node else "any_of"
        children = [make_condition_term(child) for child in node[kind]]
        return TerminationTermCfg(func=all_of if kind == "all_of" else any_of, params={"conditions": children})
    if "at_least" in node:
        children = [make_condition_term(child) for child in node["of"]]
        return TerminationTermCfg(func=at_least, params={"count": node["at_least"], "conditions": children})
    if "not" in node:
        return TerminationTermCfg(func=negate, params={"condition": make_condition_term(node["not"])})
    module_name, function_name = PREDICATES[node["predicate"]].split(":")
    function = getattr(importlib.import_module(module_name), function_name)
    params = {key: value for key, value in node.items() if key != "predicate"}
    for key, value in params.items():
        # Arena predicates take scene entities (e.g. articulation joints) as ``*_cfg`` parameters.
        if key.endswith("_cfg") and isinstance(value, dict):
            params[key] = SceneEntityCfg(**value)
    # Report a misspelled or missing parameter when the task is built, not at the first step.
    inspect.signature(function).bind(None, **params)
    return TerminationTermCfg(func=function, params=params)


def _combine_pose_checks(conditions):
    """Evaluate adjacent box and tilt checks on the same pair of poses together."""
    from isaaclab.managers import TerminationTermCfg

    from isaaclab_arena.tasks.predicates.spatial import tilt_axis_aligned

    def pose_pair(term):
        # Unbounded or partial-axis boxes retain point_in_box's per-axis semantics.
        if term.func is point_in_box:
            bounds = (term.params["min_xyz"], term.params["max_xyz"])
            if any(len(corner) != 3 or None in corner for corner in bounds):
                return None
        if term.func in (point_in_box, tilt_axis_aligned):
            return term.params["subject_name"], term.params["receiver_name"]
        return None

    combined = []
    for pair, terms in groupby(conditions, key=pose_pair):
        box, *alignments = terms
        if pair and box.func is point_in_box and alignments and all(t.func is tilt_axis_aligned for t in alignments):
            combined.append(
                TerminationTermCfg(
                    func=_AlignedPointInBox,
                    params={"box": box.params, "alignments": [t.params for t in alignments]},
                )
            )
        else:
            combined.extend([box, *alignments])
    return combined


class _AlignedPointInBox:
    """Check a subject-local point and one or more axes against the same receiver pose."""

    def __init__(self, cfg, env):
        box = cfg.params["box"]
        self.subject, self.receiver = box["subject_name"], box["receiver_name"]
        self.offset_S = None

    def _prepare_geometry(self, reference, box, alignments):
        import torch

        tensor = reference.new_tensor
        self.offset_S = tensor(box.get("subject_offset_xyz", (0, 0, 0)))
        self.lower_R, self.upper_R = tensor(box["min_xyz"]), tensor(box["max_xyz"])
        assert self.lower_R.shape == self.upper_R.shape == (3,) and (self.lower_R <= self.upper_R).all()

        def axes(key):
            vectors = tensor([rule.get(key, (0, 0, 1)) for rule in alignments])
            norms = vectors.norm(dim=-1, keepdim=True)
            assert vectors.shape == (len(alignments), 3) and (norms > 0).all()
            return vectors / norms

        self.axes_S, self.axes_R = axes("subject_axis"), axes("receiver_axis")
        angles = [rule["max_tilt_rad"] for rule in alignments]
        assert all(0 <= angle <= math.pi for angle in angles)
        self.min_dot = tensor([math.cos(angle) for angle in angles])
        self.antiparallel = torch.tensor(
            [r.get("allow_antiparallel", False) for r in alignments], device=reference.device
        )

    def __call__(self, env, box, alignments):
        import torch

        from isaaclab.utils.math import quat_apply, quat_apply_inverse

        T_W_S = env.arena_world.get_pose_w(self.subject)
        T_W_R = env.arena_world.get_pose_w(self.receiver)
        if self.offset_S is None:
            self._prepare_geometry(T_W_S, box, alignments)
        q_W_S, q_W_R = T_W_S[:, 3:], T_W_R[:, 3:]
        point_W = T_W_S[:, :3] + quat_apply(q_W_S, self.offset_S)
        point_R = quat_apply_inverse(q_W_R, point_W - T_W_R[:, :3])
        inside = ((point_R >= self.lower_R) & (point_R <= self.upper_R)).all(dim=-1)
        subject_axes_W = quat_apply(q_W_S[:, None], self.axes_S)
        receiver_axes_W = quat_apply(q_W_R[:, None], self.axes_R)
        dot = (subject_axes_W * receiver_axes_W).sum(dim=-1)
        aligned = torch.where(self.antiparallel, dot.abs(), dot) >= self.min_dot
        return inside & aligned.all(dim=-1)


def all_of(env, conditions):
    """Return, per environment, whether every condition term holds."""
    result = conditions[0].func(env, **conditions[0].params)
    for condition in conditions[1:]:
        result = result & condition.func(env, **condition.params)
    return result


def any_of(env, conditions):
    """Return, per environment, whether at least one condition term holds."""
    result = conditions[0].func(env, **conditions[0].params)
    for condition in conditions[1:]:
        result = result | condition.func(env, **condition.params)
    return result


def at_least(env, count, conditions):
    """Return, per environment, whether at least ``count`` condition terms hold."""
    held = conditions[0].func(env, **conditions[0].params).long()
    for condition in conditions[1:]:
        held = held + condition.func(env, **condition.params).long()
    return held >= count


def stage_reached(env, name, conditions):
    """Return, per environment, whether every condition of the stage ``name`` holds."""
    return all_of(env, conditions)


def negate(env, condition):
    """Return, per environment, whether the condition term does not hold."""
    return ~condition.func(env, **condition.params)


def point_in_box(env, subject_name, receiver_name, min_xyz, max_xyz, subject_offset_xyz=(0.0, 0.0, 0.0)):
    """Return whether a subject point lies in an axis-aligned box of the receiver frame.

    Composes Arena's depth_in_range along the receiver's X, Y and Z axes.

    Args:
        env: Environment providing asset poses.
        subject_name: Subject asset name.
        receiver_name: Receiver asset name; its root frame holds the box.
        min_xyz: Lower box corner in the receiver frame (meters).
        max_xyz: Upper box corner in the receiver frame (meters).
        subject_offset_xyz: Checked point in the subject frame; defaults to its origin.
    """
    from isaaclab_arena.tasks.predicates.spatial import depth_in_range

    inside = None
    for axis, low, high in zip(((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)), min_xyz, max_xyz):
        within = depth_in_range(
            env,
            subject_name,
            receiver_name,
            (0.0, 0.0, 0.0),
            low,
            high,
            subject_offset_xyz=tuple(subject_offset_xyz),
            receiver_axis=axis,
        )
        inside = within if inside is None else inside & within
    return inside


def points_in_separate_boxes(env, subject_names, receiver_name, boxes, subject_offset_xyz=(0.0, 0.0, 0.0)):
    """Check that two subject points each hit a receiver box and share no hit.

    Args:
        env: Environment providing live asset poses.
        subject_names: Names of the two subjects, in the order of the point dimension.
        receiver_name: Asset whose root frame R defines all boxes.
        boxes: Inclusive (lower XYZ, upper XYZ) corners in R, in meters.
        subject_offset_xyz: Checked point in each subject's own root frame S.

    Returns:
        One Boolean per environment.
    """
    import torch

    from isaaclab.utils.math import quat_apply, quat_apply_inverse

    first, second = subject_names
    world = env.arena_world
    T_W_S = torch.stack((world.get_pose_w(first), world.get_pose_w(second)), dim=1)
    T_W_R = world.get_pose_w(receiver_name)[:, None, :]
    point_S = T_W_S.new_tensor(subject_offset_xyz)
    points_W = T_W_S[..., :3] + quat_apply(T_W_S[..., 3:], point_S)
    points_R = quat_apply_inverse(T_W_R[..., 3:], points_W - T_W_R[..., :3])

    bounds_R = points_R.new_tensor(boxes)
    assert bounds_R.ndim == 3 and bounds_R.shape[1:] == (2, 3), "Expected (num_boxes, 2, 3) box corners"
    # Hits are indexed by environment, subject, then box.
    points_R = points_R.unsqueeze(2)
    hits = ((points_R >= bounds_R[:, 0]) & (points_R <= bounds_R[:, 1])).all(dim=-1)
    first_hits, second_hits = hits.unbind(dim=1)
    return first_hits.any(dim=-1) & second_hits.any(dim=-1) & ~(first_hits & second_hits).any(dim=-1)


def body_tilt_axis_aligned(
    env,
    subject_name,
    subject_body,
    receiver_name,
    max_tilt_rad,
    subject_axis=(0.0, 0.0, 1.0),
    receiver_axis=(0.0, 0.0, 1.0),
):
    """Return whether an axis of one articulation body is within an angle of a receiver axis.

    Unlike Arena's tilt_axis_aligned it measures a named body instead of the root.

    Args:
        env: Environment providing asset poses.
        subject_name: Articulation asset name.
        subject_body: Body of the articulation whose axis is checked.
        receiver_name: Receiver asset name.
        max_tilt_rad: Largest accepted angle between the axes (radians).
        subject_axis: Axis in the body frame.
        receiver_axis: Axis in the receiver frame.
    """
    import torch

    from isaaclab.utils.math import quat_apply

    T_W_S = env.arena_world.get_body_pose_w(subject_name, subject_body)
    T_W_R = env.arena_world.get_pose_w(receiver_name)
    axis_S = torch.nn.functional.normalize(T_W_S.new_tensor(subject_axis), dim=0)
    axis_R = torch.nn.functional.normalize(T_W_R.new_tensor(receiver_axis), dim=0)
    subject_axis_W = quat_apply(T_W_S[:, 3:], axis_S.expand(env.num_envs, -1))
    receiver_axis_W = quat_apply(T_W_R[:, 3:], axis_R.expand(env.num_envs, -1))
    return torch.sum(subject_axis_W * receiver_axis_W, dim=-1) >= math.cos(max_tilt_rad)


def contact_material_active(env, name):
    """Return whether the scene's contact-material rule ``name`` is active, such as a bulb lit by its socket.

    Args:
        env: Environment whose scene defines ``contact_materials``.
        name: Rule name in the scene's ``contact_materials``.
    """
    materials = env.d01_contact_materials
    assert name in materials.names, f"Unknown contact material {name!r}; the scene defines {materials.names}"
    return materials.remaining[:, materials.names.index(name)].to(env.device) > 0


def joint_position_in_range(env, asset_cfg, min_position=None, max_position=None):
    """Return whether one joint's raw position (radians or meters) lies in an inclusive range.

    Unlike Arena's openness predicates it does not normalize by the joint limits, so it also applies to
    unlimited revolute joints whose position accumulates over full turns.

    Args:
        env: Environment providing the articulation.
        asset_cfg: Articulation and its single joint.
        min_position: Inclusive lower bound, or None for no lower bound.
        max_position: Inclusive upper bound, or None for no upper bound.
    """
    from isaaclab_arena.utils.joint_utils import get_unnormalized_joint_position

    assert min_position is not None or max_position is not None, "joint_position_in_range needs a bound"
    position = get_unnormalized_joint_position(env, asset_cfg)
    inside = None
    if min_position is not None:
        inside = position >= min_position
    if max_position is not None:
        below = position <= max_position
        inside = below if inside is None else inside & below
    return inside
