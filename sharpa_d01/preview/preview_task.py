# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Inspect a single D01 episode without resetting the scene when the goal is reached."""

from isaaclab_arena.tasks.task_success import DEFAULT_HOLD_S, SUCCESS_STAGE, TaskSuccessWindow


def _joint_units(base, success):
    """Read linear and angular units for joint bounds from the live scene once on load."""
    targets = {}

    def collect(node):
        if node.get("predicate") == "joint_position_in_range":
            cfg = node["asset_cfg"]
            targets.setdefault(cfg["name"], set()).update(cfg["joint_names"])
        if "not" in node:
            collect(node["not"])
        for child in node.get("all_of") or node.get("any_of") or node.get("of", []):
            collect(child)

    for stage in [*success.get("milestones", []), success]:
        collect(stage)
    if not targets:
        return {}

    import isaaclab.sim as sim_utils
    from pxr import Usd, UsdPhysics

    units = {}
    for name, joints in targets.items():
        obj = base.scene.articulations.get(name)
        if obj is None:
            continue
        root = sim_utils.find_first_matching_prim(obj.cfg.prim_path)
        if not root:
            continue
        for prim in Usd.PrimRange(root):
            if prim.GetName() in joints:
                if prim.IsA(UsdPhysics.PrismaticJoint):
                    units.setdefault(name, {})[prim.GetName()] = "mm"
                elif prim.IsA(UsdPhysics.RevoluteJoint):
                    units.setdefault(name, {})[prim.GetName()] = "rad"
    return units


class PreviewTask:
    """Observe every completed control step without a preview deadline."""

    def __init__(self, base):
        scene = base.cfg.d01_scene_metadata["scene"]
        self.task = scene.get("task") or {}
        self.randomization = scene.get("randomization") or {}
        self.joint_units = _joint_units(base, self.task.get("success", {}))
        self.stage_labels = self._stage_labels()
        self.episode = 0
        self.reset(base)

    def _stage_labels(self):
        """Build concise rule labels for the GL window. The web panel shows the full predicate tree."""
        success = self.task.get("success", {})
        if not success:
            return {}
        milestones = success.get("milestones", [])
        legacy = not any("required" in stage for stage in milestones)
        labels = {}
        for stage in [*milestones, {"name": SUCCESS_STAGE, "required": True, **success}]:
            name = stage["name"]
            label = "Final condition" if name == SUCCESS_STAGE else name.replace("_", " ").capitalize()
            if not legacy and not stage.get("required"):
                label += " (optional)"
            bounds = []
            if len(stage["all_of"]) == 1:
                condition = stage["all_of"][0]
                if condition.get("predicate") == "joint_position_in_range":
                    cfg = condition["asset_cfg"]
                    unit = self.joint_units.get(cfg["name"], {}).get(cfg["joint_names"][0], "")
                    scale = 1000 if unit == "mm" else 1
                    for key, operator in [("min_position", ">="), ("max_position", "<=")]:
                        if key in condition:
                            bounds.append(f"{operator} {condition[key] * scale:g} {unit}".rstrip())
            bounds.append(f"{stage.get('hold_s', DEFAULT_HOLD_S):g} s")
            labels[name] = {"label": label, "rule": "  /  ".join(bounds)}
        return labels

    def reset(self, base):
        self.episode += 1
        self.window = None
        if "success" in self.task:
            self.window = TaskSuccessWindow(base, self.task, base.step_dt, enforce_timeout=False)
        self.initial_xy = {}
        for name in self.randomization.get("placement", {}):
            if name in base.scene.keys():
                t_W = base.scene[name].data.root_pose_w.torch[0, :2]
                self.initial_xy[name] = (t_W - base.scene.env_origins[0, :2]).tolist()

    def observe_step(self):
        """Evaluate the previous control step once, retaining success until reset."""
        if self.window:
            self.window.observe_step()

    def snapshot(self):
        """Return a detached report for both the GL window and the web panel."""
        result = {
            "episode": self.episode,
            "status": "unscored",
            "id": self.task.get("id"),
            "instruction": self.task.get("instruction", self.task.get("name", "")),
            "initial_xy_m": self.initial_xy,
            "joint_units": self.joint_units,
            "placement_mode": self.randomization.get("placement_mode", "constrained"),
            "randomized": self.randomization.get("enabled", False),
            "seed": self.randomization.get("seed", 42),
            "placement": self.randomization.get("placement", {}),
        }
        if self.window:
            result.update(
                status="success" if self.window.success else "running",
                stages=self.window.stage_progress(),
                stage_labels=self.stage_labels,
                score=self.window.score,
            )
        return result
