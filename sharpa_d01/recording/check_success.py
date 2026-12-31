# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Check exported D01 recordings against their task's success condition by restoring each recorded state.

Use the recorded task rules when present, with the current task JSON as a fallback for older recordings;
``--current_task`` always uses the current task JSON. Restore states, including recorded contact-material
switches such as a lit bulb, without stepping physics and evaluate the task predicates within its time limit.
Each result also gives the progress score, when each stage was first completed, and any milestone that already holds
in the initial frame.

    .venv/bin/python -m sharpa_d01.recording.check_success <recording folder>...
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

from scene_builder.config import PROJECTS_DIR

RESULT_MARK = "CHECK_RESULT "
SCENES = PROJECTS_DIR
EPISODE_GROUP = "simulation/trajectory/demo_0"


def task_scene(task_id: str) -> Path:
    """Return the one scene JSON named ``<task id>_*.json`` among the project scenes."""
    matches = sorted(SCENES.glob(f"*/scenes/{task_id}_*.json"))
    assert len(matches) == 1, f"Expected one scene for task {task_id}, found {[str(m) for m in matches]}"
    return matches[0]


def recording_task_id(recording: Path) -> str:
    """Return the task id stored in an exported recording's meta.json."""
    return json.loads((recording / "meta.json").read_text(encoding="utf-8"))["task"]["id"]


def load_states(recording: Path):
    """Return the recorded states, contact-material switches, manifest and snapshot, with the initial state in
    row zero."""
    import h5py

    with h5py.File(recording / "recording.hdf5", "r") as file:
        states, materials = read_episode_states(file[EPISODE_GROUP])
        manifest = json.loads(file["simulation/manifest_json"][()])
        snapshot = json.loads(file["simulation/snapshot_json"][()])
    return states, materials, manifest, snapshot


def read_episode_states(episode):
    """Read the recorded state and material channels, with the initial state at row zero."""
    import numpy as np

    states = {}
    for kind in episode["states"]:
        states[kind] = {}
        for name in episode["states"][kind]:
            states[kind][name] = {
                field: np.concatenate(
                    [episode["initial_state"][kind][name][field][()], episode["states"][kind][name][field][()]]
                )
                for field in episode["states"][kind][name]
            }
    materials = {}
    if "contact_materials" in episode.get("physics", {}):
        for name in episode["physics"]["contact_materials"]:
            materials[name] = np.concatenate([
                episode["initial_physics"]["contact_materials"][name][()],
                episode["physics"]["contact_materials"][name][()],
            ])
    return states, materials


def state_at(states, row: int, device):
    """Return one recorded row as the nested tensor dictionary InteractiveScene.reset_to expects."""
    import torch

    return {
        kind: {
            name: {field: torch.as_tensor(values[row : row + 1], device=device) for field, values in fields.items()}
            for name, fields in entities.items()
        }
        for kind, entities in states.items()
    }


def restore_state_rows(base, states, materials, num_rows):
    """Restore each recorded state and its contact switches before yielding its row index."""
    import torch

    for row in range(num_rows):
        base.scene.reset_to(state_at(states, row, base.device), env_ids=[0], is_relative=True)
        if materials:
            switches = {name: torch.as_tensor(value[row], device=base.device) for name, value in materials.items()}
            base.d01_contact_materials.restore(switches, 0)
        base.sim.forward()
        yield row


def check_group(scene_config: Path, recordings: list[Path], device: str, current_task_only: bool = False):
    """Restore every recording of one task in one environment and yield a result per recording.

    ``current_task_only`` judges every recording by the current task JSON instead of its recorded rules.
    """
    import torch

    from isaaclab_arena.progress_tracking.progress_tracker import _create_predicate_from_config
    from isaaclab_arena.tasks.task_success import TaskSuccessWindow, final_conditions, make_condition_term
    from scene_builder.config import load_scene_config
    from sharpa_d01.runtime import launch_d01

    current_task = load_scene_config(scene_config).task
    launch = SimpleNamespace(
        viz="none", window_width=800, window_height=600, robot_usd=None, robot_config=None, device=device,
        num_envs=1, env_spacing=10.0, seed=42, scene_config=str(scene_config), control_processing=False,
        enable_cameras=False, camera_groups=(), head_camera=None, camera_fps=30.0, control_backend="cuda",
    )  # fmt: skip
    with launch_d01(launch) as env:
        base = env.unwrapped
        with torch.inference_mode():
            for recording in recordings:
                states, materials, manifest, snapshot = load_states(recording)
                recorded_task = snapshot.get("scene", {}).get("task")
                use_recorded = recorded_task and "success" in recorded_task and not current_task_only
                task = recorded_task if use_recorded else current_task
                assert task is not None and "success" in task, f"{scene_config} has no task.success block"
                step_dt = snapshot["step_dt"]
                rows = states["articulation"]["robot"]["root_pose"].shape[0]
                env.reset()
                window = TaskSuccessWindow(base, task, step_dt)
                nodes = final_conditions(task["success"])
                parts = [_create_predicate_from_config(make_condition_term(node), base) for node in nodes]
                milestones = {
                    milestone["name"]: _create_predicate_from_config(
                        make_condition_term({"all_of": milestone["all_of"]}), base
                    )
                    for milestone in task["success"].get("milestones", [])
                }
                for row in restore_state_rows(base, states, materials, min(rows, window.deadline_steps + 1)):
                    if row == 0:
                        met_at_start = all(bool(part(base)[0]) for part in parts)
                        milestones_at_start = [name for name, part in milestones.items() if bool(part(base)[0])]
                    else:
                        window.observe_step()
                final = [bool(part(base)[0]) for part in parts]
                first_success = window.first_success_step
                yield {
                    "recording": recording.name,
                    "task": task["id"],
                    "steps": rows - 1,
                    "step_dt": step_dt,
                    "success": window.success,
                    "timed_out": window.timed_out,
                    "first_success_s": None if first_success is None else round(first_success * step_dt, 2),
                    "unmet_at_end": [_describe(node) for node, ok in zip(nodes, final) if not ok],
                    "met_at_start": met_at_start,
                    "milestones_met_at_start": milestones_at_start,
                    "recorded_success": manifest.get("success"),
                    "score": round(window.score, 4),
                    "stages_s": {
                        name: None if step is None else round(step * step_dt, 2)
                        for name, step in window.stage_steps.items()
                    },
                }


def _describe(node: dict) -> str:
    """Return a short readable label for a condition node."""
    if "predicate" in node:
        names = [
            str(node[key]) for key in ("subject_name", "object_name", "receiver_name", "target_name") if key in node
        ]
        names = [*node.get("subject_names", []), *names]
        if "asset_cfg" in node:
            names.append(node["asset_cfg"]["name"])
        if isinstance(node.get("name"), str):
            names.append(node["name"])
        return f"{node['predicate']}({', '.join(names)})"
    kind = next(iter(node))
    if kind == "not":
        return f"not {_describe(node['not'])}"
    if kind == "at_least":
        return f"at_least[{node['at_least']} of {len(node['of'])}]"
    return f"{kind}[{len(node[kind])}]"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("recordings", nargs="+", type=Path, help="Exported recording directories with recording.hdf5")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, help="Optional JSON file for all results")
    parser.add_argument(
        "--current_task", action="store_true", help="Judge by the current task JSON instead of the recorded rules"
    )
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    recordings = [path.resolve() for path in args.recordings if (path / "recording.hdf5").is_file()]
    assert recordings, "No recording directories with recording.hdf5 were given"

    if args.worker is not None:
        for result in check_group(args.worker, recordings, args.device, args.current_task):
            print(RESULT_MARK + json.dumps(result, ensure_ascii=False), flush=True)
        return

    groups = {}
    for recording in recordings:
        groups.setdefault(recording_task_id(recording), []).append(recording)
    results = []
    # One Isaac Sim process hosts one environment, so each task runs in its own worker.
    for task_id, members in sorted(groups.items()):
        scene = task_scene(task_id)
        print(f"Checking {len(members)} {task_id} recordings against {scene.relative_to(SCENES)}", flush=True)
        command = [sys.executable, "-m", "sharpa_d01.recording.check_success", "--worker", str(scene),
                   "--device", args.device, *(["--current_task"] if args.current_task else []),
                   *map(str, members)]  # fmt: skip
        worker = subprocess.run(command, capture_output=True, text=True)
        lines = [line[len(RESULT_MARK) :] for line in worker.stdout.splitlines() if line.startswith(RESULT_MARK)]
        if worker.returncode != 0 or len(lines) != len(members):
            print(worker.stdout[-3000:] + worker.stderr[-3000:], file=sys.stderr)
            raise SystemExit(f"Checking {task_id} failed with exit code {worker.returncode}")
        for line in lines:
            result = json.loads(line)
            results.append(result)
            if result["success"]:
                verdict = f"success at {result['first_success_s']} s"
            else:
                verdict = "timed out" if result["timed_out"] else "NOT successful"
            stages = ", ".join(f"{name} {'-' if at is None else at}" for name, at in result["stages_s"].items())
            print(f"  {result['recording']}: {verdict} of {result['steps'] * result['step_dt']:.1f} s"
                  + f"; score {result['score']:.2f} ({stages})"
                  + (f"; unmet at end: {', '.join(result['unmet_at_end'])}" if result["unmet_at_end"] else "")
                  + ("; WARNING: final predicates already hold in the initial frame" if result["met_at_start"] else "")
                  + (f"; WARNING: milestones hold in the initial frame: {', '.join(result['milestones_met_at_start'])}"
                     if result["milestones_met_at_start"] else ""),
                  flush=True)  # fmt: skip
    if args.output:
        args.output.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    passed = sum(result["success"] for result in results)
    print(f"{passed}/{len(results)} recordings meet their task success condition", flush=True)


if __name__ == "__main__":
    main()
