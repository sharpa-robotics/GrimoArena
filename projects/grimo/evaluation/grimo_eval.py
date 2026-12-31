# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Write the Arena experiment that evaluates one benchmark PolicyServer on the Grimo tasks.

    python -m projects.grimo.evaluation.grimo_eval --track mobile --out grimo_v1.yaml --setting grimo24_v1 --hdr_dir <hdrs> --floor_dir <floors>
    python -m sharpa_d01.experiment_runner --experiment_config grimo_v1.yaml --output_dir results/
    # Quick check of the connection, not the benchmark
    python -m projects.grimo.evaluation.grimo_eval --track mobile --out grimo_check.yaml [--tasks T01,T02] [--port 8000]

Each task is one Run on its Grimo scene, judged by the scene's success condition and time limit. The policy receives
the scene's English instruction, the cameras the recordings were exported with (head 640x480, wrists 480x480, rendered
with the export profile's renderer settings), tactile on tactile tracks, and commands the base through the chassis
controller on mobile tracks.

Without --setting, the scenes run as recorded: without most of the room's furniture and objects, which the setting's
scenes show, on layouts that follow each scene's own randomization seed, and with the scene's own time limit. Use this
only to check that a server, the simulation and the result files work together.

With --setting, every task runs that evaluation setting's layouts under each condition (projects/grimo/evaluation/eval_settings),
on derived scenes written next to the experiment; see projects.grimo.evaluation.eval_setting. --num_envs packs up to that many
layouts of condition A into one Run, one environment each, so one
PolicyServer serves them together; B and C run one Run per lighting or HDR, one environment per layout it covers. projects.grimo.evaluation.grimo_report summarizes the results.

--inference_latency_s keeps the simulation running while the policy infers: the robot holds its last targets for that
simulated time before every action chunk, and its start pose before an episode's first. With --setting such an episode
lasts up to 3 instead of 1.5 times the longest recording, waiting included, and ends early once 1.5 times the longest
recording passes without a new stage. Without the option the simulation pauses during inference.
"""

from __future__ import annotations

import argparse
import json
import yaml
from pathlib import Path

from projects.grimo.evaluation.eval_setting import eval_runs, load_setting
from sharpa_policy_protocol.spec import BASE, TRACKS, interface_for_track

SCENES = Path(__file__).resolve().parents[1] / "scenes"
HEAD_IMAGE_SIZE = [640, 480]
"""Head camera output (width, height) of the exported recordings (projects/grimo/export.json)."""
EXPORT_CONFIG = Path(__file__).resolve().parents[1] / "export.json"
"""Replay export profile whose camera renderer settings the evaluation cameras use."""


def scene_paths() -> dict[str, Path]:
    """Return the Grimo scene file of each task ID, ``T01`` to ``T24``."""
    return {path.name[:3]: path for path in sorted(SCENES.glob("T[0-9][0-9]_*.json"))}


def experiment(
    track: str,
    tasks: list[str],
    host: str,
    port: int,
    num_envs: int,
    num_episodes: int,
    video_dir: str,
    robot_config: str = "",
    inference_latency_s: float = 0.0,
) -> dict:
    """Return the typed Arena experiment with one Run per task.

    Args:
        track: Benchmark track of the policy under test.
        tasks: Task IDs to evaluate, in order.
        host: PolicyServer host.
        port: PolicyServer port.
        num_envs: Parallel environments per task.
        num_episodes: Episodes per task.
        video_dir: Directory for per-episode videos, one subdirectory per task; empty disables them.
        robot_config: D01 robot configuration whose reset pose starts every episode; the package's when empty.
        inference_latency_s: Simulated time each inference takes; 0 pauses the simulation instead.
    """
    scenes = scene_paths()
    unknown = [task for task in tasks if task not in scenes]
    assert not unknown, f"Unknown Grimo tasks {unknown}; available: {sorted(scenes)}"
    runs = {}
    for task in tasks:
        output_dir = str(Path(video_dir) / task) if video_dir else ""
        runs[task] = _run(
            scenes[task],
            track,
            host,
            port,
            num_envs,
            num_episodes,
            output_dir,
            robot_config,
            inference_latency_s=inference_latency_s,
        )
    return {"runs": runs}


def setting_experiment(
    setting_name: str,
    conditions: list[str],
    num_layouts: int | None,
    hdr_dir: Path | None,
    scene_dir: Path,
    track: str,
    tasks: list[str],
    host: str,
    port: int,
    layouts_per_run: int,
    video_dir: str,
    robot_config: str = "",
    floor_dir: Path | None = None,
    inference_latency_s: float = 0.0,
    dynamic_latency: bool = False,
) -> tuple[dict, dict]:
    """Return the experiment of an evaluation setting and its record.

    The derived scenes go to ``scene_dir``. The record holds the setting, the cameras' renderer settings, the
    simulated inference latency and every Run's task, condition, layouts, seeds and visual parameters.

    Args:
        setting_name: Setting name under projects/grimo/evaluation/eval_settings, or a setting YAML path.
        conditions: Conditions to evaluate; all of the setting's when empty.
        num_layouts: Layouts per task and condition, the setting's first; all when None.
        hdr_dir: Directory holding the setting's HDR files; required for condition C.
        scene_dir: Directory for the derived scenes and room layers.
        track: Benchmark track of the policy under test.
        tasks: Task IDs to evaluate, in order.
        host: PolicyServer host.
        port: PolicyServer port.
        layouts_per_run: Most consecutive layouts of condition A in one Run, one environment each.
        video_dir: Directory for per-episode videos and posters, ``<task>/<condition>/<layout>.mp4`` and ``.jpg``
            with a three-digit layout; empty disables them.
        robot_config: D01 robot configuration whose reset pose starts every episode; the package's when empty.
        floor_dir: Directory holding the setting's floor textures; required for a condition C with a floor.
        inference_latency_s: Simulated time each inference takes; 0 pauses the simulation instead.
        dynamic_latency: The simulation runs on for the measured time of each decision instead. Selects the time
            limits only; the caller sets the policy option.
    """
    setting = load_setting(setting_name)
    conditions = conditions or sorted(setting["conditions"])
    num_layouts = setting["layouts"] if num_layouts is None else num_layouts
    scenes = scene_paths()
    unknown = [task for task in tasks if task not in scenes]
    assert not unknown, f"Unknown Grimo tasks {unknown}; available: {sorted(scenes)}"
    runs = {}
    render = json.loads(EXPORT_CONFIG.read_text())["render"]
    camera_render = {key: render[key] for key in ("max_bounces", "dlss_mode")}
    record = {
        "setting": setting,
        "track": track,
        "camera_render": camera_render,
        "inference_latency_s": inference_latency_s,
        "runs": {},
    }
    for task in tasks:
        task_runs = eval_runs(
            setting,
            task,
            scenes[task],
            conditions,
            num_layouts,
            hdr_dir,
            scene_dir / "rooms",
            layouts_per_run,
            floor_dir,
            unpaused=dynamic_latency or inference_latency_s > 0,
        )
        for run in task_runs:
            path = scene_dir / run.condition / f"{run.name}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(run.scene, indent=2) + "\n")
            num_envs = len(run.layouts)
            stems = [f"{task}/{run.condition}/{layout:03d}" for layout in run.layouts]
            # One episode per environment; an environment that finishes first runs uncounted spare episodes.
            runs[run.name] = _run(
                path, track, host, port, num_envs, num_envs, video_dir, robot_config, stems, inference_latency_s
            )
            record["runs"][run.name] = {
                "task": task,
                "condition": run.condition,
                "scene_config": str(path),
                **run.parameters,
            }
    return {"runs": runs}, record


def _run(
    scene_path: Path,
    track: str,
    host: str,
    port: int,
    num_envs: int,
    num_episodes: int,
    output_dir: str,
    robot_config: str = "",
    episode_stems: list[str] = (),
    inference_latency_s: float = 0.0,
) -> dict:
    """Return one Run of a policy on a scene file whose task has an instruction and a success condition.

    ``episode_stems`` names each environment's video below ``output_dir``; empty names them by environment.
    """
    stems = {"episode_stems": list(episode_stems)} if episode_stems else {}
    interface = interface_for_track(track)
    scene = json.loads(scene_path.read_text())["task"]
    assert scene.get("instruction"), f"{scene_path.name} has no task.instruction"
    assert "success" in scene, f"{scene_path.name} has no task.success"
    return {
        "environment": {
            "type": "sharpa_d01",
            "scene_config": str(scene_path),
            "robot_config": robot_config,
            "enable_cameras": True,
            "camera_capture": {"head_image_size": list(HEAD_IMAGE_SIZE), "export_render": True},
            "enable_tactile": bool(interface.tactile_keys),
            "chassis_control": BASE in interface.part_keys,
            "render": {"backend": "none"},
            # Per-step object states next to each video, so changed stages can be judged again offline.
            "record_state_trace": bool(output_dir),
        },
        "policy": {
            "type": "sharpa_bench.bench_remote_policy.BenchRemotePolicy",
            "host": host,
            "port": port,
            "track": track,
            # Empty: the policy receives the scene's task.instruction.
            "instruction": "",
            "inference_latency_s": inference_latency_s,
            "output_dir": output_dir,
            **stems,
        },
        "environment_builder": {
            "num_envs": num_envs,
            # The Grimo room spans 11.1 m along y; closer spacing puts a neighbour's walls inside the room.
            "env_spacing": 15.0,
            "presets": "NEWTON",
        },
        "rollout_limit": {"num_episodes": num_episodes},
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--track", choices=tuple(TRACKS), required=True)
    parser.add_argument("--out", type=Path, required=True, help="Experiment YAML to write")
    parser.add_argument("--tasks", default="", help="Comma-separated task IDs; all 24 by default")
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--num_envs", type=int, default=1, help="With --setting: most layouts of condition A in one Run"
    )
    parser.add_argument("--num_episodes", type=int, default=10)
    parser.add_argument(
        "--video_dir",
        default="",
        help="Per-episode videos: one subdirectory per Run, or <task>/<condition>/<layout>.mp4 with --setting",
    )
    parser.add_argument(
        "--robot_config",
        type=Path,
        default=None,
        help=(
            "Robot configuration with the recorded start pose (sharpa_d01.evaluation.ready_pose); the package's by"
            " default"
        ),
    )
    parser.add_argument("--setting", default="", help="Evaluation setting name or YAML; replaces --num_episodes")
    parser.add_argument("--conditions", default="", help="Comma-separated setting conditions; all by default")
    parser.add_argument("--layouts", type=int, default=None, help="Evaluate only the setting's first layouts")
    parser.add_argument("--hdr_dir", type=Path, default=None, help="Directory holding the setting's HDR files")
    parser.add_argument("--floor_dir", type=Path, default=None, help="Directory holding the setting's floor textures")
    parser.add_argument("--scene_dir", type=Path, default=None, help="Derived scenes; <out stem>_scenes by default")
    parser.add_argument(
        "--inference_latency_s",
        type=float,
        default=0.0,
        help="Simulated time each inference takes while the robot holds its last targets; 0 pauses the simulation",
    )
    args = parser.parse_args(argv)
    robot_config = str(args.robot_config.resolve()) if args.robot_config else ""
    tasks = [task.strip() for task in args.tasks.split(",") if task.strip()] or list(scene_paths())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.setting:
        conditions = [condition.strip() for condition in args.conditions.split(",") if condition.strip()]
        scene_dir = (args.scene_dir or args.out.with_name(f"{args.out.stem}_scenes")).resolve()
        config, record = setting_experiment(
            args.setting,
            conditions,
            args.layouts,
            args.hdr_dir,
            scene_dir,
            args.track,
            tasks,
            args.host,
            args.port,
            args.num_envs,
            args.video_dir,
            robot_config,
            args.floor_dir,
            args.inference_latency_s,
        )
        record_path = args.out.with_name(f"{args.out.stem}_runs.json")
        record_path.write_text(json.dumps(record, indent=2) + "\n")
        print(f"Wrote the setting's runs to {record_path} and their scenes to {scene_dir}")
    else:
        config = experiment(
            args.track,
            tasks,
            args.host,
            args.port,
            args.num_envs,
            args.num_episodes,
            args.video_dir,
            robot_config,
            args.inference_latency_s,
        )
    args.out.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True))
    if not args.setting:
        print(
            "Without --setting this is a check of the connection, not the benchmark: the scenes lack most of the room's"
            " furniture and objects and use other layouts and time limits"
        )
    timing = f"runs on for {args.inference_latency_s} s" if args.inference_latency_s else "pauses"
    print(
        f"Wrote {len(config['runs'])} runs for track {args.track} to {args.out}; the simulation {timing} per inference"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
