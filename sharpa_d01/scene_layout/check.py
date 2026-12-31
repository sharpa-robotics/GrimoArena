# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Build the task scenes of a layout in simulation and check that they start sound.

    python -m sharpa_d01.scene_layout.check --layout layouts/layout_0000 [--tasks T01,T21] [--gpus 0,1,2,3] \
        [--robot_config robot_config_ready.json]

The task scenes are the layout's scenes/*.json with a task; each is named by its task ID (the scene's task.id,
else its file stem). Each is built in its own process with the head camera, reset, and held still for one second.
The check writes check/<task>.json and check/<task>.jpg to the layout directory and prints a table: how far the
robot base and the furthest object moved while held (interpenetration or missing support shows up as motion), and
whether the task's first stage (its first milestone, else its final conditions) already holds at the start.
Compare with the nominal layout, built the same way. With --robot_config (for example the ready pose that
sharpa_d01.evaluation.ready_pose writes for evaluations) the robot starts in that pose, so the head camera looks at
the work surface rather than straight ahead.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

SETTLE_STEPS = 30
"""Control steps (one second at 30 Hz) the robot holds its start pose."""
MOVED_M = 0.03
"""Displacement over the settle time that counts as an object or the robot not resting."""


def first_stage_holds(base) -> bool | None:
    """Return whether the first stage of the scene's task holds in environment 0.

    The first stage is the first milestone when the task has milestones, since its final conditions may hold from
    the start (closed scissors), and the final conditions otherwise. Either holding at the start means the task
    succeeds without the robot doing anything.
    """
    from isaaclab_arena.progress_tracking.progress_tracker import _create_predicate_from_config
    from isaaclab_arena.tasks.task_success import final_conditions, make_condition_term

    task = base.cfg.d01_scene_metadata["scene"].get("task") or {}
    if "success" not in task:
        return None
    milestones = task["success"].get("milestones")
    nodes = milestones[0]["all_of"] if milestones else final_conditions(task["success"])
    return all(
        bool(_create_predicate_from_config(make_condition_term(node), base)(base).reshape(-1)[0].item())
        for node in nodes
    )


def check_scene(scene: Path, out: Path, robot_config: Path | None = None) -> dict:
    """Build one scene, hold the robot still and return what moved; also save the head camera image."""
    from sharpa_d01.camera.config import camera_config
    from sharpa_d01.runtime import launch_d01

    launch = SimpleNamespace(
        viz="none",
        window_width=640,
        window_height=480,
        robot_usd=None,
        robot_config=str(robot_config) if robot_config else None,
        device="cuda:0",
        num_envs=1,
        env_spacing=15.0,
        seed=0,
        scene_config=str(scene),
        control_processing=False,
        enable_cameras=True,
        camera_groups=("head",),
        head_camera=camera_config("head", [640, 480]),
        camera_fps=30.0,
        control_backend="cuda",
    )
    with launch_d01(launch) as env:
        import numpy as np
        import torch

        from PIL import Image

        from sharpa_d01.robot.joints import POSITION_JOINTS

        base = env.unwrapped
        obs, _ = env.reset()
        robot = base.scene["robot"]
        ids, _ = robot.find_joints(POSITION_JOINTS, preserve_order=True)
        action = torch.cat((robot.data.default_joint_pos.torch[:, ids], torch.zeros((1, 4), device=base.device)), dim=1)
        bodies = dict(base.scene.rigid_objects, **base.scene.articulations)

        def positions():
            return {name: body.data.root_pos_w.torch[0].cpu().numpy().copy() for name, body in bodies.items()}

        start = positions()
        success_at_start = first_stage_holds(base)
        for _ in range(SETTLE_STEPS):
            obs, *_ = env.step(action)
        end = positions()
        moved = {name: float(np.linalg.norm(end[name] - start[name])) for name in bodies}
        image = obs["cameras"]["head_camera_left"][0].cpu().numpy()
        Image.fromarray(image).save(out.with_suffix(".jpg"), quality=85)
    objects = {name: value for name, value in moved.items() if name != "robot"}
    worst = max(objects, key=objects.get) if objects else None
    return {
        "scene": str(scene),
        "robot_moved_m": moved["robot"],
        "worst_object": worst,
        "worst_object_moved_m": objects.get(worst, 0.0),
        "objects_moved": sorted(name for name, value in objects.items() if value > MOVED_M),
        "success_at_start": success_at_start,
    }


def layout_tasks(layout: Path) -> dict[str, Path]:
    """Return the task scene files of a layout directory by task ID, in task ID order."""
    from sharpa_d01.scene_layout.room import scene_id

    tasks = {}
    for path in sorted((layout / "scenes").glob("*.json")):
        scene = json.loads(path.read_text())
        if "task" in scene:
            tasks[scene_id(path, scene)] = path
    return dict(sorted(tasks.items()))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", type=Path, help="Layout directory written by python -m sharpa_d01.scene_layout")
    parser.add_argument("--tasks", default="", help="Comma-separated task IDs; every scene of the layout by default")
    parser.add_argument("--gpus", default="0", help="Comma-separated GPUs, one scene process at a time on each")
    parser.add_argument("--robot_config", type=Path, default=None, help="Robot configuration with the start pose")
    parser.add_argument("--scene", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--result", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.scene:
        # Worker: one scene per process, since Isaac Sim starts once per process.
        result = check_scene(args.scene, args.result, args.robot_config)
        args.result.write_text(json.dumps(result, indent=2) + "\n")
        return 0

    scenes = layout_tasks(args.layout)
    tasks = [task.strip() for task in args.tasks.split(",") if task.strip()]
    unknown = [task for task in tasks if task not in scenes]
    assert not unknown, f"Unknown tasks {unknown}; the layout has {sorted(scenes)}"
    scenes = {task: path for task, path in scenes.items() if not tasks or task in tasks}
    out = args.layout / "check"
    out.mkdir(exist_ok=True)
    queue = list(scenes.items())
    running = {}
    gpus = args.gpus.split(",")
    while queue or running:
        for gpu in gpus:
            if gpu not in running and queue:
                task, scene = queue.pop(0)
                log = (out / f"{task}.log").open("w")  # Closed when the scene process exits.
                command = [sys.executable, "-m", "sharpa_d01.scene_layout.check", "--scene", str(scene)]
                command += ["--result", str(out / f"{task}.json")]
                if args.robot_config:
                    command += ["--robot_config", str(args.robot_config.resolve())]
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, OMNI_KIT_ACCEPT_EULA="YES")
                running[gpu] = (task, subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env), log)
        for gpu, (task, process, log) in list(running.items()):
            if process.poll() is not None:
                log.close()
                status = "ok" if process.returncode == 0 else f"failed ({process.returncode}), see {log.name}"
                print(f"{task}: {status}", flush=True)
                del running[gpu]
        if running:
            time.sleep(5)
    width = max([5, *map(len, scenes)])
    print(f"\n{'task':<{width}} {'robot moved':>12} {'worst object':>28} {'moved':>7}  success at start")
    for task in scenes:
        path = out / f"{task}.json"
        if not path.exists():
            print(f"{task:<{width}} {'build failed':>12}")
            continue
        r = json.loads(path.read_text())
        print(
            f"{task:<{width}} {r['robot_moved_m']:>11.3f}m {str(r['worst_object']):>28}"
            f" {r['worst_object_moved_m']:>6.3f}m  {r['success_at_start']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
