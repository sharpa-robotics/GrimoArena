# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Run the whole-body demonstration, or the interactive joint panel, through the standard Arena experiment executor."""

import argparse
import json
import os
from datetime import datetime
from pathlib import Path

from sharpa_d01.config import PREVIEW_QUALITIES, add_physics_argument, interactive_physics_solver
from sharpa_d01.preview.task_overlay import WEB_PANEL_URL_ENV


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot_usd", help="Robot USD; overrides SHARPA_D01_USD and robot_config.json")
    parser.add_argument("--robot_config", help="Robot JSON; defaults to the package's robot_config.json")
    parser.add_argument(
        "--scene_config",
        help="Scene JSON; defaults to Grimo T01",
    )
    parser.add_argument("--viz", choices=("ovrtx", "none"), default="ovrtx")
    parser.add_argument("--num_envs", type=int, default=2)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument(
        "--hand_scale",
        type=float,
        default=1.0,
        help="Hand gesture amplitude in [0, 1]; 1 matches the reference",
    )
    add_physics_argument(
        parser,
        default_help=(
            "Single-world interactive previews default to CPU, multi-world previews to GPU. Explicit robot"
            " profiles keep their solver."
        ),
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--window_width", type=int, default=1920)
    parser.add_argument("--window_height", type=int, default=1080)
    parser.add_argument(
        "--preview",
        choices=("full", "third_person"),
        default="full",
        help=(
            "OVRTX window: interactive full scene, or a fixed third-person image rendered like the robot cameras"
            " from the scene's viewer eye and look-at point"
        ),
    )
    parser.add_argument(
        "--preview_fps", type=float, default=15.0, help="Maximum third-person refresh rate in wall-clock FPS"
    )
    parser.add_argument(
        "--preview_eye", type=float, nargs=3, help="Third-person eye in environment coordinates; overrides the scene"
    )
    parser.add_argument("--preview_lookat", type=float, nargs=3, help="Third-person look-at point; use with eye")
    parser.add_argument(
        "--enable_cameras",
        action="store_true",
        help="Enable D01 head_camera and wrist_camera",
    )
    parser.add_argument(
        "--enable_tactile",
        action="store_true",
        help="Collect tactile data; show panels when GUI is enabled",
    )
    parser.add_argument(
        "--tactile_config",
        default="",
        help="Tactile JSON; defaults to the package's tactile_config.json",
    )
    parser.add_argument("--camera_fps", type=float, default=30.0, help="Samples per simulation second")
    parser.add_argument("--camera_output_device", choices=("gpu", "cpu"), default="gpu")
    parser.add_argument("--control_processing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--control_command_guard",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable SDK catch-up, Hold and arm tracking-error protection (default: disabled)",
    )
    parser.add_argument("--control_backend", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument(
        "--joint_panel_port",
        type=int,
        help=(
            "Start at the teleoperation Home pose and follow joint targets from the joint panel HTTP server on this"
            " port instead of playing the demonstration motion"
        ),
    )
    parser.add_argument("--output_dir", type=Path)
    parser.add_argument("--render-quality", choices=PREVIEW_QUALITIES)
    parser.add_argument(
        "--realtime", action=argparse.BooleanOptionalAction, default=bool(os.environ.get(WEB_PANEL_URL_ENV))
    )
    args = parser.parse_args()
    if args.joint_panel_port is not None or args.preview == "third_person":
        if args.physics_solver is None and not args.robot_config:
            args.physics_solver = interactive_physics_solver(args.num_envs)
        if args.physics_solver == "mujoco_cpu":
            if args.num_envs != 1:
                parser.error("CPU physics requires one environment. Use --physics gpu for multiple environments.")
            args.control_backend = "cpu"
    from scene_builder.config import scene_config_path
    from sharpa_d01.config import asset_path, load_robot_config, robot_config_path
    from sharpa_d01.experiment_runner import main as run_experiment
    from sharpa_d01.tactile.config import get_tactile_config_path

    output = args.output_dir or Path("outputs/sharpa_d01") / datetime.now().strftime("demo-%Y%m%d-%H%M%S-%f")
    run, experiment = ("motion", "whole_body") if args.joint_panel_port is None else ("joint_panel", "joint_panel")
    config = Path(__file__).resolve().with_name("experiments") / f"{experiment}.yaml"
    command = [
        "--experiment_config",
        str(config),
        "--output_dir",
        str(output),
        "--device",
        args.device,
    ]
    robot_usd = asset_path(args.robot_usd, load_robot_config(args.robot_config))
    tactile_config = str(get_tactile_config_path(args.tactile_config))
    command.extend([
        f"runs.{run}.environment.robot_usd={json.dumps(str(robot_usd))}",
        f"runs.{run}.environment.robot_config={json.dumps(str(robot_config_path(args.robot_config)))}",
        f"runs.{run}.environment.scene_config={json.dumps(str(scene_config_path(args.scene_config)))}",
        f"runs.{run}.environment.render.backend={args.viz}",
        f"runs.{run}.environment.enable_cameras={str(args.enable_cameras).lower()}",
        f"runs.{run}.environment.enable_tactile={str(args.enable_tactile).lower()}",
        f"runs.{run}.environment.tactile_config={json.dumps(tactile_config)}",
        f"runs.{run}.environment.camera_fps={args.camera_fps}",
        f"runs.{run}.environment.camera_output_device={args.camera_output_device}",
        f"runs.{run}.environment.control_processing={str(args.control_processing).lower()}",
        f"runs.{run}.environment.control_command_guard={str(args.control_command_guard).lower()}",
        f"runs.{run}.environment.control_backend={args.control_backend}",
        f"runs.{run}.environment.render.width={args.window_width}",
        f"runs.{run}.environment.render.height={args.window_height}",
        f"runs.{run}.environment.render.preview={args.preview}",
        f"runs.{run}.environment.render.preview_fps={args.preview_fps}",
        f"runs.{run}.environment_builder.num_envs={args.num_envs}",
        f"runs.{run}.rollout_limit.num_steps={args.steps}",
    ])
    if args.physics_solver:
        command.append(f"runs.{run}.environment.physics_solver={args.physics_solver}")
    if args.joint_panel_port is None:
        command.append(f"runs.motion.policy.hand_scale={args.hand_scale}")
    else:
        command.append(f"runs.joint_panel.policy.port={args.joint_panel_port}")
        if (
            (args.realtime or args.render_quality or os.environ.get(WEB_PANEL_URL_ENV))
            and args.num_envs == 1
            and args.viz == "ovrtx"
            and args.preview == "third_person"
            and args.device.startswith("cuda")
            and not args.enable_cameras
            and not args.enable_tactile
        ):
            command.append(f"runs.joint_panel.environment.render.realtime_preview={str(args.realtime).lower()}")
            command.append(f"runs.joint_panel.environment.render.preview_quality={args.render_quality or 'full'}")
    if args.preview_eye is not None:
        command.extend([
            f"runs.{run}.environment.render.preview_eye={json.dumps(args.preview_eye)}",
            f"runs.{run}.environment.render.preview_lookat={json.dumps(args.preview_lookat)}",
        ])
    return run_experiment(command)


if __name__ == "__main__":
    raise SystemExit(main())
