# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Run a typed Arena Experiment using the D01 native Newton runtime."""

import argparse
import json
import signal
from dataclasses import asdict
from pathlib import Path


def validate_experiment(experiment) -> None:
    """Reject configurations unsupported by the D01 foundation runtime before building any scene."""
    from isaaclab_arena.evaluation.arena_experiment_result import ArenaExperimentResult
    from isaaclab_arena.utils.physics_backend import PhysicsBackend
    from sharpa_d01.environment import D01EnvironmentCfg

    for run in experiment.runs.values():
        ArenaExperimentResult.assert_run_name_is_safe_path_component(run.name)
        if not isinstance(run.environment, D01EnvironmentCfg):
            raise ValueError("This entry point supports environment.type=sharpa_d01 only")
        builder = run.environment_builder
        if builder.presets not in (None, PhysicsBackend.NEWTON):
            raise ValueError("D01 supports only Newton + MuJoCo Warp")
        if builder.mimic:
            raise ValueError("D01 has no Mimic support")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment_config", type=Path, required=True)
    parser.add_argument(
        "--output_dir",
        type=Path,
        required=True,
        help="New or empty directory for Arena results",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--continue_on_error", action="store_true")
    parser.add_argument(
        "overrides",
        nargs="*",
        help="Arena Hydra overrides, e.g. runs.motion.rollout_limit.num_steps=100",
    )
    args = parser.parse_args(argv)
    if args.experiment_config.suffix.lower() not in (".yaml", ".yml") or not args.experiment_config.is_file():
        parser.error("experiment_config must be an existing typed Arena YAML")
    if args.output_dir.exists() and (not args.output_dir.is_dir() or any(args.output_dir.iterdir())):
        parser.error("output_dir must be new or empty; existing experiment results are never overwritten")

    from sharpa_d01.runtime import launch_runtime

    with launch_runtime(args.device):
        from isaaclab_arena.evaluation.arena_experiment_config_loader import load_arena_experiment_from_config_file
        from isaaclab_arena.evaluation.arena_experiment_result import (
            ArenaExperimentResult,
            build_arena_run_result_metadata,
        )
        from isaaclab_arena.evaluation.arena_run import RunStatus, build_runs_info_table
        from isaaclab_arena.evaluation.experiment_timings import aggregate_experiment_timings
        from isaaclab_arena.evaluation.run_execution import execute_experiment
        from isaaclab_arena.visualization.report import build_report
        from isaaclab_arena.visualization.report_data import RunExecutionReport
        from scene_builder.config import load_scene_config, scene_config_path
        from sharpa_d01.config import asset_path, load_robot_config, robot_config_path

        experiment = load_arena_experiment_from_config_file(
            args.experiment_config,
            device=args.device,
            overrides=args.overrides,
        )
        validate_experiment(experiment)
        if any(run.environment.enable_cameras for run in experiment.runs.values()):
            from isaaclab_ov.app import OvrtxLauncher

            # USD discovers schemas once, so register before any Run opens a stage.
            OvrtxLauncher()
        robot_configurations = {}
        scene_configurations = {}
        tactile_configurations = {}
        for name, run in experiment.runs.items():
            run.environment.robot_config = str(robot_config_path(run.environment.robot_config))
            robot_config = load_robot_config(run.environment.robot_config)
            run.environment.robot_usd = str(asset_path(run.environment.robot_usd, robot_config))
            robot_configurations[name] = asdict(robot_config)
            experiment_dir = args.experiment_config.resolve().parent
            if run.environment.scene_config and not Path(run.environment.scene_config).is_absolute():
                run.environment.scene_config = str(experiment_dir / run.environment.scene_config)
            run.environment.scene_config = str(scene_config_path(run.environment.scene_config))
            scene = load_scene_config(run.environment.scene_config)
            if run.rollout_limit.num_steps is None and (
                not run.environment.terminate_on_task_result or scene.task is None or "success" not in scene.task
            ):
                raise ValueError(
                    "D01 requires rollout_limit.num_steps when task success and timeout termination are disabled"
                )
            if scene.randomization.enabled:
                run.environment_builder.seed = scene.randomization.seed
                run.environment_builder.solve_relations = True
            scene_configurations[name] = asdict(scene)
            if run.environment.enable_tactile:
                from sharpa_d01.tactile.config import get_tactile_config_path, load_tactile_config

                run.environment.tactile_config = str(get_tactile_config_path(run.environment.tactile_config))
                tactile_configurations[name] = asdict(load_tactile_config(run.environment.tactile_config))
        args.output_dir.mkdir(parents=True, exist_ok=True)
        # Capture the effective configuration, including CLI overrides and the USD path.
        execution_metadata = {
            "experiment": asdict(experiment),
            "robot_configurations": robot_configurations,
            "scene_configurations": scene_configurations,
            "tactile_configurations": tactile_configurations,
            "runtime": "kitless",
            "physics": "newton_mujoco_warp",
        }
        (args.output_dir / "d01_execution.json").write_text(
            json.dumps(execution_metadata, indent=2, default=lambda value: value.value) + "\n"
        )

        # Let Arena close the recorder when the operator stops an agent run.
        def terminate(signum, _frame):
            raise SystemExit(128 + signum)

        handle_stop = any(run.environment_builder.export_partial_trajectories for run in experiment.runs.values())
        if handle_stop:
            previous = signal.signal(signal.SIGTERM, terminate)
        try:
            results = execute_experiment(
                experiment,
                output_dir=args.output_dir,
                continue_on_error=args.continue_on_error,
            )
        finally:
            if handle_stop:
                signal.signal(signal.SIGTERM, previous)
        print(build_runs_info_table(experiment.runs.values(), results))
        metadata = {}
        for result in results:
            metadata[result.run_name] = {
                **build_arena_run_result_metadata(experiment.runs[result.run_name]),
                "status": result.status.value,
            }
        ArenaExperimentResult(args.output_dir, metadata).write()
        aggregate_experiment_timings(
            args.output_dir,
            [r.run_name for r in results if r.status is RunStatus.COMPLETED],
        )
        build_report(
            args.output_dir,
            title="GrimoArena evaluation",
            run_executions=[
                RunExecutionReport(
                    r.run_name,
                    r.status.value,
                    0 if r.status is RunStatus.COMPLETED else 1,
                )
                for r in results
            ],
        )
        return 0 if all(r.status is RunStatus.COMPLETED for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
