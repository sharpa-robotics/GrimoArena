# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Run D01 motion and measure throughput or synchronized latency plus physical health."""

import argparse
import json
import time
from contextlib import ExitStack
from pathlib import Path


def parse_args():
    """Read and validate the benchmark workload before initializing the runtime."""
    from scene_builder.config import scene_config_path
    from sharpa_d01.config import asset_path, load_robot_config, robot_config_path

    # Lab's add_launcher_args imports KitLauncher and bootstraps the Isaac Sim wheel.
    # Keep this entry point's small CLI independent of that compatibility parser.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--viz", choices=("ovrtx", "none"), default="none")
    parser.add_argument("--enable_cameras", action="store_true")
    parser.add_argument("--camera_fps", type=float, default=30.0, help="Samples per simulation second")
    parser.add_argument("--camera_output_device", choices=("gpu", "cpu"), default="gpu")
    parser.add_argument(
        "--timing_mode",
        choices=("synchronized", "throughput"),
        default="synchronized",
        help="Synchronize each measured step/capture, or only the complete throughput interval",
    )
    parser.add_argument("--control_processing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--control_command_guard",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable SDK catch-up, Hold and arm tracking-error protection (default: disabled)",
    )
    parser.add_argument("--control_backend", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--num_envs", type=int, default=1)
    parser.add_argument("--env_spacing", type=float, default=10.0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--robot_usd", default=None)
    parser.add_argument("--robot_config", help="Robot JSON; defaults to the package's robot_config.json")
    parser.add_argument("--scene_config", help="Scene JSON; defaults to Grimo T01")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--warmup", type=int, default=200)
    parser.add_argument("--transition", type=float, default=4.0)
    parser.add_argument("--hold", type=float, default=2.0)
    parser.add_argument("--settle", type=float, default=2.0)
    parser.add_argument("--stagger", action="store_true")
    parser.add_argument("--hand_scale", type=float, default=0.5)
    parser.add_argument("--output", type=Path, default=Path("outputs/sharpa_d01/benchmark.json"))
    parser.add_argument("--check_reset", action="store_true", help="Verify partial-reset isolation after timing")
    parser.add_argument(
        "--trace", action="store_true", help="Print physical diagnostics; not for throughput comparisons"
    )
    parser.add_argument("--snapshots", type=Path, help="Capture OVRTX view at selected phases; not for benchmarking")
    parser.add_argument("--window_width", type=int, default=1920)
    parser.add_argument("--window_height", type=int, default=1080)
    args = parser.parse_args()
    if args.steps <= 0 or args.num_envs < 1 or args.warmup < 0:
        parser.error("steps and num_envs must be positive; warmup must be nonnegative")
    if args.check_reset and args.num_envs < 2:
        parser.error("--check_reset requires at least two environments")
    if args.window_width < 1 or args.window_height < 1:
        parser.error("window dimensions must be positive")
    if args.snapshots and args.viz != "ovrtx":
        parser.error("--snapshots requires --viz ovrtx")
    if args.enable_cameras and args.viz != "none":
        parser.error("Camera benchmark requires --viz none; use demo for camera previews")
    from sharpa_d01.camera.camera_stream import CameraSchedule

    robot_config = load_robot_config(args.robot_config)
    if args.enable_cameras:
        CameraSchedule(args.camera_fps, robot_config.physics.dt * robot_config.physics.decimation)
    args.robot_usd = str(asset_path(args.robot_usd, load_robot_config(args.robot_config)))
    args.robot_config = str(robot_config_path(args.robot_config))
    args.scene_config = str(scene_config_path(args.scene_config))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    return args


def camera_metrics(base, stream, args, captures_start, frames_start, step_seconds, elapsed):
    """Validate new frames and report throughput with optional synchronized latency samples."""
    import numpy as np

    from sharpa_d01.camera.camera_stream import CAMERA_NAMES

    stream.measure = False
    captures = stream.capture_count - captures_start
    expected = stream.schedule.slot(base.common_step_counter) - stream.schedule.slot(
        base.common_step_counter - args.steps
    )
    assert captures == expected, f"Camera schedule mismatch: {captures} != {expected}"
    assert captures > 0, "Measurement too short to capture a frame; increase --steps"
    for name in CAMERA_NAMES:
        delta = base.scene[name].frame.torch - frames_start[name]
        assert bool((delta == captures).all()), f"Stale or extra camera frames: {name}, {delta}"
    return {
        "camera_backend": "ovrtx",
        "camera_count_per_env": 4,
        "camera_fps_requested": args.camera_fps,
        "camera_output_device": args.camera_output_device,
        "camera_capture_batches": captures,
        "camera_sample_rate_sim_hz": captures / (args.steps * base.step_dt),
        "camera_fps_per_env_per_camera": captures / elapsed,
        "camera_images_per_second": captures * base.num_envs * 4 / elapsed,
        "camera_capture_mean_ms": (
            float(np.mean(stream.capture_seconds) * 1000) if args.timing_mode == "synchronized" else None
        ),
        "camera_capture_p95_ms": (
            float(np.percentile(stream.capture_seconds, 95) * 1000) if args.timing_mode == "synchronized" else None
        ),
        "control_step_p95_ms": (
            float(np.percentile(step_seconds, 95) * 1000) if args.timing_mode == "synchronized" else None
        ),
        "camera_shapes": {name: list(stream.frames[name].shape) for name in CAMERA_NAMES},
        "camera_frame_counts_verified": True,
        "meets_realtime": args.steps * base.step_dt / elapsed >= 1.0,
        "test_policy": "state_camera_mean_modulated_motion",
        "timing_mode": (
            "synchronized_control_steps_and_captures"
            if args.timing_mode == "synchronized"
            else "synchronized_interval_boundaries"
        ),
    }


def main():
    args = parse_args()
    from sharpa_d01.benchmarks.diagnostics import MemorySampler, json_finite
    from sharpa_d01.camera.camera_stream import CAMERA_NAMES
    from sharpa_d01.runtime import assert_no_kit, get_ovrtx_visualizer, launch_d01, read_ovrtx_frame

    sampler = MemorySampler()
    sampler.thread.start()
    launch_started = time.perf_counter()

    try:
        with launch_d01(args) as env, ExitStack() as resources:
            import torch

            from sharpa_d01.examples.policy import StateCameraPolicy, WholeBodyPolicy, WholeBodyPolicyCfg
            from sharpa_d01.robot.joints import MOTION_JOINTS

            base = env.unwrapped
            origins = base.scene.env_origins.cpu().numpy()
            center = (origins.min(axis=0) + origins.max(axis=0)) / 2
            span = float((origins.max(axis=0) - origins.min(axis=0)).max())
            distance = max(3.0, span + 2.0)
            base.sim.set_camera_view(
                center + (distance, -distance, max(2.2, distance * 0.65)),
                center + (0.0, 0.0, 0.85),
            )
            policy_type = StateCameraPolicy if args.enable_cameras else WholeBodyPolicy
            policy = policy_type(
                WholeBodyPolicyCfg(
                    transition=args.transition,
                    hold=args.hold,
                    settle=args.settle,
                    stagger=args.stagger,
                    hand_scale=args.hand_scale,
                )
            )
            resources.callback(policy.close)
            observation, _ = env.reset()
            stream = getattr(base, "d01_camera_stream", None)
            if args.enable_cameras:
                assert stream is not None, "Camera observations did not create the stream"
                assert not base.sim.visualizers, "Camera benchmark must not create any viewer"
                for name in CAMERA_NAMES:
                    rgb = observation["cameras"][name]
                    camera = base.scene[name]
                    assert tuple(rgb.shape) == (base.num_envs, *camera.image_shape, 3), f"Invalid RGB shape: {name}"
                    assert rgb.dtype == torch.uint8, f"Invalid RGB dtype: {name}"
                    assert bool((rgb.amax(dim=(1, 2, 3)) > rgb.amin(dim=(1, 2, 3))).all()), f"Uniform RGB: {name}"
            frame_shape = None
            if args.viz == "ovrtx":
                print(
                    "D01_OVRTX_INITIALIZING: preparing the first frame; initial shader compilation may take minutes",
                    flush=True,
                )
                base.sim.render()
                from imgui_bundle import imgui

                # Current imgui-bundle uses a setter; Lab's legacy attribute assignment
                # is ignored and otherwise leaves imgui.ini in the repository root.
                if imgui.get_current_context() is not None:
                    imgui.get_io().set_ini_filename(None)
                frame_shape = list(read_ovrtx_frame(base.sim).shape)
                if frame_shape != [args.window_height, args.window_width, 3]:
                    raise RuntimeError(f"OVRTX render resolution differs from request: {frame_shape}")
                print(f"D01_OVRTX_READY frame_shape={frame_shape} kit_loaded=False", flush=True)
            robot = base.scene["robot"]
            motion_ids, _ = robot.find_joints(MOTION_JOINTS, preserve_order=True)
            slider_ids, _ = robot.find_joints("chassis_slider_joint_.*")
            if robot.is_fixed_base:
                raise RuntimeError("Unexpected fixed base: this benchmark must use a floating root")

            def sync():
                if str(base.device).startswith("cuda"):
                    torch.cuda.synchronize(base.device)

            startup_s = time.perf_counter() - launch_started
            print(
                f"D01_READY num_envs={base.num_envs} joints={robot.num_joints} "
                f"step_dt={base.step_dt} floating_base=True",
                flush=True,
            )
            initial_root = robot.data.root_pos_w.torch.clone()
            finite = torch.ones((), dtype=torch.bool, device=base.device)
            min_upright = torch.ones((), device=base.device)
            min_root_z = torch.full((), float("inf"), device=base.device)
            max_drift = torch.zeros((), device=base.device)
            max_error = torch.zeros((), device=base.device)
            error_sum = torch.zeros((), device=base.device)
            health_count = 0
            per_joint_max_error = torch.zeros(len(MOTION_JOINTS), device=base.device)

            def step():
                nonlocal observation
                action = policy.get_action(env, observation)
                try:
                    observation, _, _, _, _ = env.step(action)
                except Exception:
                    if args.trace:
                        from collections import Counter

                        model = base.sim.backend_manager.backend.model
                        contacts = base.sim.backend_manager.backend.contacts
                        count = int(contacts.rigid_contact_count.numpy()[0])
                        shapes0 = contacts.rigid_contact_shape0.numpy()[:count]
                        shapes1 = contacts.rigid_contact_shape1.numpy()[:count]
                        bodies = model.shape_body.numpy()

                        def label(shape):
                            body = bodies[shape]
                            return model.body_label[body].rsplit("/", 1)[-1] if body >= 0 else "WORLD"

                        pairs = Counter(
                            tuple(sorted((label(a), label(b)))) for a, b in zip(shapes0, shapes1) if a >= 0 and b >= 0
                        )
                        print("D01_CONTACT_DIAGNOSTIC", count, pairs.most_common(12), flush=True)
                    raise
                if args.viz == "ovrtx":
                    get_ovrtx_visualizer(base.sim)
                return action

            def check(action):
                nonlocal finite, min_upright, min_root_z, max_drift, max_error, error_sum, health_count, per_joint_max_error
                q = robot.data.joint_pos.torch
                root = robot.data.root_pos_w.torch
                quat = robot.data.root_quat_w.torch  # Isaac Lab 3 uses xyzw
                finite &= torch.isfinite(q).all() & torch.isfinite(root).all() & torch.isfinite(quat).all()
                upright = 1 - 2 * (quat[:, 0] ** 2 + quat[:, 1] ** 2)
                min_upright = torch.minimum(min_upright, upright.min())
                min_root_z = torch.minimum(min_root_z, (root[:, 2] - base.scene.env_origins[:, 2]).min())
                max_drift = torch.maximum(
                    max_drift, torch.linalg.vector_norm(root[:, :2] - initial_root[:, :2], dim=1).max()
                )
                error = (q[:, motion_ids] - action[:, : len(MOTION_JOINTS)]).abs()
                max_error = torch.maximum(max_error, error.max())
                per_joint_max_error = torch.maximum(per_joint_max_error, error.amax(dim=0))
                error_sum += error.mean()
                health_count += 1
                if args.trace:
                    print(
                        f"D01_HEALTH t={float(base.episode_length_buf[0]) * base.step_dt:.2f} "
                        f"z={float(root[0, 2]):.4f} upright={float(upright.min()):.4f} "
                        f"drift={float(max_drift):.4f} max_error={float(error.max()):.4f} "
                        f"joint={MOTION_JOINTS[int(error.amax(dim=0).argmax())]} "
                        f"sliders={q[0, slider_ids].tolist()}",
                        flush=True,
                    )

            with torch.inference_mode():
                for i in range(args.warmup):
                    action = step()
                    if i % 50 == 0:
                        check(action)
                sync()
                render_start = base.sim.render_generation
                step_seconds = []
                if stream is not None:
                    stream.measure = args.timing_mode == "synchronized"
                    stream.capture_seconds.clear()
                    captures_start = stream.capture_count
                    frames_start = {name: base.scene[name].frame.torch.clone() for name in CAMERA_NAMES}
                sync()
                started = time.perf_counter()
                for i in range(args.steps):
                    step_started = time.perf_counter() if args.timing_mode == "synchronized" else None
                    action = step()
                    if stream is not None and args.timing_mode == "synchronized":
                        sync()
                        step_seconds.append(time.perf_counter() - step_started)
                    if i % 50 == 0 or i == args.steps - 1:
                        check(action)
                    if args.snapshots and i in (0, 200, 400, 600, 800):
                        from PIL import Image

                        args.snapshots.mkdir(parents=True, exist_ok=True)
                        Image.fromarray(read_ovrtx_frame(base.sim)).save(args.snapshots / f"step-{i:04d}.png")
                sync()
                elapsed = time.perf_counter() - started
                render_calls = base.sim.render_generation - render_start

            camera_result = (
                camera_metrics(base, stream, args, captures_start, frames_start, step_seconds, elapsed)
                if stream is not None
                else {}
            )

            health = {
                "finite": bool(finite.item()),
                "minimum_upright_cosine": float(min_upright.item()),
                "minimum_root_height_m": float(min_root_z.item()),
                "maximum_base_xy_drift_m": float(max_drift.item()),
                "maximum_joint_tracking_error_rad": float(max_error.item()),
                "mean_joint_tracking_error_rad": float(error_sum.item() / max(health_count, 1)),
                "sampling_interval_control_steps": 50,
                "per_joint_max_error_rad": dict(zip(MOTION_JOINTS, per_joint_max_error.tolist())),
            }
            health["passed"] = (
                health["finite"] and health["minimum_upright_cosine"] > 0.98 and health["minimum_root_height_m"] > -0.01
            )
            final_roots_local = (robot.data.root_pos_w.torch - base.scene.env_origins).tolist()
            reset_result = None
            if args.check_reset and base.num_envs > 1:
                root_before = robot.data.root_pos_w.torch.clone()
                joints_before = robot.data.joint_pos.torch.clone()
                base._reset_idx(torch.tensor([0], device=base.device))
                sync()
                reset_result = {
                    "other_env_root_unchanged": bool(
                        torch.allclose(robot.data.root_pos_w.torch[1:], root_before[1:], atol=1e-6)
                    ),
                    "other_env_joints_unchanged": bool(
                        torch.allclose(robot.data.joint_pos.torch[1:], joints_before[1:], atol=1e-6)
                    ),
                    "reset_env_clock_zero": int(base.episode_length_buf[0]) == 0,
                    "reset_env_root_restored": bool(
                        torch.allclose(
                            robot.data.root_pos_w.torch[0] - base.scene.env_origins[0],
                            initial_root[0] - base.scene.env_origins[0],
                            atol=1e-6,
                        )
                    ),
                    "reset_env_joints_restored": bool(
                        torch.allclose(robot.data.joint_pos.torch[0], robot.data.default_joint_pos.torch[0], atol=1e-6)
                    ),
                    "reset_env_velocity_zero": bool(
                        torch.allclose(
                            robot.data.root_vel_w.torch[0], torch.zeros_like(robot.data.root_vel_w.torch[0]), atol=1e-6
                        )
                        and torch.allclose(
                            robot.data.joint_vel.torch[0], torch.zeros_like(robot.data.joint_vel.torch[0]), atol=1e-6
                        )
                    ),
                }
                health["passed"] &= all(reset_result.values())
            assert_no_kit()
            if args.viz == "ovrtx":
                if list(read_ovrtx_frame(base.sim).shape) != frame_shape:
                    raise RuntimeError("OVRTX render resolution changed during measurement")
            if args.viz == "ovrtx" and render_calls != args.steps:
                raise RuntimeError(f"Expected one render call per control step, got {render_calls}/{args.steps}")
            solver = base.cfg.sim.physics.solver_cfg
            solver_ops = base.sim.backend_manager.backend.solver_ops

            result = {
                "status": "ok" if health["passed"] else "invalid_physics",
                "num_envs": base.num_envs,
                "steps": args.steps,
                "warmup_steps": args.warmup,
                "startup_seconds": startup_s,
                "rollout_seconds": elapsed,
                "batch_steps_per_second": args.steps / elapsed,
                "env_steps_per_second": base.num_envs * args.steps / elapsed,
                "single_env_real_time_factor": args.steps * base.step_dt / elapsed,
                "physics": "newton_mujoco_warp",
                "floating_base": True,
                "camera_count": 4 * base.num_envs if args.enable_cameras else 0,
                "control_processing": args.control_processing,
                "control_command_guard": args.control_command_guard,
                "timing_mode_requested": args.timing_mode,
                "control_backend": args.control_backend if args.control_processing else None,
                **camera_result,
                "runtime": "kitless",
                "kit_loaded": False,
                "render_backend": args.viz,
                "render_width": args.window_width if args.viz == "ovrtx" else None,
                "render_height": args.window_height if args.viz == "ovrtx" else None,
                "render_interval": base.cfg.sim.render_interval,
                "timed_render_calls": render_calls,
                "render_calls_per_second": render_calls / elapsed,
                "window_enabled": args.viz == "ovrtx",
                "viewer_frame_shape": frame_shape,
                "visualizers": ["newton_rtx"] if args.viz == "ovrtx" else [],
                "physics_dt": base.cfg.sim.dt,
                "num_substeps": base.cfg.sim.physics.num_substeps,
                "decimation": base.cfg.decimation,
                "collision_gap_m": base.cfg.sim.physics.default_shape_cfg.gap,
                "control_dt": base.step_dt,
                "solver_iterations": solver.iterations,
                "solver_line_search_iterations": solver.ls_iterations,
                "nconmax": solver.nconmax,
                "njmax": solver.njmax,
                "robot_usd": args.robot_usd,
                "robot_config": args.robot_config,
                "scene_config": args.scene_config,
                "mujoco_export_repairs": solver_ops.export_repairs,
                "model_shape_count": solver_ops.shape_count,
                "coacd_seed": None,
                "sampled_process_vram_peak_mib": sampler.peak(),
                "sampled_rollout_vram_peak_mib": sampler.peak(started),
                "vram_sampling_period_seconds": 0.5,
                "motion_cycle_covered_all_envs": (args.steps + args.warmup) * base.step_dt >= (
                    args.settle + (3 * args.transition + 2 * args.hold) * (2 - 1 / base.num_envs if args.stagger else 1)
                ),
                "motion": vars(policy.config),
                "health": health,
                "partial_reset": reset_result,
                "diagnostic_trace": args.trace,
                "viewport_snapshots": str(args.snapshots) if args.snapshots else None,
                "final_root_positions_local": final_roots_local,
            }
            result = json_finite(result)
            args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
            print(
                f"D01_RESULT status={result['status']} output={args.output} "
                f"env_steps_per_second={result['env_steps_per_second']:.2f}",
                flush=True,
            )
            if not health["passed"]:
                raise RuntimeError(f"Physical validation failed; do not use this as a capacity result: {args.output}")
    finally:
        sampler.stop_event.set()
        sampler.thread.join(timeout=4)


if __name__ == "__main__":
    main()
