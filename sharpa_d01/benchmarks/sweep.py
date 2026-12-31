# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Run each requested environment count in a fresh process; stop at the first failure."""

import argparse
import csv
import datetime
import json
import sys
from pathlib import Path

from sharpa_d01.benchmarks.diagnostics import run_benchmark_process


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--viz", choices=("none", "ovrtx"), default="none")
    parser.add_argument("--enable_cameras", action="store_true")
    parser.add_argument("--camera_fps", type=float, default=30.0)
    parser.add_argument("--camera_output_device", choices=("gpu", "cpu"), default="gpu")
    parser.add_argument("--robot_usd")
    parser.add_argument("--robot_config", help="Robot JSON shared by every environment count")
    parser.add_argument("--scene_config", help="Scene JSON shared by every environment count")
    parser.add_argument("--window_width", type=int, default=1920)
    parser.add_argument("--window_height", type=int, default=1080)
    parser.add_argument("--counts", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64])
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--warmup", type=int, default=200)
    parser.add_argument("--stagger", action="store_true")
    parser.add_argument("--hand_scale", type=float, default=0.5)
    parser.add_argument("--timeout", type=float, default=1800)
    parser.add_argument("--output_dir", type=Path)
    args = parser.parse_args()
    from scene_builder.config import scene_config_path
    from sharpa_d01.config import asset_path, load_robot_config, robot_config_path

    if any(n < 1 for n in args.counts) or args.steps < 1 or args.warmup < 0 or args.timeout <= 0:
        parser.error("counts, steps, timeout must be positive; warmup must be nonnegative")
    if args.window_width < 1 or args.window_height < 1:
        parser.error("window dimensions must be positive")
    if args.enable_cameras and args.viz != "none":
        parser.error("Camera benchmark requires --viz none")
    directory = args.output_dir or Path("outputs/sharpa_d01") / datetime.datetime.now().strftime(
        "sweep-%Y%m%d-%H%M%S-%f"
    )
    if directory.exists() and (not directory.is_dir() or any(directory.iterdir())):
        parser.error("output_dir must be new or empty")
    directory.mkdir(parents=True, exist_ok=True)
    rows = []
    for index, count in enumerate(args.counts):
        result_path = directory / f"{index:02d}-{count}-envs.json"
        command = [sys.executable, "-m", "sharpa_d01.benchmarks.run"]
        options = {
            "viz": args.viz,
            "camera_fps": args.camera_fps,
            "camera_output_device": args.camera_output_device,
            "window_width": args.window_width,
            "window_height": args.window_height,
            "num_envs": count,
            "robot_usd": asset_path(args.robot_usd, load_robot_config(args.robot_config)),
            "robot_config": robot_config_path(args.robot_config),
            "scene_config": scene_config_path(args.scene_config),
            "hand_scale": args.hand_scale,
            "steps": args.steps,
            "warmup": args.warmup,
            "output": result_path.resolve(),
        }
        for name, value in options.items():
            command.extend([f"--{name}", str(value)])
        if args.enable_cameras:
            command.append("--enable_cameras")
        if args.stagger:
            command.append("--stagger")
        print(f"Running viz={args.viz} N={count}; log: {result_path.with_suffix('.log')}", flush=True)
        code, timed_out = run_benchmark_process(command, result_path.with_suffix(".log"), args.timeout)
        result = json.loads(result_path.read_text()) if result_path.exists() else {}
        status = "timeout" if timed_out else result.get("status", "failed")
        if code != 0 and status == "ok":
            status = "process_failed"
        row = {"num_envs": count, "status": status, "exit_code": code}
        for key in (
            "runtime",
            "render_backend",
            "render_width",
            "render_height",
            "render_interval",
            "timed_render_calls",
            "render_calls_per_second",
            "robot_usd",
            "batch_steps_per_second",
            "env_steps_per_second",
            "single_env_real_time_factor",
            "sampled_process_vram_peak_mib",
            "camera_fps_requested",
            "camera_fps_per_env_per_camera",
            "camera_images_per_second",
            "camera_capture_p95_ms",
            "control_step_p95_ms",
            "camera_output_device",
            "meets_realtime",
        ):
            row[key] = result.get(key)
        rows.append(row)
        with (directory / "summary.csv").open("w", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        valid_counts = [row["num_envs"] for row in rows if row["status"] == "ok"]
        realtime_counts = [row["num_envs"] for row in rows if row["status"] == "ok" and row["meets_realtime"]]
        summary = {
            "requested_counts": args.counts,
            "tested_counts": [row["num_envs"] for row in rows],
            "max_validated_num_envs": max(valid_counts, default=None),
            "max_realtime_num_envs": max(realtime_counts, default=None),
            "enable_cameras": args.enable_cameras,
            "camera_fps": args.camera_fps if args.enable_cameras else None,
            "camera_output_device": args.camera_output_device if args.enable_cameras else None,
            "results": rows,
        }
        (directory / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        if code != 0 or status != "ok":
            print(f"Stopped at N={count}: {status}; inspect the log and physical-health result.")
            break
    print(f"Summary: {directory / 'summary.csv'}")
    if any(row["status"] != "ok" for row in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
