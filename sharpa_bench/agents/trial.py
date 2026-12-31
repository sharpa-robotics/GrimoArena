# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Execute one development trial or one held-out Arena evaluation on the simulation host."""

import argparse
import base64
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

from projects.grimo.evaluation.grimo_eval import main as write_experiment
from sharpa_bench.agents.artifact import (
    AGENT_TRACKS,
    ENTRYPOINTS,
    STEREO_TRACKS,
    add_curobo_argument,
    check_curobo,
    curobo_environment,
    freeze,
    validate_track,
)


def development_limit_s(task: str) -> float:
    """Match the formal Grimo episode duration without using a held-out layout."""
    from projects.grimo.evaluation.eval_setting import load_setting

    return float(load_setting("grimo24_v1")["time_limits"][task]["limit_s"])


def development_scene(original, seed, folder):
    """Use an independent development layout while preserving the scene's relative assets."""
    from projects.grimo.evaluation.eval_setting import benchmark_scene

    if seed is None:
        # Standalone trials keep the original layout and scenery.
        from scene_builder.paths import scene_with_absolute_paths

        scene = scene_with_absolute_paths(json.loads(original.read_text()), original.parent)
    else:
        scene = benchmark_scene(original)
        scene["randomization"]["seed"] = seed
    scene["task"]["episode_length_s"] = development_limit_s(scene["task"]["id"])
    path = folder / "scene.json"
    path.write_text(json.dumps(scene))
    return path


def run_probe(command, receipt, timeout, **kwargs):
    """A short inspection program may finish without consuming an Arena episode."""
    deadline = time.monotonic() + timeout
    with subprocess.Popen(command, **kwargs) as runner:
        try:
            while runner.poll() is None:
                if receipt.exists():
                    report = json.loads(receipt.read_text())
                    logs = receipt.parent.parent / "logs"
                    logs.mkdir(exist_ok=True)
                    (logs / "program.stdout").write_text(report["stdout"])
                    if not report["ok"]:
                        report["program_error"] = report["error"]
                    report["terminated_by"] = ["program_completed" if report["ok"] else "program_error"]
                    return report
                if time.monotonic() >= deadline:
                    raise subprocess.TimeoutExpired(command, timeout)
                time.sleep(0.1)
            if runner.returncode:
                raise subprocess.CalledProcessError(runner.returncode, command)
        finally:
            if runner.poll() is None:
                runner.terminate()
                try:
                    runner.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    runner.kill()


def policy_environment(args, folder):
    probe = getattr(args, "aspire_probe", False)
    if probe and (
        args.method != "aspire" or args.artifact or args.observe or not folder.parent.name.startswith("probe_")
    ):
        raise ValueError("Probe feedback is restricted to ASPIRE development probes")
    env = os.environ.copy()
    env.pop("ARENA_ASPIRE_PROBE", None)
    receipt = None
    if probe:
        receipt = folder / "source/program-result.json"
        receipt.parent.mkdir()
        env["ARENA_ASPIRE_PROBE"] = str(receipt)
    return env, receipt


def run(args, source=None):
    method = args.method
    validate_track(method, args.track)
    folder = args.out.resolve()
    folder.mkdir(parents=True, exist_ok=False)
    if args.artifact:
        artifact = args.artifact.resolve(strict=True)
        manifest = json.loads((artifact / "artifact.json").read_text())
        check_curobo(manifest, args.track in STEREO_TRACKS and bool(os.getenv("ARENA_CUROBO_HOME")))
        if (manifest["method"], manifest["track"], manifest["task"]) != (method, args.track, args.task):
            raise ValueError("Frozen artifact does not match this evaluation")
    elif not args.observe:
        candidate = folder / ENTRYPOINTS[method]
        candidate.write_text(source)
        artifact = folder / "artifact"
        try:
            manifest = freeze(candidate, artifact, method, args.track, args.task)
        except SyntaxError as exc:
            return {"program_error": str(exc), "directory": str(folder)}
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    config = folder / "experiment.yaml"
    experiment_args = [
        "--tasks",
        args.task,
        "--track",
        args.track,
        "--out",
        str(config),
        "--port",
        str(port),
        "--num_envs",
        "1",
        "--num_episodes",
        "1",
        "--video_dir",
        str(folder / "media"),
    ]
    if args.artifact:
        experiment_args.extend(["--setting", "grimo24_v1", "--conditions", "A", "--layouts", "1"])
    if args.robot_config:
        experiment_args.extend(["--robot_config", str(args.robot_config)])
    # grimo_eval emits regular informational messages; reserve stdout for the JSON reply.
    from contextlib import redirect_stdout

    with redirect_stdout(sys.stderr):
        write_experiment(experiment_args)
    import yaml

    experiment = yaml.safe_load(config.read_text())
    for run in experiment["runs"].values():
        run["environment_builder"].update(record_trajectories=True, export_partial_trajectories=True)
        if not args.artifact:
            env = run["environment"]
            scene = development_scene(Path(env["scene_config"]), getattr(args, "seed", None), folder)
            env["scene_config"] = str(scene)
        if args.observe:
            run["rollout_limit"] = {"num_steps": 1}
    config.write_text(yaml.safe_dump(experiment, sort_keys=False))
    if args.observe:
        server_args = ["sharpa_bench.agents.observe", "--out", folder]
    else:
        server_args = [
            f"sharpa_policy_zoo.{method}.policy_model",
            "--artifact",
            artifact,
            "--upstream",
            args.upstream,
        ]
    env, probe_receipt = policy_environment(args, folder)
    with (
        (folder / "policy.log").open("w") as policy_log,
        (folder / "arena.log").open("w") as arena_log,
    ):
        server = subprocess.Popen(
            [args.method_python, "-m", *server_args, "--port", str(port)],
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=policy_log,
            stderr=subprocess.STDOUT,
        )
        try:
            from websockets.sync.client import connect

            deadline = time.monotonic() + 90
            while True:
                if server.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError(f"Policy server failed to start; see {policy_log.name}")
                try:
                    with connect(f"ws://127.0.0.1:{port}", open_timeout=2):
                        break
                except OSError:
                    time.sleep(0.3)
            command = [
                sys.executable,
                "-m",
                "sharpa_d01.experiment_runner",
                "--experiment_config",
                config,
                "--output_dir",
                folder / "results",
            ]
            if probe_receipt is not None:
                report = run_probe(
                    command,
                    probe_receipt,
                    args.timeout,
                    stdout=arena_log,
                    stderr=subprocess.STDOUT,
                )
                if report is not None:
                    return report
            else:
                subprocess.run(
                    command,
                    check=True,
                    timeout=args.timeout,
                    stdout=arena_log,
                    stderr=subprocess.STDOUT,
                )
        except subprocess.CalledProcessError:
            diagnostic = (folder / "policy.log").read_text(errors="replace")
            if not args.artifact and not args.observe and "get_action failed:" in diagnostic:
                return {"program_error": diagnostic[-4000:], "directory": str(folder)}
            raise
        finally:
            server.terminate()
            try:
                server.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()
    if args.observe:
        obs = json.loads((folder / "observation.json").read_text())
        obs["poster"] = base64.b64encode((folder / "head.jpg").read_bytes()).decode()
        return obs
    episodes = []
    for path in sorted((folder / "results").rglob("episode_results_rebuild*.jsonl")):
        if "report" not in path.relative_to(folder / "results").parts:
            episodes.extend(json.loads(line) for line in path.read_text().splitlines() if line.strip())
    if len(episodes) != 1 or type(episodes[0].get("success")) is not bool:
        raise RuntimeError(f"Expected one scored Arena episode; inspect {folder}/results")
    summary = dict(
        method=method,
        task=args.task,
        track=args.track,
        artifact=str(artifact),
        sha256=manifest["sha256"],
        success=episodes[0]["success"],
        steps=episodes[0].get("episode_length"),
        arena_returncode=0,
        terminated_by=episodes[0].get("terminated_by"),
        directory=str(folder),
    )
    if args.artifact:
        from projects.grimo.evaluation.grimo_report import main as write_report

        report = folder / "report"
        with redirect_stdout(sys.stderr):
            write_report([
                "--runs",
                str(folder / "experiment_runs.json"),
                "--results",
                str(folder / "results"),
                "--out",
                str(report),
            ])
        (row,) = json.loads((report / "episodes.json").read_text())
        if row["outcome"] == "invalid" or (row["outcome"] == "success") != summary["success"]:
            raise RuntimeError(f"Inconsistent Arena evaluation verdict: {row}")
        summary.update(outcome=row["outcome"], condition=row["condition"], layout=row["layout"], seed=row["seed"])
    receipt = folder / "trial.json"
    pending = receipt.with_suffix(".tmp")
    pending.write_text(json.dumps(summary, indent=2) + "\n")
    pending.replace(receipt)
    if not args.artifact:
        # Give the research agent only visible camera evidence and the binary development outcome.
        poster = next((folder / "media").rglob("*.jpg"), None)
        if poster:
            summary["poster"] = base64.b64encode(poster.read_bytes()).decode()
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", required=True, choices=ENTRYPOINTS)
    parser.add_argument("--method-python", required=True)
    parser.add_argument("--upstream", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--track", choices=AGENT_TRACKS, default="mobile")
    parser.add_argument("--task", required=True)
    parser.add_argument("--robot-config", type=Path)
    parser.add_argument("--observe", action="store_true", help="Capture the initial development view")
    parser.add_argument("--timeout", type=int, default=3600)
    parser.add_argument(
        "--artifact",
        type=Path,
        help="Evaluate this frozen program on the held-out layout",
    )
    add_curobo_argument(parser)
    args = parser.parse_args()
    with curobo_environment(args.track, args.enable_curobo):
        print(json.dumps(run(args, None if args.artifact or args.observe else sys.stdin.read())))
