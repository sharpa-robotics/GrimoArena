# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Evaluate a frozen program with the complete Arena setting, checkpointing each run."""

import fcntl
import hashlib
import json
import os
import socket
import subprocess
import sys
import time
import yaml
from contextlib import contextmanager, redirect_stdout
from pathlib import Path

from websockets.sync.client import connect

from projects.grimo.evaluation.grimo_report import load_episodes
from projects.grimo.evaluation.grimo_report import main as report
from sharpa_bench.agents.artifact import (
    ENTRYPOINTS,
    UPSTREAM_REVISIONS,
    add_curobo_argument,
    check_curobo,
    curobo_environment,
    validate_track,
)
from sharpa_bench.agents.evaluation_plan import agent_experiment, evaluation_scope


@contextmanager
def run_lock(directory):
    """Claim a run ID; a shared lock on the version directory keeps out whoever locks the whole version."""
    with (directory.parent / ".active.lock").open("a") as version_lock:
        fcntl.flock(version_lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        claim = directory.parent / f".{directory.name}.claim"
        try:
            claim.mkdir()
        except FileExistsError as exc:
            raise BlockingIOError(f"Run already claimed: {claim}") from exc
        owner = claim / "owner.json"
        try:
            owner.write_text(
                json.dumps({"hostname": socket.gethostname(), "pid": os.getpid(), "started_at": time.time()})
            )
            yield
        finally:
            owner.unlink(missing_ok=True)
            claim.rmdir()


def save(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(path)


def evaluate(spec, selection):
    if selection.get("status") == "blocked":
        # The coordinator also checks the development digest on return.
        return {
            "status": "blocked",
            "episodes": 0,
            **({"sha256": selection["sha256"]} if "sha256" in selection else {}),
        }
    root = Path(spec["root"]) / "evaluation"
    root.mkdir(exist_ok=True)
    artifact = Path(selection["artifact"])
    digest = hashlib.sha256((artifact / ENTRYPOINTS[spec["method"]]).read_bytes()).hexdigest()
    manifest = json.loads((artifact / "artifact.json").read_text())
    check_curobo(manifest, spec.get("curobo", False))
    if (digest, spec["track"], spec["task"], spec["method"]) != (
        selection["sha256"],
        manifest["track"],
        manifest["task"],
        manifest["method"],
    ) or digest != manifest["sha256"]:
        raise ValueError("Frozen artifact identity mismatch")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    conditions, count = evaluation_scope(spec.get("conditions"), spec.get("layouts"), spec.get("num_envs", 5))
    if "conditions" not in spec and (root / "runs.json").exists():
        # Keep the held-out scope of a campaign that did not record its conditions.
        prior_runs = json.loads((root / "runs.json").read_text())["runs"]
        conditions = sorted({r["condition"] for r in prior_runs.values()})
    hdr = Path(spec["hdr_dir"]) if spec.get("hdr_dir") else None
    floors = Path(spec["floor_dir"]) if spec.get("floor_dir") else None
    if "C" in conditions and hdr and floors is None:
        floors = hdr.parent / "floors"
    dynamic = spec.get("dynamic_latency", False)
    experiment, record = agent_experiment(
        conditions=conditions,
        layouts=count,
        num_envs=spec.get("num_envs", 5),
        hdr_dir=hdr,
        scene_dir=root / "scenes",
        track=spec["track"],
        tasks=[spec["task"]],
        host="127.0.0.1",
        port=port,
        video_dir=str(root / "media"),
        robot_config=spec["robot_config"] or "",
        floor_dir=floors,
        dynamic_latency=dynamic,
    )
    record["dynamic_latency"] = dynamic
    for run in experiment["runs"].values():
        if dynamic:
            run["policy"]["dynamic_latency"] = True
        run["environment_builder"].update(record_trajectories=True, export_partial_trajectories=True)
    save(root / "runs.json", record)
    paths = []
    with (root / "policy.log").open("a") as log:
        server = subprocess.Popen(
            [
                spec["method_python"],
                "-m",
                f"sharpa_policy_zoo.{spec['method']}.policy_model",
                "--upstream",
                spec["upstream"],
                "--artifact",
                str(artifact),
                "--port",
                str(port),
                # A program that stops early scores as it left the scene instead of ending the evaluation.
                "--hold_after_stop",
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            for _ in range(90):
                if server.poll() is not None:
                    raise RuntimeError("Policy server failed")
                try:
                    with connect(f"ws://127.0.0.1:{port}", open_timeout=2):
                        break
                except OSError:
                    time.sleep(1)
            else:
                raise TimeoutError("Policy server unavailable")
            for name, config in experiment["runs"].items():
                run = root / name
                run.mkdir(exist_ok=True)
                receipt = run / "complete.json"
                unit_record = {**record, "runs": {name: record["runs"][name]}}
                limit_s = record["runs"][name]["episode_length_s"]
                if receipt.exists():
                    prior = json.loads(receipt.read_text())
                    if prior.get("dynamic_latency", False) != dynamic:
                        raise ValueError("Resume latency mode mismatch")
                    # Receipts without a limit come from runs under the setting's own time limits.
                    setting_limit_s = record["setting"]["time_limits"][spec["task"]]["limit_s"]
                    if prior.get("episode_length_s", setting_limit_s) != limit_s:
                        raise ValueError("Resume time limit mismatch. Evaluate again in a new directory")
                    if prior["sha256"] != digest:
                        raise ValueError("Resume digest mismatch")
                    paths.append(Path(prior["results"]))
                    continue
                attempt = run / f"attempt-{time.time_ns()}"
                attempt.mkdir()
                conf = attempt / "experiment.yaml"
                conf.write_text(yaml.safe_dump({"runs": {name: config}}, sort_keys=False))
                results = attempt / "results"
                with (attempt / "arena.log").open("w") as stream:
                    subprocess.run(
                        [
                            sys.executable,
                            "-u",
                            "-m",
                            "sharpa_d01.experiment_runner",
                            "--experiment_config",
                            str(conf),
                            "--output_dir",
                            str(results),
                        ],
                        check=True,
                        stdout=stream,
                        stderr=subprocess.STDOUT,
                    )
                rows = load_episodes(unit_record, [results], 30)
                if len(rows) != len(record["runs"][name]["layouts"]) or any(
                    row["outcome"] == "invalid" for row in rows
                ):
                    raise RuntimeError(f"Incomplete Arena run {name}")
                with (attempt / "arena.log").open() as stream:
                    if not any(f"Connected to {spec['method']} {digest}" in line for line in stream):
                        raise RuntimeError(f"Missing Arena handshake for {name}")
                save(
                    receipt,
                    dict(
                        sha256=digest,
                        results=str(results),
                        episodes=len(rows),
                        dynamic_latency=dynamic,
                        episode_length_s=limit_s,
                    ),
                )
                paths.append(results)
        finally:
            server.terminate()
            server.wait(timeout=30)
    with redirect_stdout(sys.stderr):
        report(["--runs", str(root / "runs.json"), "--results", *map(str, paths), "--out", str(root / "report")])
    rows = json.loads((root / "report/episodes.json").read_text())
    if (
        {(r["condition"], r["layout"]) for r in rows} != {(c, i) for c in conditions for i in range(count)}
        or len(rows) != len(conditions) * count
        or any(r["outcome"] == "invalid" for r in rows)
    ):
        raise RuntimeError("Requested evaluation coverage mismatch")
    result = dict(
        status="complete",
        conditions=conditions,
        layouts=count,
        num_envs=record["num_envs"],
        diagnostic=count != record["setting"]["layouts"],
        episodes=len(rows),
        successes=sum(r["outcome"] == "success" for r in rows),
        sha256=digest,
        report=str(root / "report"),
    )
    save(root / "trial.json", result)
    return result


def evaluate_artifact(args):
    """Score a portable program without loading a campaign, model client or remote credentials."""
    artifact = args.artifact.resolve(strict=True)
    manifest = json.loads((artifact / "artifact.json").read_text())
    method = manifest["method"]
    if (
        manifest["schema"] != "sharpa.agent.v1"
        or method not in ENTRYPOINTS
        or manifest["upstream_revision"] != UPSTREAM_REVISIONS[method]
    ):
        raise ValueError("Unsupported agent artifact")
    validate_track(method, manifest["track"])
    digest = hashlib.sha256((artifact / ENTRYPOINTS[method]).read_bytes()).hexdigest()
    if digest != manifest["sha256"] or (args.sha256 is not None and digest != args.sha256):
        raise ValueError("Frozen artifact identity mismatch")
    check_curobo(manifest, args.enable_curobo)
    project = args.env_dir.resolve(strict=True)
    root = args.out.resolve()
    conditions, count = evaluation_scope(args.conditions, args.layouts, args.num_envs)
    if "C" in conditions and (not args.hdr_dir or not args.floor_dir):
        raise ValueError("Condition C requires --hdr-dir and --floor-dir")
    spec = dict(
        conditions=",".join(conditions),
        layouts=count,
        num_envs=args.num_envs,
        root=str(root),
        task=manifest["task"],
        track=manifest["track"],
        method=method,
        method_python=str(project / ".venv/bin/python"),
        upstream=str(project / ".upstream" / method),
        hdr_dir=str(args.hdr_dir.resolve(strict=True)) if args.hdr_dir else None,
        floor_dir=str(args.floor_dir.resolve(strict=True)) if args.floor_dir else None,
        robot_config=str(args.robot_config.resolve(strict=True)) if args.robot_config else "",
    )
    if args.dynamic_latency:
        spec["dynamic_latency"] = True
    selection = dict(artifact=str(artifact), sha256=digest)
    root.parent.mkdir(parents=True, exist_ok=True)
    with curobo_environment(spec["track"], args.enable_curobo), run_lock(root):
        identity = root / "evaluation_input.json"
        inputs = dict(spec=spec, selection=selection, curobo=args.enable_curobo)
        if args.resume:
            previous = json.loads(identity.read_text())
            if "conditions" not in previous["spec"]:
                previous["spec"].update(conditions="A,B,C", layouts=50, num_envs=5)
                if args.conditions is None:
                    spec["conditions"] = previous["spec"]["conditions"]
            if previous != inputs:
                raise ValueError("Resume requires the same artifact and evaluation configuration")
        else:
            root.mkdir()
            save(identity, inputs)
        outcome = evaluate(dict(spec, curobo=args.enable_curobo), selection)
        save(root / "outcome.json", outcome)
        print(json.dumps(outcome))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Resume scoring an existing versioned run from its saved selection")
    parser.add_argument("run", type=Path)
    add_curobo_argument(parser)
    args = parser.parse_args()
    directory = args.run.resolve(strict=True)
    with run_lock(directory):
        spec = json.loads((directory / "campaign.json").read_text())
        selection = json.loads((directory / "selection.json").read_text())
        if Path(spec["root"]) != directory or not spec.get("version"):
            raise ValueError("Run identity mismatch")
        if selection.get("status") == "blocked":
            parser.exit(message="ASPIRE blocked the handoff; no test to resume.\n")
        if spec.get("curobo", False) != args.enable_curobo:
            raise ValueError("--enable-curobo must match the original campaign")
        with curobo_environment(spec["track"], args.enable_curobo):
            save(directory / "outcome.json", evaluate(spec, selection))
