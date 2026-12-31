# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Write the metadata of a stored evaluation (sharpa.eval.v1) and register it in the evaluation index when complete.

    python -m projects.grimo.evaluation.eval_store start --eval_dir <evals>/<policy>/<run_id>/<setting>_step<N>_<variant> \
        --policy pi0 --run_id <run_id> --step 38324 --checkpoint <ckpt dir> --variant h50 \
        --policy_args '{"exec_horizon": 50}' --track mobile --setting grimo24_v1
    python -m projects.grimo.evaluation.eval_store finish --eval_dir <...>

An evaluation directory holds ``eval.json``, the ``episodes.json``, ``summary.json`` and ``report.md`` written by
projects.grimo.evaluation.grimo_report, per-episode videos and posters under ``media/<task>/<condition>/<layout>.mp4`` and
``.jpg``, and the run configuration, raw results and logs under ``raw/``. ``finish`` adds each episode's video and
poster paths to ``episodes.json``; once no episode is invalid it marks the evaluation complete and appends it to
``<evals>/index.jsonl``, beside the policy directories.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import socket
import subprocess
from pathlib import Path

from projects.grimo.evaluation.eval_setting import load_setting, setting_path

SCHEMA = "sharpa.eval.v1"
REPO = Path(__file__).resolve().parents[3]
SCENES = REPO / "projects" / "grimo" / "scenes"
VIDEO = {"camera": "head", "size": [320, 240], "fps": 15, "codec": "h264", "crf": 28}
"""Video format of the evaluation videos, as BenchRemotePolicy records them by default."""


HASHED_SETTINGS_DIR = "sharpa_bench/eval_settings"
HASHED_SCENES_DIR = "sharpa_d01/scenes/grimo"
"""Directory names hashed into the fingerprint instead of the real ones. Kept constant so that it does not change."""
HASHED_CONTENT = (
    (b"../../../sharpa_d01/assets/", b"../../assets/"),
    (b"projects.grimo.evaluation.camouflage_colors", b"sharpa_bench.camouflage_colors"),
)
"""Path in a file and the constant path hashed in its place, so that the fingerprint does not change."""


def setting_fingerprint(setting: str) -> str:
    """Return the first 16 hex digits of the sha256 of a setting's YAML and every Grimo task scene.

    Evaluations are comparable only when their fingerprints match: the scenes hold the success conditions and the
    setting holds the layouts, seeds, conditions and time limits.
    """
    digest = hashlib.sha256()
    paths = [(HASHED_SETTINGS_DIR, setting_path(setting))]
    paths += [(HASHED_SCENES_DIR, path) for path in sorted(SCENES.glob("T[0-9][0-9]_*.json"))]
    for hashed_dir, path in paths:
        content = path.read_bytes()
        for current, hashed in HASHED_CONTENT:
            content = content.replace(current, hashed)
        digest.update(f"{hashed_dir}/{path.name}".encode())
        digest.update(content)
    return digest.hexdigest()[:16]


def arena_version() -> dict:
    """Return the Arena commit and whether tracked files differ from it."""
    commit = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
    status = subprocess.run(
        ["git", "-C", str(REPO), "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True
    )
    return {"commit": commit.stdout.strip(), "dirty": bool(status.stdout.strip())}


def all_tasks() -> list[str]:
    """Return the ID of every Grimo task, in order."""
    return sorted(path.name[:3] for path in SCENES.glob("T[0-9][0-9]_*.json"))


def scope_suffix(setting: str, tasks: list[str], conditions: list[str], layouts: int | None) -> str:
    """Return the directory suffix of an evaluation of only a part of a setting, such as ``_T01-T21_A_layouts5``.

    It is empty for the full setting. An empty list or None selects all.
    """
    loaded = load_setting(setting)
    suffix = ""
    if tasks and set(tasks) != set(all_tasks()):
        suffix += "_" + "-".join(sorted(set(tasks)))
    if conditions and set(conditions) != set(loaded["conditions"]):
        suffix += "_" + "-".join(sorted(set(conditions)))
    if layouts is not None and layouts != loaded["layouts"]:
        suffix += f"_layouts{layouts}"
    return suffix


def _now() -> str:
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def start(
    eval_dir: Path,
    policy: str,
    run_id: str,
    step: int,
    checkpoint: str,
    variant: str,
    policy_args: dict,
    track: str,
    setting: str,
    conditions: list[str],
    layouts: int | None,
    gpus: list[int],
    inference_latency_s: float = 0.0,
    tasks: list[str] = (),
) -> dict:
    """Write ``eval.json`` with status ``running`` and return it; refuse a directory that is already complete.

    ``inference_latency_s`` is the simulated time each inference takes; 0 means the simulation pauses. Evaluations are
    comparable only when both paused or both ran on. Empty ``tasks`` and ``conditions`` select all. ``full_setting``
    in the record says whether the evaluation covers every task, condition and layout of the setting.
    """
    path = eval_dir / "eval.json"
    if path.is_file():
        assert json.loads(path.read_text())["status"] != "complete", f"{eval_dir} is complete and read-only"
    loaded = load_setting(setting)
    record = {
        "schema": SCHEMA,
        "status": "running",
        "policy": policy,
        "run_id": run_id,
        "checkpoint": {"step": step, "path": checkpoint},
        "variant": variant,
        "policy_args": policy_args,
        "inference_latency_s": inference_latency_s,
        "track": track,
        "setting": {"name": loaded["name"], "fingerprint": setting_fingerprint(setting)},
        "arena": arena_version(),
        "full_setting": not scope_suffix(setting, list(tasks), conditions, layouts),
        "tasks": list(tasks) or all_tasks(),
        "conditions": conditions or sorted(loaded["conditions"]),
        "layouts": layouts or loaded["layouts"],
        "episodes": None,
        "invalid": None,
        "video": VIDEO,
        "host": socket.gethostname(),
        "gpus": gpus,
        "started_at": _now(),
        "ended_at": None,
    }
    eval_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=1) + "\n")
    return record


def finish(eval_dir: Path, allow_dirty: bool = False) -> dict:
    """Add video paths to ``episodes.json``, update ``eval.json`` and register a complete evaluation in the index.

    The evaluation stays ``running`` while an episode is invalid, so its Runs can be rerun into the same directory.

    Args:
        eval_dir: Evaluation directory with ``eval.json`` and grimo_report's output.
        allow_dirty: Complete an evaluation run from uncommitted Arena changes, for trials.
    """
    path = eval_dir / "eval.json"
    record = json.loads(path.read_text())
    assert record["status"] != "complete", f"{eval_dir} is already complete"
    rows = json.loads((eval_dir / "episodes.json").read_text())
    for row in rows:
        stem = Path("media") / row["task"] / row["condition"] / f"{row['layout']:03d}"
        for key, suffix in (("video", ".mp4"), ("poster", ".jpg")):
            row[key] = str(stem.with_suffix(suffix)) if (eval_dir / stem.with_suffix(suffix)).is_file() else None
    (eval_dir / "episodes.json").write_text(json.dumps(rows, indent=1) + "\n")
    invalid = sum(row["outcome"] == "invalid" for row in rows)
    record.update(episodes=len(rows), invalid=invalid, ended_at=_now())
    complete = invalid == 0 and (allow_dirty or not record["arena"]["dirty"])
    if complete:
        record["status"] = "complete"
    path.write_text(json.dumps(record, indent=1) + "\n")
    if complete:
        summary = json.loads((eval_dir / "summary.json").read_text())
        index = eval_dir.parents[2] / "index.jsonl"
        line = {
            "path": str(eval_dir.relative_to(index.parent)),
            "policy": record["policy"],
            "run_id": record["run_id"],
            "step": record["checkpoint"]["step"],
            "variant": record["variant"],
            "inference_latency_s": record.get("inference_latency_s", 0.0),
            "setting": record["setting"]["name"],
            "fingerprint": record["setting"]["fingerprint"],
            "full_setting": record["full_setting"],
            "tasks": record["tasks"],
            "layouts": record["layouts"],
            "completed_at": record["ended_at"],
            "episodes": len(rows),
            "invalid": invalid,
            "sr": {
                condition: {"value": result["task_macro"]["value"], "ci95": result["task_macro"]["ci95"]}
                for condition, result in summary["conditions"].items()
            },
        }
        with index.open("a") as file:
            file.write(json.dumps(line) + "\n")
    return record


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    begin = commands.add_parser("start", help="Write eval.json before the evaluation runs")
    begin.add_argument("--eval_dir", type=Path, required=True)
    begin.add_argument("--policy", required=True)
    begin.add_argument("--run_id", required=True)
    begin.add_argument("--step", type=int, required=True)
    begin.add_argument("--checkpoint", required=True, help="Checkpoint directory")
    begin.add_argument("--variant", required=True, help="Short name of the inference parameters, such as h50")
    begin.add_argument("--policy_args", default="{}", help="Inference parameters as JSON")
    begin.add_argument("--track", required=True)
    begin.add_argument("--setting", required=True)
    begin.add_argument("--gpus", default="", help="Comma-separated GPU indices")
    begin.add_argument(
        "--inference_latency_s", type=float, default=0.0, help="Simulated time each inference takes; 0 when paused"
    )
    scope = commands.add_parser("scope", help="Print the directory suffix of an evaluation of a part of the setting")
    scope.add_argument("--setting", required=True)
    for command in (begin, scope):
        command.add_argument("--tasks", default="", help="Comma-separated task IDs; all by default")
        command.add_argument("--conditions", default="", help="Comma-separated conditions; all by default")
        command.add_argument("--layouts", type=int, default=None, help="Layouts per task and condition when not all")
    end = commands.add_parser("finish", help="Finalize after projects.grimo.evaluation.grimo_report wrote its output")
    end.add_argument("--eval_dir", type=Path, required=True)
    end.add_argument("--allow_dirty", action="store_true", help="Complete despite uncommitted Arena changes")
    args = parser.parse_args(argv)
    if args.command != "finish":
        tasks = [task for task in args.tasks.split(",") if task]
        conditions = [condition for condition in args.conditions.split(",") if condition]
    if args.command == "scope":
        print(scope_suffix(args.setting, tasks, conditions, args.layouts))
    elif args.command == "start":
        record = start(
            args.eval_dir.resolve(),
            args.policy,
            args.run_id,
            args.step,
            args.checkpoint,
            args.variant,
            json.loads(args.policy_args),
            args.track,
            args.setting,
            conditions,
            args.layouts,
            [int(gpu) for gpu in args.gpus.split(",") if gpu],
            args.inference_latency_s,
            tasks,
        )
        print(f"{args.eval_dir}: running, setting fingerprint {record['setting']['fingerprint']}")
    else:
        record = finish(args.eval_dir.resolve(), args.allow_dirty)
        print(f"{args.eval_dir}: {record['status']}, {record['episodes']} episodes, {record['invalid']} invalid")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
