# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0


"""Evaluate RUA on Grimo tasks, conditions and layouts."""

import argparse
import copy
import json
import os
import subprocess
import sys
import threading
import time
import yaml
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path

from projects.grimo.evaluation import grimo_eval, grimo_report
from projects.grimo.evaluation.eval_setting import unpaused_limit_s
from sharpa_bench.agents.evaluation_plan import agent_experiment, evaluation_scope
from sharpa_policy_protocol.server import PolicyServer
from sharpa_policy_protocol.spec import D01
from sharpa_policy_zoo.rua.client import add_model_arguments, model_client
from sharpa_policy_zoo.rua.policy_model import PausedBudget, RuaPolicy, exchange

RUA_LIMIT_S = 3600
BUDGETS = {"5min": 300, "10min": 600, "30min": 1800, "1h": RUA_LIMIT_S}
UNPAUSED_LIMIT = "Unpaused Task Limit"
"""Label of the limit that the other methods get when the simulation keeps running."""


def score_budgets(row, task_limit_s, dynamic_limit_s=None):
    """Mark which simulation-time limits a success met, with the unpaused task limit when one is given."""
    deadlines = {"Task Limit": task_limit_s}
    if dynamic_limit_s is not None:
        deadlines[UNPAUSED_LIMIT] = dynamic_limit_s
    deadlines.update(BUDGETS)
    row["task_limit_s"] = task_limit_s
    row["within_budget"] = {
        label: row["outcome"] == "success" and row["time_s"] <= limit for label, limit in deadlines.items()
    }


def run_episode(args, directory, run, ask):
    """Serve a fresh policy on a kernel-assigned loopback port for one Arena run."""
    args = copy.copy(args)
    args.log = directory / "turns.jsonl"
    client = nullcontext(ask) if args.stdio else model_client(args)
    budget = PausedBudget(RUA_LIMIT_S, D01.control_hz) if not args.dynamic_latency else None
    with client as respond, PolicyServer(RuaPolicy(respond, budget=budget), "127.0.0.1", 0).listen() as server:
        run["policy"]["port"] = server.socket.getsockname()[1]
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            path = directory / "experiment.yaml"
            path.write_text(yaml.safe_dump({"runs": {directory.name: run}}, sort_keys=False))
            with (directory / "arena.log").open("x") as log:
                subprocess.run(
                    [
                        args.arena_python,
                        "-m",
                        "sharpa_d01.experiment_runner",
                        "--experiment_config",
                        str(path),
                        "--output_dir",
                        str(directory / "results"),
                    ],
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
        finally:
            server.shutdown()
            thread.join()
    return budget


def record_paused_budget(row, budget, results, name):
    path = results / name / "episode_results_rebuild0.jsonl"
    (episode,) = (json.loads(line) for line in path.read_text().splitlines() if line.strip())
    steps = episode["episode_length"]
    sim_s = steps / budget.hz
    total = sim_s + budget.model_s
    if ("policy_budget" in episode["terminated_by"]) != budget.expired or total > budget.limit_s + 1e-8:
        raise RuntimeError("Arena episode does not match the paused budget")
    if budget.expired:
        row["reason"] = "Model calls plus simulation exhausted the episode budget"
    row.update(
        model_seconds=budget.model_s,
        simulation_seconds=sim_s,
        budget_seconds=total,
        budget_exhausted=budget.expired,
        budget_limit_s=budget.limit_s,
        steps=steps,
    )


def evaluate_episode(args, name, run, record, ask):
    directory = args.out / name
    directory.mkdir()
    print(f"Running {name} in {directory}", file=sys.stderr, flush=True)
    start = time.monotonic()
    budget = run_episode(args, directory, run, ask)
    elapsed = time.monotonic() - start
    single = {"runs": {name: record["runs"][name]}}
    results = directory / "results"
    status = json.loads((results / "arena_experiment_result.json").read_text())["runs"][name]["status"]
    (row,) = grimo_report.load_episodes(single, [results], D01.control_hz)
    if status != "completed" or row["outcome"] == "invalid":
        raise RuntimeError(f"{name} has no valid completed evaluation. See {directory / 'arena.log'}")
    row.update(track=args.track, wall_seconds=elapsed)
    if budget is not None:
        record_paused_budget(row, budget, results, name)
    dynamic_limit = unpaused_limit_s(record["setting"]["time_limits"][row["task"]]) if args.dynamic_latency else None
    score_budgets(row, record["runs"][name]["task_limit_s"], dynamic_limit)
    if not args.stdio:
        trace = (directory / "turns.jsonl.requests.jsonl").read_text().splitlines()
        statuses = [json.loads(line)["status"] for line in trace]
        row.update(
            requests=len(statuses),
            model_timeouts=statuses.count("TimeoutError"),
            connection_errors=statuses.count("ConnectionError"),
        )
    (directory / "episode.json").write_text(json.dumps(row, indent=2))
    print(f"{name} {row['outcome']} in {elapsed:.1f}s", file=sys.stderr, flush=True)
    return row


def evaluate(args, experiment, record):
    """Run up to num_envs isolated Arena processes and checkpoint their scores on the main thread."""
    runs = experiment["runs"]
    remaining = iter(runs)
    completed = {}
    channel = threading.Lock()

    def evaluate_slot(name, slot):
        def ask(message):
            # The external client has one request/reply stream and keeps a context per slot.
            with channel:
                return exchange(dict(message, env=slot))

        return evaluate_episode(args, name, runs[name], record, ask)

    with ThreadPoolExecutor(max_workers=args.num_envs) as pool:
        pending = {}
        for slot in range(min(args.num_envs, len(runs))):
            pending[pool.submit(evaluate_slot, next(remaining), slot)] = slot
        while pending:
            finished, _ = wait(pending, return_when=FIRST_COMPLETED)
            slots = []
            for future in finished:
                slots.append(pending.pop(future))
                row = future.result()
                completed[row["run"]] = row
            rows = [completed[name] for name in runs if name in completed]
            (args.out / "episodes.json").write_text(json.dumps(rows, indent=2))
            for slot in slots:
                name = next(remaining, None)
                if name is not None:
                    pending[pool.submit(evaluate_slot, name, slot)] = slot
    # The report indexes dense layout columns. A selected layout is one column,
    # even when its actual Grimo index falls in the middle of a variant group.
    summary_rows = rows if args.layout_index is None else [dict(row, layout=0) for row in rows]
    summary = grimo_report.summarize(summary_rows, record["setting"])
    if args.layout_index is not None:
        summary["layout_index"] = args.layout_index
    summary["track"] = args.track
    summary["dynamic_latency"] = record["dynamic_latency"]
    summary["simulation_limit_s"] = RUA_LIMIT_S
    summary["success_by_budget"] = {}
    lines = [f"## RUA success by simulation time (episode limit {RUA_LIMIT_S} s)", ""]
    for label in rows[0]["within_budget"]:
        count = sum(row["within_budget"][label] for row in rows)
        rate = count / len(rows)
        summary["success_by_budget"][label] = dict(successes=count, episodes=len(rows), rate=rate)
        lines.append(f"- {label} — {count}/{len(rows)} ({rate:.1%})")
    if not args.dynamic_latency:
        summary["paused_budget_s"] = RUA_LIMIT_S
        summary["budget_exhaustions"] = sum(row["budget_exhausted"] for row in rows)
        summary["model_seconds"] = sum(row["model_seconds"] for row in rows)
        summary["simulation_seconds"] = sum(row["simulation_seconds"] for row in rows)
        lines.insert(0, f"Paused playback, model calls + simulation < {RUA_LIMIT_S} s per episode.")
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    report = grimo_report.markdown_report(summary, record["setting"], rows)
    (args.out / "report.md").write_text(report + "\n\n" + "\n".join(lines) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_arguments(parser)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--paused-budget",
        dest="dynamic_latency",
        action="store_false",
        help="Pause during inference and charge model + simulation time against 3600 s (default)",
    )
    parser.set_defaults(dynamic_latency=False)
    mode.add_argument(
        "--dynamic-latency", "--realtime", action="store_true", help="Charge each measured decision in simulation time"
    )
    parser.add_argument("--stdio", action="store_true", help="Use an external rua.client over stdin/stdout")
    parser.add_argument("--tasks", default="all", help="Comma-separated task IDs, e.g. T01,T02 (default: all)")
    parser.add_argument("--track", choices=RuaPolicy.supported_tracks, default="mobile_stereo")
    parser.add_argument("--conditions", help="Comma-separated Grimo conditions (default: all)")
    parser.add_argument("--num-envs", "--num_envs", type=int, default=1, help="Concurrent Arena processes per GPU")
    parser.add_argument("--robot-config", "--robot_config", type=Path, help="D01 reset configuration")
    parser.add_argument("--hdr_dir", "--hdr-dir", type=Path, help="Directory containing condition C HDR files")
    parser.add_argument("--floor_dir", "--floor-dir", type=Path, help="Directory containing condition C floor textures")
    layouts = parser.add_mutually_exclusive_group()
    layouts.add_argument("--layout-index", type=int, help="Run just this zero-based layout per task")
    layouts.add_argument("--layouts", type=int, help="First N layouts per task (default: all in the setting)")
    parser.add_argument("--out", type=Path, default=Path("outputs/rua") / datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
    parser.add_argument("--arena-python", default=os.environ.get("ARENA_PYTHON", sys.executable))
    parser.add_argument("--dry-run", action="store_true", help="Generate the plan without models, GPU or credentials")
    args = parser.parse_args(argv)
    available = grimo_eval.scene_paths()
    tasks = (
        list(available) if args.tasks.strip().lower() == "all" else [t.strip().upper() for t in args.tasks.split(",")]
    )
    if not tasks or len(set(tasks)) != len(tasks) or not set(tasks) <= available.keys():
        parser.error("Specify unique Grimo tasks T01–T24 or all")
    if args.layout_index is not None:
        if args.layout_index < 0:
            parser.error("--layout-index must be non-negative")
        args.layouts = args.layout_index + 1
    try:
        conditions, count = evaluation_scope(args.conditions, args.layouts, args.num_envs)
    except ValueError as exc:
        parser.error(str(exc))
    if "C" in conditions and (args.hdr_dir is None or args.floor_dir is None):
        parser.error("Condition C needs --hdr_dir and --floor_dir. Use --conditions A for the original scenes.")
    if args.robot_config and not args.robot_config.is_file():
        parser.error("--robot-config must point to an existing D01 robot configuration")
    if not args.dry_run and not args.stdio and not args.account:
        parser.error("Set RUA_ACCOUNT or pass --account")
    args.out = args.out.resolve()
    if args.out.exists():
        parser.error(f"Choose a new output directory. Already exists: {args.out}")
    args.out.mkdir(parents=True, mode=0o700)
    experiment, record = agent_experiment(
        conditions=conditions,
        layouts=count,
        num_envs=args.num_envs,
        layout_index=args.layout_index,
        rua_limit=RUA_LIMIT_S,
        hdr_dir=args.hdr_dir,
        scene_dir=args.out / "scenes",
        track=args.track,
        tasks=tasks,
        host="127.0.0.1",
        port=0,
        video_dir=str(args.out / "media"),
        floor_dir=args.floor_dir,
        robot_config=str(args.robot_config.resolve()) if args.robot_config else "",
    )
    for run in experiment["runs"].values():
        run["policy"]["request_timeout_s"] = None
        if args.dynamic_latency:
            run["policy"]["dynamic_latency"] = True
        run["environment_builder"].update(record_trajectories=True, export_partial_trajectories=True)
    record["rua"] = {"transport": "stdio"} if args.stdio else {"model": args.model, "effort": args.effort}
    record["rua"]["policy_mode"] = "full_action_chunk"
    record["rua"]["simulation_limit_s"] = RUA_LIMIT_S
    record["dynamic_latency"] = args.dynamic_latency
    if not args.dynamic_latency:
        record["rua"]["paused_budget_s"] = RUA_LIMIT_S
    (args.out / "runs.json").write_text(json.dumps(record, indent=2))
    (args.out / "plan.yaml").write_text(yaml.safe_dump(experiment, sort_keys=False))
    print(
        f"{len(experiment['runs'])} episodes with up to {args.num_envs} concurrent environments in {args.out}",
        file=sys.stderr,
        flush=True,
    )
    if not args.dry_run:
        evaluate(args, experiment, record)


if __name__ == "__main__":
    main()
