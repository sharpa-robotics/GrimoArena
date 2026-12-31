# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Judge a stored Grimo evaluation's episodes again with changed task stages, from their recorded state traces.

    python -m projects.grimo.evaluation.rescore_stages <eval dir> --out <dir> [--scenes <scene dir>] [--draws 2000]

The evaluation (sharpa.eval.v1) must hold per-episode state traces, ``media/<task>/<condition>/<layout>.states.npz``,
which evaluations write since environments record them (sharpa_d01.evaluation.state_trace). Each task's ``task.success`` is read
from ``--scenes`` (the checkout's Grimo scenes by default). Under ``--out`` it writes the Runs' scenes with that
``task.success``, a ``exp_runs.json`` naming them, and copies of the Runs' episode results whose ``progress`` (score
and stage events) comes from judging the traces with Arena's progress tracker; then projects.grimo.evaluation.grimo_report writes
episodes.json, summary.json and report.md there. Outcomes and episode lengths stay as recorded; episodes that the new
success rule would judge differently are listed.
"""

from __future__ import annotations

import argparse
import json
import numpy as np
import shutil
from pathlib import Path

SCENES = Path(__file__).resolve().parents[1] / "scenes"


def judge(traces: list[dict], task: dict) -> list[dict]:
    """Return, per trace, the stage events and progress score that the task's stages give it.

    Each trace is judged on its own rows only, as the live tracker judged the episode up to its last step.

    Args:
        traces: State traces of episodes in one scene (sharpa_d01.evaluation.state_trace.StateTraceRecorder.take).
        task: Scene task block with ``success``.

    Returns:
        One dict per trace: ``events`` (step, predicate_index, predicate_name, score_delta), ``overall_score``,
        and ``success_step`` (the step the final stage completed, or None).
    """
    import torch

    from isaaclab_arena.progress_tracking.progress_tracker import ProgressTracker
    from isaaclab_arena.tasks.task_success import make_success_criteria
    from sharpa_d01.evaluation.state_trace import TraceEnv

    env = TraceEnv(traces)
    for trace in traces:
        steps = trace["step_index"]
        assert np.array_equal(steps, np.arange(1, len(steps) + 1)), "A trace must hold consecutive steps from 1"
    criteria = make_success_criteria(task, env.step_dt)
    tracker = ProgressTracker([criteria], env.num_envs, env.device, env=env)
    for row in range(int(env.lengths.max())):
        env.set_row(row)
        tracker.step(env, step_index=torch.full((env.num_envs,), row + 1, dtype=torch.long))
    results = []
    for env_id, events in enumerate(tracker.get_events()):
        kept = [event for event in events if event.step <= env.lengths[env_id]]
        # Arena scores the criteria by its best sequence.
        sequence_scores = {}
        for event in kept:
            sequence_scores[event.sequence_name] = sequence_scores.get(event.sequence_name, 0.0) + event.score_delta
        results.append({
            "events": [
                {
                    "step": int(event.step),
                    "criteria_name": event.criteria_name,
                    "sequence_name": event.sequence_name,
                    "predicate_index": int(event.predicate_index),
                    "predicate_name": event.predicate_name,
                    "score_delta": float(event.score_delta),
                }
                for event in kept
            ],
            "overall_score": float(max(sequence_scores.values(), default=0.0)),
            "success_step": next((int(e.step) for e in kept if "name='success'" in e.predicate_name), None),
        })
    return results


def trace_path(media: Path, run: dict, episode: dict) -> Path:
    """Return the state trace of a Run's episode, named like its video."""
    stem = media / run["task"] / run["condition"] / f"{run['layouts'][episode['env_id']]:03d}"
    if episode.get("episode_in_env", 0):
        stem = stem.with_name(f"{stem.name}_episode{episode['episode_in_env']:03d}")
    return stem.with_suffix(".states.npz")


def final_episodes(record: dict, results_dirs: list[Path]) -> set[tuple[str, str, int]]:
    """Return the episodes that count, as (results directory name, Run, line number over the Run's episode files).

    A rerun repeats a whole Run and overwrites its state traces, so an environment's last episode is the one that its
    trace belongs to and that the report uses.
    """
    final = {}
    for results_dir in results_dirs:
        for name in record["runs"]:
            latest = {}
            for number, episode in enumerate(run_episodes(results_dir / name)):
                previous = latest.get(episode["env_id"])
                if previous is None or episode.get("timestamp", 0) > previous[0]:
                    latest[episode["env_id"]] = (episode.get("timestamp", 0), number)
            for env_id, (_, number) in latest.items():
                final[(name, env_id)] = (results_dir.name, name, number)
    return set(final.values())


def run_episodes(run_dir: Path) -> list[dict]:
    """Return a Run's recorded episodes over all its episode files, in file order."""
    return [
        json.loads(line)
        for path in sorted(run_dir.glob("episode_results_rebuild*.jsonl"))
        for line in path.read_text().splitlines()
        if line.strip()
    ]


def rescore(eval_dir: Path, out: Path, scenes: Path) -> dict:
    """Write the re-judged Runs of an evaluation below ``out``; returns counts of judged and missing traces.

    Returns:
        ``judged`` and ``missing`` episode counts, and ``success_changed``: episodes, as
        ``<Run>/env<id>``, whose new success differs from the recorded one.
    """
    raw = eval_dir / "raw"
    record = json.loads((raw / "exp_runs.json").read_text())
    tasks = {}
    for path in scenes.glob("T[0-9][0-9]_*.json"):
        tasks[path.name[:3]] = json.loads(path.read_text())["task"]
    (out / "scenes").mkdir(parents=True, exist_ok=True)
    for name, run in record["runs"].items():
        scene = json.loads(Path(run["scene_config"]).read_text())
        scene["task"]["success"] = tasks[run["task"]]["success"]
        path = out / "scenes" / f"{name}.json"
        path.write_text(json.dumps(scene, indent=1) + "\n")
        run["scene_config"] = str(path.resolve())
    (out / "exp_runs.json").write_text(json.dumps(record, indent=2) + "\n")

    counts = {"judged": 0, "missing": 0, "success_changed": []}
    results_dirs = sorted(raw.glob("results_gpu*")) + sorted(raw.glob("results_rerun*"))
    final = final_episodes(record, results_dirs)
    for results_dir in results_dirs:
        target_dir = out / results_dir.name
        target_dir.mkdir(parents=True, exist_ok=True)
        if (results_dir / "arena_experiment_result.json").is_file():
            shutil.copyfile(
                results_dir / "arena_experiment_result.json",
                target_dir / "arena_experiment_result.json",
            )
        for name, run in record["runs"].items():
            number = 0
            for path in sorted((results_dir / name).glob("episode_results_rebuild*.jsonl")):
                episodes = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
                counted = [e for i, e in enumerate(episodes, number) if (results_dir.name, name, i) in final]
                number += len(episodes)
                traced = [e for e in counted if trace_path(eval_dir / "media", run, e).is_file()]
                counts["missing"] += len(counted) - len(traced)
                if traced:
                    traces = [dict(np.load(trace_path(eval_dir / "media", run, e))) for e in traced]
                    for episode, trace, result in zip(traced, traces, judge(traces, tasks[run["task"]])):
                        assert len(trace["step_index"]) == episode["episode_length"], f"{path}: trace length differs"
                        if (result["success_step"] is not None) != bool(episode["success"]):
                            counts["success_changed"].append(f"{name}/env{episode['env_id']}")
                        episode["progress"] = {
                            "overall_score": result["overall_score"],
                            "events": result["events"],
                            "rescored": True,
                        }
                    counts["judged"] += len(traced)
                (target_dir / name).mkdir(parents=True, exist_ok=True)
                lines = "".join(json.dumps(episode) + "\n" for episode in episodes)
                (target_dir / name / path.name).write_text(lines)
    return counts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "eval_dir",
        type=Path,
        help="Stored evaluation (sharpa.eval.v1) with state traces",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Directory for the re-judged Runs and report",
    )
    parser.add_argument(
        "--scenes",
        type=Path,
        default=SCENES,
        help="Grimo scenes whose task.success to apply",
    )
    parser.add_argument("--draws", type=int, default=2000, help="Bootstrap draws of the report")
    args = parser.parse_args(argv)

    from projects.grimo.evaluation import grimo_report

    counts = rescore(args.eval_dir, args.out, args.scenes)
    print(f"Judged {counts['judged']} episodes again; {counts['missing']} had no state trace")
    if counts["success_changed"]:
        print(f"The new success rule judges {len(counts['success_changed'])} differently: {counts['success_changed']}")
    results = sorted(path for path in args.out.iterdir() if path.name.startswith("results_"))
    return grimo_report.main(
        ["--runs", str(args.out / "exp_runs.json"), "--results", *map(str, results), "--out", str(args.out),
         "--draws", str(args.draws)]
    )  # fmt: skip


if __name__ == "__main__":
    raise SystemExit(main())
