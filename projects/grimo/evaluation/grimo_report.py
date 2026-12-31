# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Summarize the results of a Grimo evaluation setting by task, task category and condition.

    python -m projects.grimo.evaluation.grimo_report --runs exp_runs.json --results results_gpu0 results_gpu1 --out report/
    python -m projects.grimo.evaluation.grimo_report ... --experiment exp.yaml          # also write exp_rerun.yaml

Every layout of every task and condition is one episode, classified as

- ``success``: the task's success condition held;
- ``timeout``, ``control_fault`` or ``failure``: a policy failure, counted in the success rate's denominator;
- ``invalid``: missing, for example because its Run failed, or without a success verdict. Invalid episodes are left
  out of every rate and listed for a rerun; an episode found in a later --results directory, for example the
  rerun's, replaces an earlier one.

The report gives each task and condition's success rate with a Wilson 95% interval; each category's and condition's
rate as the unweighted mean over tasks (and over categories), with 95% bootstrap intervals that resample tasks, then
layouts, and under B and C first the visual variants; and the invalid episodes.

Besides the success rate it reports the progress score: 1 for a success, and for a failure the share of the 0.5
that the task's scored milestones split equally (see isaaclab_arena.tasks.task_success), averaged like the success rate; and
for each task the stage funnel, the fraction of valid episodes that completed each stage, in order. ``report.md`` shows each rate as
"SR ± h", h half the width of its 95% interval; ``summary.json`` keeps the interval bounds. It writes
``episodes.json``, ``summary.json`` and ``report.md`` to --out.
"""

from __future__ import annotations

import argparse
import json
import math
import numpy as np
import re
import warnings
import yaml
from pathlib import Path

POLICY_FAILURES = ("timeout", "control_fault", "failure")
STAGE_NAME = re.compile(r"stage_reached\(name='([a-z0-9_]+)'\)")
CONDITION_NAMES = {"A": "A baseline", "B": "B lighting", "C": "C background"}


def wilson_interval(successes: int, trials: int, z: float = 1.96) -> tuple[float, float]:
    """Return the Wilson score interval of a binomial proportion; (nan, nan) without trials."""
    if trials == 0:
        return math.nan, math.nan
    p = successes / trials
    denominator = 1 + z * z / trials
    center = (p + z * z / (2 * trials)) / denominator
    half_width = z * math.sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials)) / denominator
    return max(0.0, center - half_width), min(1.0, center + half_width)


def _outcome(record: dict, limit_steps: int) -> str:
    """Return the outcome of one episode record."""
    if record.get("success") is None:
        return "invalid"
    if record["success"]:
        return "success"
    terminated_by = record.get("terminated_by")
    if terminated_by is None:
        # Records written before terminated_by existed: a full-length episode timed out.
        return "timeout" if record["episode_length"] >= limit_steps - 1 else "failure"
    if "d01_control_fault" in terminated_by:
        return "control_fault"
    if "time_out" in terminated_by or "no_progress" in terminated_by:
        return "timeout"
    return "failure"


def run_stage_names(run: dict) -> list[str] | None:
    """Return the stage names of a Run's task from its scene file, or None when the file is gone."""
    from isaaclab_arena.tasks.task_success import stage_names

    path = Path(run["scene_config"])
    if not path.is_file():
        return None
    return stage_names(json.loads(path.read_text())["task"])


def reached_stages(progress: dict | None, names: list[str] | None) -> list[str]:
    """Return the names of the stages an episode completed, in order, from its recorded progress events.

    Events name their stage; older events without a name take it from ``names`` by index, or ``stage_<index>``.
    Of the success-only sequence (isaaclab_arena.tasks.task_success.SUCCESS_SEQUENCE) only the success counts; a stage
    reached by both sequences counts once.
    """
    reached = []
    for event in (progress or {}).get("events", []):
        match = STAGE_NAME.search(event.get("predicate_name", ""))
        index = event["predicate_index"]
        if event.get("sequence_name") == "success":
            name = match.group(1) if match and match.group(1) == "success" else None
        elif match:
            name = match.group(1)
        elif names is not None and index < len(names):
            name = names[index]
        else:
            name = f"stage_{index}"
        if name is not None and name not in reached:
            reached.append(name)
    return reached


def load_episodes(record: dict, results_dirs: list[Path], control_hz: float) -> list[dict]:
    """Return one row per task, condition and layout of the evaluation record, with its outcome.

    Args:
        record: The ``*_runs.json`` record written by projects.grimo.evaluation.grimo_eval --setting.
        results_dirs: experiment_runner output directories; a later one's episodes replace an earlier one's.
        control_hz: Policy steps per second, to convert episode lengths to seconds.
    """
    rows = {}
    for name, run in record["runs"].items():
        for env_id, (layout, seed) in enumerate(zip(run["layouts"], run["seeds"])):
            key = (run["task"], run["condition"], layout)
            rows[key] = {
                "task": run["task"],
                "condition": run["condition"],
                "layout": layout,
                "seed": seed,
                "visual_variant": run["visual_variant"],
                "surface": run["layout_surfaces"][env_id] if "layout_surfaces" in run else None,
                "run": name,
                "env_id": env_id,
                "outcome": "invalid",
                "reason": "missing",
                "time_s": None,
                "progress": None,
                "stage_names": None,
                "stages": [],
                "attempts": 0,
            }
    for results_dir in results_dirs:
        statuses = {}
        result_path = results_dir / "arena_experiment_result.json"
        if result_path.is_file():
            statuses = {name: run.get("status") for name, run in json.loads(result_path.read_text())["runs"].items()}
        for name, run in record["runs"].items():
            run_dir = results_dir / name
            if not run_dir.is_dir():
                if name in statuses:
                    for layout in run["layouts"]:
                        row = rows[(run["task"], run["condition"], layout)]
                        if row["outcome"] == "invalid":
                            row["reason"] = f"missing (Run {statuses[name]})"
                continue
            limit_steps = round(run["episode_length_s"] * control_hz)
            names = run_stage_names(run)
            episodes = {}
            for path in sorted(run_dir.glob("episode_results_rebuild*.jsonl")):
                for line in path.read_text().splitlines():
                    if line.strip():
                        episode = json.loads(line)
                        # One counted episode per environment; keep the latest if a rebuild repeated one.
                        if (
                            episode["env_id"] not in episodes
                            or episode["timestamp"] > episodes[episode["env_id"]]["timestamp"]
                        ):
                            episodes[episode["env_id"]] = episode
            for env_id, layout in enumerate(run["layouts"]):
                row = rows[(run["task"], run["condition"], layout)]
                row["attempts"] += 1
                episode = episodes.get(env_id)
                if episode is None:
                    if row["outcome"] == "invalid":
                        row["reason"] = f"missing (Run {statuses.get(name, 'unknown')})"
                    continue
                outcome = _outcome(episode, limit_steps)
                progress = (episode.get("progress") or {}).get("overall_score")
                row.update(
                    outcome=outcome,
                    reason="no success verdict" if outcome == "invalid" else "",
                    time_s=episode["episode_length"] / control_hz if outcome == "success" else None,
                    progress=progress,
                    stage_names=names,
                    stages=reached_stages(episode.get("progress"), names),
                )
    return sorted(rows.values(), key=lambda row: (row["task"], row["condition"], row["layout"]))


def _matrix(
    rows: list[dict], tasks: list[str], condition: str, layouts: int, value=lambda row: row["outcome"] == "success"
) -> tuple[np.ndarray, np.ndarray]:
    """Return the per-episode value (tasks x layouts, float; success by default) and validity (bool) matrices."""
    values = np.zeros((len(tasks), layouts))
    valid = np.zeros((len(tasks), layouts), dtype=bool)
    index = {task: i for i, task in enumerate(tasks)}
    for row in rows:
        if row["condition"] == condition and row["task"] in index:
            i = index[row["task"]]
            valid[i, row["layout"]] = row["outcome"] != "invalid"
            values[i, row["layout"]] = value(row)
    return values, valid


def episode_score(row: dict) -> float:
    """Return an episode's progress score: 1 for a success, else its recorded score, 0 when none was recorded."""
    if row["outcome"] == "success":
        return 1.0
    return row["progress"] or 0.0


def resampled_task_means(
    values: np.ndarray,
    valid: np.ndarray,
    variants: int | None,
    rng: np.random.Generator,
    draws: int,
    *,
    variant_size: int | None = None,
) -> np.ndarray:
    """Return bootstrap draws (draws x tasks) of each task's mean value over its valid layouts.

    Layouts are resampled within each task. With ``variants``, the layouts form consecutive groups,
    one per lighting or HDR shared by every task: each draw first resamples the groups, then layouts within them.

    Args:
        values: Per task and layout values, for example 1.0 for a success.
        valid: Which values count.
        variants: Number of visual-variant groups, or None for independent layouts.
        rng: Random generator.
        draws: Bootstrap draws.
        variant_size: Layouts per complete variant when the last variant may be partial.
    """
    num_tasks, num_layouts = values.shape
    if variants is None:
        weights = rng.multinomial(num_layouts, np.full(num_layouts, 1 / num_layouts), size=(draws, num_tasks))
    elif variant_size and num_layouts % variant_size and variants > 1:
        # A diagnostic prefix can end partway through the last visual variant.
        counts = rng.multinomial(variants, np.full(variants, 1 / variants), size=draws)
        weights = np.empty((draws, num_tasks, num_layouts), dtype=int)
        for i in range(variants):
            start = i * variant_size
            size = min(variant_size, num_layouts - start)
            within = rng.multinomial(size, np.full(size, 1 / size), size=(draws, num_tasks))
            weights[:, :, start : start + size] = within * counts[:, i, None, None]
    else:
        per_variant = num_layouts // variants
        group_counts = rng.multinomial(variants, np.full(variants, 1 / variants), size=draws)
        within = rng.multinomial(per_variant, np.full(per_variant, 1 / per_variant), size=(draws, num_tasks, variants))
        weights = (within * group_counts[:, None, :, None]).reshape(draws, num_tasks, num_layouts)
    weights = weights * valid[None]
    totals = weights.sum(axis=2)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(totals > 0, (weights * values[None]).sum(axis=2) / totals, np.nan)


def _task_means(values: np.ndarray, valid: np.ndarray) -> np.ndarray:
    totals = valid.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(totals > 0, (values * valid).sum(axis=1) / totals, np.nan)


def _aggregates(
    task_values: np.ndarray, draws: np.ndarray, tasks: list[str], categories: dict, rng: np.random.Generator
) -> dict:
    """Return each category's, the task-macro and the category-macro mean with 95% bootstrap intervals.

    Each bootstrap draw also resamples the tasks of every category, and all tasks for the task-macro mean.
    """
    index = {task: i for i, task in enumerate(tasks)}
    num_draws = draws.shape[0]
    result = {"categories": {}}
    category_draws = []
    category_values = []
    for category, members in categories.items():
        columns = np.array([index[task] for task in members if task in index])
        if len(columns) == 0:
            continue
        picks = columns[rng.integers(0, len(columns), size=(num_draws, len(columns)))]
        sampled = np.nanmean(np.take_along_axis(draws, picks, axis=1), axis=1)
        value = float(np.nanmean(task_values[columns]))
        result["categories"][category] = _estimate(value, sampled, len(columns))
        category_draws.append(sampled)
        category_values.append(value)
    picks = rng.integers(0, len(tasks), size=(num_draws, len(tasks)))
    task_macro = np.nanmean(np.take_along_axis(draws, picks, axis=1), axis=1)
    result["task_macro"] = _estimate(float(np.nanmean(task_values)), task_macro, len(tasks))
    result["category_macro"] = _estimate(
        float(np.nanmean(category_values)), np.nanmean(np.stack(category_draws), axis=0), len(category_values)
    )
    return result


def _estimate(value: float, draws: np.ndarray, num_tasks: int) -> dict:
    low, high = np.nanpercentile(draws, [2.5, 97.5])
    return {"value": value, "ci95": [float(low), float(high)], "tasks": num_tasks}


def summarize(rows: list[dict], setting: dict, draws: int = 2000, seed: int = 0) -> dict:
    """Return per-task, per-category and per-condition success rates of episode rows."""
    rng = np.random.default_rng(seed)
    tasks = sorted({row["task"] for row in rows})
    conditions = sorted({row["condition"] for row in rows})
    # Agent diagnostics may select a prefix that ends inside a variant.
    num_layouts = max(row["layout"] for row in rows) + 1
    per_variant = setting["layouts"] // setting["visual_variants"]
    variants = {condition: None if condition == "A" else -(-num_layouts // per_variant) for condition in conditions}
    with warnings.catch_warnings():
        # Tasks without valid episodes are NaN and drop out of the means.
        warnings.simplefilter("ignore", RuntimeWarning)
        return _summarize(rows, setting, tasks, conditions, num_layouts, variants, rng, draws)


def _summarize(
    rows: list[dict],
    setting: dict,
    tasks: list[str],
    conditions: list[str],
    num_layouts: int,
    variants: dict,
    rng: np.random.Generator,
    draws: int,
) -> dict:
    summary = {"setting": setting["name"], "layouts": num_layouts, "tasks": {}, "conditions": {}}

    for task in tasks:
        summary["tasks"][task] = {}
        for condition in conditions:
            cell = [row for row in rows if row["task"] == task and row["condition"] == condition]
            valid = [row for row in cell if row["outcome"] != "invalid"]
            successes = [row for row in valid if row["outcome"] == "success"]
            times = [row["time_s"] for row in successes]
            # The task's stages in order, then any recorded stage its scene file no longer names.
            order = next((row["stage_names"] for row in cell if row["stage_names"]), [])
            stage_counts = dict.fromkeys(order, 0)
            for row in valid:
                for name in row["stages"]:
                    stage_counts[name] = stage_counts.get(name, 0) + 1
            median_s = setting["time_limits"][task]["median_s"]
            summary["tasks"][task][condition] = {
                "successes": len(successes),
                "valid": len(valid),
                "invalid": len(cell) - len(valid),
                "success_rate": len(successes) / len(valid) if valid else None,
                "wilson95": list(wilson_interval(len(successes), len(valid))),
                **{outcome: sum(row["outcome"] == outcome for row in valid) for outcome in POLICY_FAILURES},
                "median_success_s": float(np.median(times)) if times else None,
                "within_median_recording": sum(time <= median_s for time in times) / len(valid) if valid else None,
                "score": float(np.mean([episode_score(row) for row in valid])) if valid else None,
                "stage_rates": {name: count / len(valid) for name, count in stage_counts.items()},
            }

    for condition in conditions:
        success, valid = _matrix(rows, tasks, condition, num_layouts)
        task_values = _task_means(success, valid)
        width = setting["layouts"] // setting["visual_variants"]
        sampled = resampled_task_means(success, valid, variants[condition], rng, draws, variant_size=width)
        scores, _ = _matrix(rows, tasks, condition, num_layouts, episode_score)
        sampled_scores = resampled_task_means(scores, valid, variants[condition], rng, draws, variant_size=width)
        summary["conditions"][condition] = {
            "episodes": int(valid.sum()),
            "invalid": int((~valid).sum()),
            **_aggregates(task_values, sampled, tasks, setting["categories"], rng),
            "score": _aggregates(_task_means(scores, valid), sampled_scores, tasks, setting["categories"], rng),
        }

    return summary


def _percent(value: float | None) -> str:
    return "–" if value is None or math.isnan(value) else f"{100 * value:.1f}"


def _with_half_width(value: float | None, low: float, high: float) -> str:
    """Return a rate as "SR ± h" in percent, h half the width of its interval."""
    if value is None or math.isnan(value):
        return "–"
    return f"{_percent(value)} ± {100 * (high - low) / 2:.1f}"


def markdown_report(summary: dict, setting: dict, rows: list[dict]) -> str:
    """Return the summary as Markdown tables: conditions, categories, tasks and invalid episodes."""
    conditions = list(summary["conditions"])
    lines = [f"# {summary['setting']}: {summary['layouts']} layouts per task and condition", ""]
    latency = summary.get("inference_latency_s", 0.0)
    lines += [
        (
            "Each decision, including the first, incurs measured latency. The robot holds its joint targets "
            "with the base stopped during the charged steps."
            if summary.get("dynamic_latency")
            else (
                f"The simulation keeps running during inference: the robot holds its last targets for {latency} s"
                " before every action chunk, and its start pose before an episode's first."
                if latency
                else "The simulation pauses during inference, so inference time does not count."
            )
        ),
        "",
    ]
    if summary.get("no_progress_limit"):
        lines += [
            (
                "Time limits include the waiting: 3 times the longest recording in total, and 1.5 times without a new"
                " stage."
            ),
            "",
        ]
    lines += [
        (
            "Success rates in %, shown as SR ± half the width of the 95% interval: Wilson per task, bootstrap over"
            " tasks, layouts and visual variants otherwise; summary.json holds the interval bounds."
        ),
        "",
        "## Conditions",
        "",
        "| Condition | Episodes | Invalid | SR (task mean) | SR (category mean) | Score (task mean) |",
        "|-|-|-|-|-|-|",
    ]
    for condition, result in summary["conditions"].items():
        score = result["score"]["task_macro"]
        lines.append(
            f"| {CONDITION_NAMES.get(condition, condition)} | {result['episodes']} | {result['invalid']} |"
            f" {_with_half_width(result['task_macro']['value'], *result['task_macro']['ci95'])} |"
            f" {_with_half_width(result['category_macro']['value'], *result['category_macro']['ci95'])} |"
            f" {_with_half_width(score['value'], *score['ci95'])} |"
        )
    lines += ["", "## Task categories", "", "| Category | Tasks | " + " | ".join(conditions) + " |"]
    lines.append("|-|-|" + "-|" * len(conditions))
    for category, members in setting["categories"].items():
        if category not in summary["conditions"][conditions[0]]["categories"]:
            continue
        cells = []
        for condition in conditions:
            estimate = summary["conditions"][condition]["categories"][category]
            cells.append(_with_half_width(estimate["value"], *estimate["ci95"]))
        lines.append(f"| {category} | {', '.join(members)} | " + " | ".join(cells) + " |")

    lines += ["", "## Tasks", ""]
    header = "| Task | Category | " + " | ".join(
        f"{c} SR | {c} score | {c} timeout/fault/other | {c} invalid" for c in conditions
    )
    lines += [header + " | A median success s | A within median recording |"]
    lines.append("|-|-|" + "-|-|-|-|" * len(conditions) + "-|-|")
    category_of = {task: category for category, members in setting["categories"].items() for task in members}
    for task, cells in summary["tasks"].items():
        parts = []
        for condition in conditions:
            cell = cells[condition]
            parts += [
                f"{cell['successes']}/{cell['valid']} = {_with_half_width(cell['success_rate'], *cell['wilson95'])}",
                _percent(cell["score"]),
                f"{cell['timeout']}/{cell['control_fault']}/{cell['failure']}",
                str(cell["invalid"]),
            ]
        base = cells.get("A", {})
        median = base.get("median_success_s")
        parts += ["–" if median is None else f"{median:.1f}", _percent(base.get("within_median_recording"))]
        lines.append(f"| {task} | {category_of.get(task, '')} | " + " | ".join(parts) + " |")

    lines += [
        "",
        "## Stage funnel",
        "",
        (
            "Percent of valid episodes that completed each stage, in order; ▼ marks the largest drop from the previous"
            " stage (from 100% before the first)."
        ),
        "",
        "| Task | " + " | ".join(conditions) + " |",
        "|-|" + "-|" * len(conditions),
    ]
    for task, cells in summary["tasks"].items():
        lines.append(f"| {task} | " + " | ".join(_funnel(cells[c]["stage_rates"]) for c in conditions) + " |")

    invalid = [row for row in rows if row["outcome"] == "invalid"]
    lines += ["", f"## Invalid episodes ({len(invalid)})", ""]
    if invalid:
        lines += ["| Task | Condition | Layout | Seed | Run | Reason |", "|-|-|-|-|-|-|"]
        for row in invalid:
            lines.append(
                f"| {row['task']} | {row['condition']} | {row['layout']} | {row['seed']} | {row['run']} |"
                f" {row['reason']} |"
            )
    return "\n".join(lines) + "\n"


def _funnel(rates: dict[str, float]) -> str:
    """Return stage rates as "name 80 → ▼name 20", marking the largest drop."""
    if not rates:
        return "–"
    drops = np.diff([1.0, *rates.values()])
    worst = int(np.argmin(drops)) if drops.min() < 0 else -1
    return " → ".join(
        f"{'▼' if index == worst else ''}{name} {_percent(rate)}" for index, (name, rate) in enumerate(rates.items())
    )


def merged_record(records: list[dict]) -> dict:
    """Return one evaluation record with the Runs of all ``records``.

    The records must come from the same setting and together hold the same layouts of every task and condition.
    """
    shared = [{key: value for key, value in record.items() if key != "runs"} for record in records]
    assert all(other == shared[0] for other in shared), "The --runs files come from different evaluation settings"
    runs = {name: run for record in records for name, run in record["runs"].items()}
    assert len(runs) == sum(len(record["runs"]) for record in records), "A Run occurs in several --runs files"
    layouts = {}
    for run in runs.values():
        layouts.setdefault((run["task"], run["condition"]), set()).update(run["layouts"])
    tasks, conditions = {task for task, _ in layouts}, {condition for _, condition in layouts}
    assert len(records) == 1 or (
        len(layouts) == len(tasks) * len(conditions) and len(set(map(frozenset, layouts.values()))) == 1
    ), "The --runs files must hold the same conditions and layouts for every task"
    return {**shared[0], "runs": runs}


def rerun_experiment(experiment: dict, rows: list[dict]) -> dict:
    """Return the experiment restricted to the Runs that hold an invalid episode."""
    runs = sorted({row["run"] for row in rows if row["outcome"] == "invalid"})
    return {**experiment, "runs": {name: experiment["runs"][name] for name in runs}}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--runs",
        type=Path,
        nargs="+",
        required=True,
        help="*_runs.json written by grimo_eval --setting; several when tasks were evaluated separately",
    )
    parser.add_argument("--results", type=Path, nargs="+", required=True, help="experiment_runner output dirs")
    parser.add_argument("--out", type=Path, required=True, help="Directory for episodes.json, summary.json, report.md")
    parser.add_argument(
        "--experiment", type=Path, default=None, help="Experiment YAML; writes <name>_rerun.yaml beside it"
    )
    parser.add_argument("--control_hz", type=float, default=30.0)
    parser.add_argument("--draws", type=int, default=2000, help="Bootstrap draws")
    args = parser.parse_args(argv)

    assert not (args.experiment and len(args.runs) > 1), "--experiment takes the experiment of a single --runs file"
    record = merged_record([json.loads(path.read_text()) for path in args.runs])
    setting = record["setting"]
    rows = load_episodes(record, args.results, args.control_hz)
    summary = summarize(rows, setting, args.draws)
    # Experiments written before the field existed paused the simulation during inference.
    summary["inference_latency_s"] = record.get("inference_latency_s", 0.0)
    if record.get("dynamic_latency"):
        summary["dynamic_latency"] = True
    if any("no_progress_s" in run for run in record["runs"].values()):
        summary["no_progress_limit"] = True
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "episodes.json").write_text(json.dumps(rows, indent=1) + "\n")
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    (args.out / "report.md").write_text(markdown_report(summary, setting, rows))
    invalid = sum(row["outcome"] == "invalid" for row in rows)
    print(f"Wrote {args.out}/report.md: {len(rows)} episodes, {invalid} invalid")
    if args.experiment and invalid:
        rerun = rerun_experiment(yaml.safe_load(args.experiment.read_text()), rows)
        rerun_path = args.experiment.with_name(f"{args.experiment.stem}_rerun.yaml")
        rerun_path.write_text(yaml.safe_dump(rerun, sort_keys=False, allow_unicode=True))
        print(f"Wrote {len(rerun['runs'])} Runs with invalid episodes to {rerun_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
