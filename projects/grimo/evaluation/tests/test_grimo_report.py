# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""CPU test of the Grimo evaluation report on synthetic experiment results."""

import json
import math
import yaml

import pytest

from projects.grimo.evaluation.grimo_eval import setting_experiment
from projects.grimo.evaluation.grimo_report import (
    _outcome,
    load_episodes,
    main,
    reached_stages,
    run_stage_names,
    summarize,
    wilson_interval,
)

TASKS = ["T01", "T02", "T06", "T09"]


def _experiment(tmp_path, num_layouts=10):
    from projects.grimo.evaluation.eval_setting import load_setting

    setting = load_setting("grimo24_v1")
    hdr_dir = tmp_path / "hdrs"
    hdr_dir.mkdir()
    for name in setting["conditions"]["C"]["hdr_files"]:
        (hdr_dir / name).write_bytes(b"")
    floor_dir = tmp_path / "floors"
    floor_dir.mkdir()
    for entry in setting["conditions"]["C"]["floor"]["textures"].values():
        (floor_dir / entry["file"]).write_bytes(b"")
    return setting_experiment(
        "grimo24_v1", [], num_layouts, hdr_dir, tmp_path / "scenes", "mobile", TASKS, "localhost", 8000, 4, "",
        floor_dir=floor_dir,
    )  # fmt: skip


def _write_results(results_dir, record, outcome_of, skip_runs=()):
    """Write experiment_runner-style episode files; outcome_of(task, condition, layout) -> success/timeout/fault."""
    statuses = {}
    for name, run in record["runs"].items():
        if name in skip_runs:
            statuses[name] = "failed"
            continue
        statuses[name] = "completed"
        run_dir = results_dir / name
        run_dir.mkdir(parents=True)
        limit_steps = round(run["episode_length_s"] * 30)
        names = run_stage_names(run)
        lines = []
        for env_id, layout in enumerate(run["layouts"]):
            outcome = outcome_of(run["task"], run["condition"], layout)
            episode = {
                "job_name": name,
                "env_id": env_id,
                "episode_in_env": 0,
                "seed": run["seeds"][0],
                "success": outcome == "success",
                "episode_length": {"success": 300, "timeout": limit_steps, "fault": 120}[outcome],
                "terminated_by": {"success": ["success"], "timeout": ["time_out"], "fault": ["d01_control_fault"]}[
                    outcome
                ],
                "timestamp": "2026-12-04T12:00:00",
                "progress": {
                    "overall_score": 1.0 if outcome == "success" else 0.25,
                    # Every episode completes the milestones; only a success completes the final stage.
                    "events": [
                        {"predicate_index": index, "predicate_name": f"stage_reached(name='{stage}')"}
                        for index, stage in enumerate(names if outcome == "success" else names[:-1])
                    ],
                },
            }
            lines.append(json.dumps(episode))
        (run_dir / "episode_results_rebuild0.jsonl").write_text("\n".join(lines) + "\n")
    runs = {name: {"status": status} for name, status in statuses.items()}
    (results_dir / "arena_experiment_result.json").write_text(json.dumps({"runs": runs}))


def test_wilson_interval():
    low, high = wilson_interval(5, 10)
    assert (round(low, 3), round(high, 3)) == (0.237, 0.763)
    assert wilson_interval(0, 10)[0] == 0.0
    assert all(math.isnan(value) for value in wilson_interval(0, 0))


def test_an_episode_without_progress_is_a_timeout():
    assert _outcome({"success": False, "terminated_by": ["no_progress"], "episode_length": 3000}, 5700) == "timeout"


def test_outcomes_and_rates(tmp_path):
    _, record = _experiment(tmp_path)

    def outcome_of(task, condition, layout):
        # A succeeds on layouts 0-5; B loses layout 5 to a fault; C times out on every T09 layout.
        if condition == "C" and task == "T09":
            return "timeout"
        if condition == "B" and layout == 5:
            return "fault"
        return "success" if layout < 6 else "timeout"

    _write_results(tmp_path / "results", record, outcome_of, skip_runs={"T02_A_l08-09"})
    rows = load_episodes(record, [tmp_path / "results"], 30.0)
    assert len(rows) == len(TASKS) * 3 * 10
    invalid = [row for row in rows if row["outcome"] == "invalid"]
    assert [(row["task"], row["layout"]) for row in invalid] == [("T02", 8), ("T02", 9)]
    assert invalid[0]["reason"] == "missing (Run failed)"

    summary = summarize(rows, record["setting"], draws=200)
    t01 = summary["tasks"]["T01"]
    assert (t01["A"]["successes"], t01["A"]["valid"], t01["A"]["timeout"]) == (6, 10, 4)
    assert (t01["B"]["successes"], t01["B"]["control_fault"]) == (5, 1)
    assert t01["A"]["median_success_s"] == 10.0
    assert t01["A"]["within_median_recording"] == 0.6
    # Successes score 1 and the recorded timeouts 0.25; a fault without events also records 0.25.
    assert t01["A"]["score"] == pytest.approx(0.6 + 0.4 * 0.25)
    names = run_stage_names(next(iter(record["runs"].values())))
    assert t01["A"]["stage_rates"] == {**dict.fromkeys(names[:-1], 1.0), "success": 0.6}
    # T02 has 2 invalid layouts under A, both policy timeouts elsewhere, so its A rate is 6/8.
    assert summary["tasks"]["T02"]["A"]["success_rate"] == 0.75
    a = summary["conditions"]["A"]
    assert a["task_macro"]["value"] == pytest.approx((0.6 * 3 + 0.75) / 4)
    assert a["score"]["task_macro"]["value"] == pytest.approx((0.7 * 3 + (6 + 2 * 0.25) / 8) / 4)
    assert set(a["categories"]) == {"Rearrangement", "Articulation", "Assembly"}
    low, high = a["task_macro"]["ci95"]
    assert low <= a["task_macro"]["value"] <= high

    assert (summary["tasks"]["T09"]["C"]["successes"], summary["tasks"]["T09"]["C"]["timeout"]) == (0, 10)
    assert summary["conditions"]["B"]["categories"]["Articulation"]["value"] == pytest.approx(0.5)


def test_rerun_results_replace_invalid_episodes(tmp_path):
    config, record = _experiment(tmp_path)
    always = lambda task, condition, layout: "success"  # noqa: E731
    _write_results(tmp_path / "first", record, always, skip_runs={"T01_B_v01"})
    rerun_record = {**record, "runs": {"T01_B_v01": record["runs"]["T01_B_v01"]}}
    _write_results(tmp_path / "rerun", rerun_record, always)
    experiment = tmp_path / "exp.yaml"
    experiment.write_text(yaml.safe_dump(config))
    runs = tmp_path / "exp_runs.json"
    runs.write_text(json.dumps(record))

    main(["--runs", str(runs), "--results", str(tmp_path / "first"), "--out", str(tmp_path / "r1"),
          "--experiment", str(experiment), "--draws", "50"])  # fmt: skip
    rerun = yaml.safe_load((tmp_path / "exp_rerun.yaml").read_text())
    assert list(rerun["runs"]) == ["T01_B_v01"]
    assert "## Invalid episodes (5)" in (tmp_path / "r1" / "report.md").read_text()

    main(["--runs", str(runs), "--results", str(tmp_path / "first"), str(tmp_path / "rerun"),
          "--out", str(tmp_path / "r2"), "--draws", "50"])  # fmt: skip
    summary = json.loads((tmp_path / "r2" / "summary.json").read_text())
    assert summary["conditions"]["B"]["invalid"] == 0
    assert summary["tasks"]["T01"]["B"]["success_rate"] == 1.0
    report = (tmp_path / "r2" / "report.md").read_text()
    assert "| Rearrangement | T01, T02, T03, T04, T05 |" in report
    # Rates are shown as SR ± half-width, without interval bounds.
    assert (
        "| T01 | Rearrangement | 10/10 = 100.0 ± " in report
        and "[" not in report.split("## Tasks")[1].split("## Stage")[0]
    )
    funnel = " → ".join(f"{name} 100.0" for name in run_stage_names(record["runs"]["T01_B_v01"]))
    assert f"| T01 | {funnel} | {funnel} | {funnel} |" in report


def test_tasks_evaluated_separately_give_one_report(tmp_path):
    _, record = _experiment(tmp_path)
    _write_results(tmp_path / "all", record, lambda task, condition, layout: "success" if layout % 2 else "timeout")
    runs = []
    for task in TASKS:
        part = {name: run for name, run in record["runs"].items() if run["task"] == task}
        runs.append(tmp_path / f"{task}_runs.json")
        runs[-1].write_text(json.dumps({**record, "runs": part}))
    main(["--runs", *map(str, runs), "--results", str(tmp_path / "all"), "--out", str(tmp_path / "r"), "--draws", "50"])
    summary = json.loads((tmp_path / "r/summary.json").read_text())
    assert {task: rates["C"]["success_rate"] for task, rates in summary["tasks"].items()} == dict.fromkeys(TASKS, 0.5)
    with pytest.raises(AssertionError, match="occurs in several"):
        main(["--runs", str(runs[0]), str(runs[0]), "--results", str(tmp_path / "all"), "--out", str(tmp_path / "r")])
    only_a = {name: run for name, run in json.loads(runs[0].read_text())["runs"].items() if run["condition"] == "A"}
    runs[0].write_text(json.dumps({**record, "runs": only_a}))
    with pytest.raises(AssertionError, match="same conditions and layouts"):
        main(["--runs", *map(str, runs), "--results", str(tmp_path / "all"), "--out", str(tmp_path / "r")])


def test_reached_stages_count_the_success_once_and_skip_required_steps_of_the_success_sequence():
    def event(sequence, name, index):
        return {"sequence_name": sequence, "predicate_index": index,
                "predicate_name": f"TrueForConsecutiveStepsCfg(predicate=stage_reached(name='{name}'))"}  # fmt: skip

    events = [
        event("stages", "mill_lifted", 0),
        event("success", "pepper_ground_over_pan", 0),
        event("stages", "pepper_ground_over_pan", 1),
        event("success", "success", 1),
        event("stages", "success", 2),
    ]
    assert reached_stages({"events": events}, None) == ["mill_lifted", "pepper_ground_over_pan", "success"]
