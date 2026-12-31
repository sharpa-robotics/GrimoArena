# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""CPU tests of the stored-evaluation metadata and of the per-layout video names of the Grimo experiment."""

import json
from pathlib import Path

import pytest

from projects.grimo.evaluation import eval_store
from projects.grimo.evaluation.eval_setting import setting_path
from projects.grimo.evaluation.grimo_eval import setting_experiment
from projects.grimo.evaluation.grimo_report import markdown_report
from projects.grimo.evaluation.inference_latency import inference_latency_s


def _rows(outcomes):
    return [
        {"task": "T21", "condition": "A", "layout": layout, "outcome": outcome}
        for layout, outcome in enumerate(outcomes)
    ]


def _summary():
    return {"conditions": {"A": {"task_macro": {"value": 0.5, "ci95": [0.1, 0.9]}}}}


def _start(eval_dir, monkeypatch, dirty=False):
    monkeypatch.setattr(eval_store, "arena_version", lambda: {"commit": "abc", "dirty": dirty})
    return eval_store.start(
        eval_dir,
        "pi0",
        "run",
        100,
        "/ckpt/100",
        "h50",
        {"exec_horizon": 50},
        "mobile",
        "grimo24_v1",
        ["A"],
        2,
        [0],
        0.149,
    )


def test_fingerprint_of_the_public_setting_does_not_change():
    assert eval_store.setting_fingerprint("grimo24_v1") == "ebdcfcb17ba3984e"


def test_a_setting_given_as_a_file_has_a_fingerprint(tmp_path):
    copy = tmp_path / "grimo24_v1.yaml"
    copy.write_bytes(setting_path("grimo24_v1").read_bytes())
    assert eval_store.setting_fingerprint(str(copy)) == eval_store.setting_fingerprint("grimo24_v1")


def test_only_a_part_of_the_setting_gets_a_scope_suffix():
    tasks = eval_store.all_tasks()
    assert len(tasks) == 24
    for selection in ([], [], None), (tasks, ["C", "B", "A"], 50):
        assert eval_store.scope_suffix("grimo24_v1", *selection) == ""
    assert eval_store.scope_suffix("grimo24_v1", ["T21", "T01"], ["A"], 5) == "_T01-T21_A_layouts5"


def test_finish_adds_media_and_registers_a_complete_evaluation(tmp_path, monkeypatch):
    eval_dir = tmp_path / "evals" / "pi0" / "run" / "grimo24_v1_step100_h50"
    record = _start(eval_dir, monkeypatch)
    assert record["status"] == "running" and record["layouts"] == 2 and record["conditions"] == ["A"]
    (eval_dir / "media/T21/A").mkdir(parents=True)
    (eval_dir / "media/T21/A/000.mp4").write_bytes(b"")
    (eval_dir / "media/T21/A/000.jpg").write_bytes(b"")
    (eval_dir / "episodes.json").write_text(json.dumps(_rows(["success", "timeout"])))
    (eval_dir / "summary.json").write_text(json.dumps(_summary()))

    record = eval_store.finish(eval_dir)

    assert record["status"] == "complete" and record["episodes"] == 2 and record["invalid"] == 0
    rows = json.loads((eval_dir / "episodes.json").read_text())
    assert rows[0]["video"] == "media/T21/A/000.mp4" and rows[0]["poster"] == "media/T21/A/000.jpg"
    assert rows[1]["video"] is None
    [line] = (tmp_path / "evals" / "index.jsonl").read_text().splitlines()
    entry = json.loads(line)
    assert entry["path"] == "pi0/run/grimo24_v1_step100_h50"
    assert entry["inference_latency_s"] == record["inference_latency_s"] == 0.149
    assert entry["full_setting"] is record["full_setting"] is False and entry["layouts"] == 2
    assert entry["tasks"] == record["tasks"] == eval_store.all_tasks()
    assert entry["sr"]["A"]["value"] == 0.5 and entry["fingerprint"] == record["setting"]["fingerprint"]


def test_finish_keeps_running_with_invalid_episodes_or_dirty_code(tmp_path, monkeypatch):
    for dirty, outcomes in ((False, ["success", "invalid"]), (True, ["success", "timeout"])):
        eval_dir = tmp_path / str(dirty) / "pi0" / "run" / "grimo24_v1_step100_h50"
        _start(eval_dir, monkeypatch, dirty=dirty)
        (eval_dir / "episodes.json").write_text(json.dumps(_rows(outcomes)))
        (eval_dir / "summary.json").write_text(json.dumps(_summary()))
        assert eval_store.finish(eval_dir)["status"] == "running"
        assert not (tmp_path / str(dirty) / "index.jsonl").exists()


def test_setting_experiment_names_videos_by_task_condition_and_layout(tmp_path):
    config, record = setting_experiment(
        "grimo24_v1", ["A"], 3, None, tmp_path, "mobile", ["T21"], "localhost", 8000, 2, str(tmp_path / "media")
    )
    stems = [run["policy"]["episode_stems"] for run in config["runs"].values()]
    assert stems == [["T21/A/000", "T21/A/001"], ["T21/A/002"]]
    assert {run["policy"]["output_dir"] for run in config["runs"].values()} == {str(tmp_path / "media")}


def test_setting_experiment_passes_the_inference_latency_to_every_run(tmp_path):
    config, record = setting_experiment(
        "grimo24_v1", ["A"], 3, None, tmp_path, "mobile", ["T21"], "localhost", 8000, 2, "", inference_latency_s=0.174
    )
    assert record["inference_latency_s"] == 0.174
    assert [run["policy"]["inference_latency_s"] for run in config["runs"].values()] == [0.174, 0.174]


@pytest.mark.parametrize("options", [{}, {"inference_latency_s": 0.174}, {"dynamic_latency": True}])
def test_only_a_running_simulation_doubles_the_time_limits(tmp_path, options):
    _, record = setting_experiment(
        "grimo24_v1", ["A"], 2, None, tmp_path, "mobile", ["T01", "T21"], "localhost", 8000, 2, "", **options
    )
    for run in record["runs"].values():
        limits = record["setting"]["time_limits"][run["task"]]
        expected = {"episode_length_s": limits["limit_s"]}
        if options:
            expected = {
                "episode_length_s": {"T01": 190.0, "T21": 140.0}[run["task"]],
                "no_progress_s": limits["limit_s"],
            }
        scene_task = json.loads(Path(run["scene_config"]).read_text())["task"]
        for values in (run, scene_task):
            assert {key: values[key] for key in ("episode_length_s", "no_progress_s") if key in values} == expected


@pytest.mark.parametrize(
    "latency, text", [(0.0, "pauses during inference"), (0.174, "holds its last targets for 0.174 s")]
)
def test_report_states_how_inference_time_counts(latency, text):
    summary = {"setting": "grimo24_v1", "layouts": 1, "inference_latency_s": latency}
    summary.update(tasks={}, conditions={}, categories={})
    assert text in markdown_report(summary, {"categories": {}}, [])


def test_inference_latency_needs_a_measurement():
    assert inference_latency_s("pi0") > 0
    with pytest.raises(AssertionError, match="No inference latency for 'unmeasured'"):
        inference_latency_s("unmeasured")
