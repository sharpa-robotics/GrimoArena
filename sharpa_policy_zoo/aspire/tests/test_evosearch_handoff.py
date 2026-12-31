# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Check the boundary between a native EvoSearch handoff and a blocked search."""

import hashlib
import json

import pytest

from sharpa_policy_zoo.aspire.evosearch import select_candidate


@pytest.mark.parametrize(
    ("rates", "winner", "status"),
    [((0, 0), "candidate_A", "blocked"), ((0, 1), "candidate_B", "selected"), ((1, 1), "candidate_A", "selected")],
)
def test_handoff_uses_native_leader_and_baseline_tie(tmp_path, rates, winner, status):
    iteration = tmp_path / "iter_00"
    iteration.mkdir()
    rows = []
    for name, rate in zip(("candidate_A", "candidate_B"), rates):
        run = iteration / name
        run.mkdir()
        code = run / "code.py"
        code.write_text(f"# {name}\n")
        digest = hashlib.sha256(code.read_bytes()).hexdigest()
        (run / "trial.json").write_text(json.dumps({"artifact": str(run), "sha256": digest}))
        rows.append(
            dict(
                candidate=name,
                errors=0,
                pass_count=rate,
                pass_rate=rate,
                code_path=str(code),
                trial_results=[{"run_dir": str(run)}],
            )
        )
    (iteration / "iter_summary.json").write_text(json.dumps({"candidates": rows, "best_candidate": winner}))
    decision = select_candidate(iteration)
    if status == "selected":
        assert decision["candidate"] == winner
    else:
        assert not {"candidate", "artifact", "sha256"}.intersection(decision)
    assert decision["status"] == status
    assert (tmp_path / "BLOCKED").exists() == (status == "blocked")
    assert (tmp_path / "evosearch_best_code.py").exists() == (status == "selected")


def test_old_blocked_request_cannot_start_evaluation(tmp_path):
    from sharpa_bench.agents.full_eval import evaluate

    result = evaluate({"root": str(tmp_path), "score_blocked_candidate": True}, {"status": "blocked", "sha256": "old"})
    assert result["status"] == "blocked" and result["episodes"] == 0
    assert not list(tmp_path.iterdir())


def test_development_oom_retries_identical_seed_once(tmp_path, monkeypatch):
    from sharpa_policy_zoo.aspire import fix_loop

    folder = tmp_path / "trial"
    calls = []

    def simulate(spec, path, *, source, seed):
        path.mkdir()
        calls.append((source, seed))
        if len(calls) == 1:
            (path / "policy.log").write_text("CUDA out of memory.")
            return {"program_error": "worker stopped"}
        return {"success": False}

    monkeypatch.setenv("ARENA_ASPIRE_OOM_FALLBACK", "1")
    monkeypatch.setattr(fix_loop, "trial", simulate)
    assert fix_loop.development_trial({"root": tmp_path}, folder, "pass", 51) == {"success": False}
    assert calls == [("pass", 51)] * 2
    assert len(list((tmp_path / "interrupted").glob("*/policy.log"))) == 1
    with fix_loop.development_slot(tmp_path) as limit:
        assert limit == 2


def test_ordinary_program_error_does_not_change_concurrency(tmp_path, monkeypatch):
    from sharpa_policy_zoo.aspire import fix_loop

    monkeypatch.setenv("ARENA_ASPIRE_OOM_FALLBACK", "1")
    error = {"program_error": "KeyError"}
    monkeypatch.setattr(fix_loop, "trial", lambda *args, **kwargs: error)
    assert fix_loop.development_trial({"root": tmp_path}, tmp_path / "trial", "pass", 51) == error
    assert not (tmp_path / "gpu_oom.json").exists()
