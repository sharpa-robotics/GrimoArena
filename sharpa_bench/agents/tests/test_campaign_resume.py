# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Recover a development handoff without a simulator or model service."""

import hashlib
import io
import json
import os
import sys
import time
import types

import pytest

from sharpa_bench.agents import campaign, full_eval, model_client
from sharpa_bench.agents.artifact import freeze
from sharpa_policy_zoo.aspire import evosearch


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def resume(monkeypatch, spec):
    monkeypatch.setattr(
        campaign.sys,
        "stdin",
        io.StringIO(json.dumps({**spec, "resume_fix_loop": True})),
    )
    campaign.main()


@pytest.mark.parametrize(("quarantine", "first_passes"), [(False, 13), (True, 13), (True, 9)])
def test_resume_leaderboard_then_frozen_selection(tmp_path, monkeypatch, quarantine, first_passes):
    root = tmp_path / "aspire-1"
    spec = dict(
        root=str(root),
        method="aspire",
        version="v4.1.0",
        task="T21",
        track="mobile",
        upstream=str(tmp_path / "upstream"),
        generations=5,
    )
    write(
        root / "campaign.json",
        dict(**spec, started_at=time.time(), deadline=time.time() + 3600),
    )
    for guide in (
        "evosearch/subagent-prompt.md",
        "evosearch/skills/evosearch-iteration.md",
        "iterative-debugging/subagent-prompt.md",
    ):
        path = tmp_path / "upstream/.claude/skills" / guide
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            "## ⛔ FORBIDDEN APIs\nnative rules\n## Stage 1:\n**Generalization rule\n**Per iteration:**\nBefore Step"
            " 7a\n**7a\nThis is a provenance rule\n---"
        )
    write(root / "observation/observation.json", {})
    (root / "observation/head.jpg").write_bytes(b"frame")
    it = root / "iter_00"
    it.mkdir()
    rows = []
    for name, passes in (("candidate_A", 5), ("candidate_B", first_passes)):
        source = it / f"{name}.py"
        source.write_text(f"# {name}\npass")
        trial = it / name
        trial.mkdir()
        artifact = trial / "artifact"
        manifest = freeze(source, artifact, "aspire", "mobile", "T21")
        receipt = dict(
            directory=str(trial),
            artifact=str(artifact),
            sha256=manifest["sha256"],
            success=True,
            steps=5,
        )
        write(trial / "trial.json", receipt)
        rows.append(
            dict(
                candidate=name,
                pass_count=passes,
                pass_rate=passes / 15,
                errors=0,
                code_path=str(source),
                trial_results=[{"run_dir": str(trial)}],
            )
        )
        if name == "candidate_A":
            write(root / "fix_selection.json", dict(**receipt, pass_count=passes))
            (root / "fix_code.py").write_bytes(source.read_bytes())
            write(root / "baseline.json", receipt)
    write(it / "iter_summary.json", dict(candidates=rows, best_candidate="candidate_B"))
    if first_passes < 12:
        (it / "task_analysis.md").write_text("Saved mutation notes")
        second = root / "iter_01"
        second_rows = [
            dict(row, pass_count=12, pass_rate=0.8) if row["candidate"] == "candidate_B" else row for row in rows
        ]
        write(
            second / "iter_summary.json",
            dict(candidates=second_rows, best_candidate="candidate_B"),
        )
    monkeypatch.setattr(evosearch, "run_generation", lambda *a: pytest.fail("repeated generation"))
    monkeypatch.setattr(evosearch, "seed_batch", lambda *a: pytest.fail("repeated seed sweep"))
    version = root / "fix-loop/v00"
    version.mkdir(parents=True)
    (version / "code.py").write_text("example revision")
    (version / "notes.md").write_text("original mutation evidence")
    fix = root / "fix_selection.json"
    write(fix, {**json.loads(fix.read_text()), "audit": "archived Fix Loop assessment"})
    write(root / "evaluation/private.json", {"secret": "forbidden-test-evidence"})

    def review(*, prompt):
        assert all(
            piece in prompt
            for piece in (
                "native rules",
                "public runtime contract",
                "get_observation",
                "archived Fix Loop assessment",
                "original mutation evidence",
                "example revision",
                "# candidate_B",
            )
        )
        assert "forbidden-test-evidence" not in prompt
        return {"source": "QUARANTINED" if quarantine else "APPROVED", "notes": "reviewed"}

    monkeypatch.setattr(evosearch, "model", review)
    calls = []

    def score(spec, selection):
        calls.append(selection["sha256"])
        if len(calls) == 1:
            raise ConnectionError("interrupted after freeze")
        return dict(status="complete", sha256=calls[-1])

    monkeypatch.setattr(full_eval, "evaluate", score)
    if quarantine:
        resume(monkeypatch, spec)
        assert json.loads((root / "outcome.json").read_text()) == {
            "status": "blocked",
            "episodes": 0,
        }
        final_iteration = "iter_01" if first_passes < 12 else "iter_00"
        assert (root / final_iteration / "provenance-audit.json").exists()
        assert len(list(root.glob("iter_*/provenance-audit.json"))) == 1
        assert not calls and not (root / ("iter_02" if first_passes < 12 else "iter_01")).exists()
        return
    with pytest.raises(ConnectionError):
        resume(monkeypatch, spec)
    original = (root / "selection.json").read_bytes()
    assert json.loads(original)["candidate"] == "candidate_B"
    monkeypatch.setattr(evosearch, "explore", lambda *a: pytest.fail("reselected frozen program"))
    resume(monkeypatch, spec)
    resume(monkeypatch, spec)
    assert calls == [receipt["sha256"]] * 2
    assert (root / "selection.json").read_bytes() == original


def test_resume_expired_budget_uses_predeadline_checkpoint(tmp_path, monkeypatch):
    deadline = time.time() - 100
    spec = dict(root=str(tmp_path), method="aspire", version="v4.1.0")
    write(
        tmp_path / "campaign.json",
        dict(**spec, deadline=deadline, started_at=deadline - 3600),
    )
    checkpoint = tmp_path / "approved_selection.json"
    write(checkpoint, dict(status="selected", sha256="before", artifact="frozen"))
    os.utime(checkpoint, (deadline - 10, deadline - 10))
    write(tmp_path / "fix_selection.json", dict(pass_count=15, sha256="unaudited"))
    monkeypatch.setattr(full_eval, "evaluate", lambda spec, s: dict(sha256=s["sha256"]))
    resume(monkeypatch, spec)
    assert json.loads((tmp_path / "selection.json").read_text())["sha256"] == "before"


def test_stopped_run_is_terminal(tmp_path, monkeypatch):
    spec = dict(root=str(tmp_path), method="rax", version="v4.1.0")
    write(tmp_path / "campaign.json", spec)
    write(tmp_path / "outcome.json", dict(stopped_at="2026-12-10T02:39:00Z"))
    monkeypatch.setattr(full_eval, "evaluate", lambda *a: pytest.fail("restarted stopped run"))
    resume(monkeypatch, spec)
    assert not (tmp_path / "selection.json").exists()


@pytest.mark.parametrize("tamper", [False, True])
def test_rax_recovers_only_matching_submitted_rehearsal(tmp_path, monkeypatch, tamper):
    from sharpa_policy_zoo.rax import research

    spec = dict(root=str(tmp_path), method="rax", version="v4.1.0", upstream=str(tmp_path))
    write(tmp_path / "campaign.json", spec)
    trial = tmp_path / "rehearsal-02"
    source = b"def main(ctx): pass"
    digest = hashlib.sha256(source).hexdigest()
    payload = dict(files={"controller.py": digest}, runtime_sha256="runtime")
    manifest_digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    submitted = dict(bundle="registered", sha256=manifest_digest, at=time.time())
    bundle = tmp_path / "research/bundles/b"
    bundle.mkdir(parents=True)
    (bundle / "controller.py").write_bytes(source)
    storage = types.ModuleType("services.controller.storage")

    def verify(folder, manifest):
        assert folder == bundle
        assert manifest["files"]["controller.py"] == hashlib.sha256((folder / "controller.py").read_bytes()).hexdigest()

    storage.verify = verify
    monkeypatch.setitem(sys.modules, "services.controller.storage", storage)
    write(
        tmp_path / "research/state.json",
        dict(
            submission=submitted,
            bundles={"registered": dict(**payload, directory="b", sha256=manifest_digest)},
            results=[dict(**submitted, mode="rehearsal", trial=str(trial))],
        ),
    )
    artifact = trial / "artifact"
    artifact.mkdir(parents=True)
    (artifact / "controller.py").write_bytes(b"changed" if tamper else source)
    write(trial / "trial.json", dict(artifact=str(artifact), sha256=digest))
    monkeypatch.setattr(research, "explore", lambda *_: pytest.fail("restarted RAX"))
    monkeypatch.setattr(full_eval, "evaluate", lambda spec, s: dict(sha256=s["sha256"]))
    if tamper:
        with pytest.raises(ValueError, match="differs"):
            resume(monkeypatch, spec)
        assert not (tmp_path / "selection.json").exists()
        assert not (tmp_path / "outcome.json").exists()
    else:
        resume(monkeypatch, spec)
        assert json.loads((tmp_path / "selection.json").read_text())["native_submission"] == submitted


def test_parallel_run_ids_keep_exclusive_resume_and_respect_version_lock(tmp_path):
    import fcntl

    with (
        full_eval.run_lock(tmp_path / "rax-t21-1"),
        full_eval.run_lock(tmp_path / "aspire-t21-1"),
    ):
        with pytest.raises(BlockingIOError), full_eval.run_lock(tmp_path / "rax-t21-1"):
            pass
    with (tmp_path / ".active.lock").open("a") as old_campaign:
        fcntl.flock(old_campaign, fcntl.LOCK_EX)
        with pytest.raises(BlockingIOError), full_eval.run_lock(tmp_path / "rax-t21-1"):
            pass


@pytest.mark.parametrize("quarantined", [False, True])
def test_expiry_cannot_promote_fix_loop(tmp_path, monkeypatch, quarantined):
    deadline = time.time() - 10
    spec = dict(root=str(tmp_path), method="aspire", version="v4.1.0")
    write(tmp_path / "campaign.json", dict(**spec, deadline=deadline))
    write(tmp_path / "fix_selection.json", dict(pass_count=15, sha256="baseline"))
    if quarantined:
        write(
            tmp_path / "iter_00/provenance-audit.json",
            dict(source="QUARANTINED", sha256="baseline"),
        )
    monkeypatch.setattr(full_eval, "evaluate", lambda *a: pytest.fail("scored without approval"))
    resume(monkeypatch, spec)
    assert json.loads((tmp_path / "outcome.json").read_text())["status"] == (
        "blocked" if quarantined else "no_submission"
    )


def test_cutoff_excludes_successful_probes(tmp_path, monkeypatch):
    spec = {"task": "T05", "deadline": time.time() + 100}
    monkeypatch.setattr(evosearch, "model", lambda **kw: pytest.fail("unexpected review"))
    for version in ("probe_landing", "v00"):
        folder = tmp_path / "fix-loop" / version
        folder.mkdir(parents=True)
        source = folder / "code.py"
        source.write_text(f"# {version}\npass")
        for seed in [51, 58] if version == "probe_landing" else [51]:
            trial = folder / f"seed-{seed}"
            trial.mkdir()
            artifact = trial / "artifact"
            digest = freeze(source, artifact, "aspire", "mobile_stereo", "T05")["sha256"]
            write(trial / "trial.json", dict(success=True, artifact=str(artifact), sha256=digest))
        if version == "probe_landing":
            assert evosearch.deadline_selection(spec, tmp_path) is None

    write(tmp_path / "fix_selection.json", dict(sha256=digest, audit="PASS"))
    assert evosearch.deadline_selection(spec, tmp_path)["candidate"] == "v00"
    ranking = json.loads((tmp_path / "deadline-selection/ranking.json").read_text())
    assert [row["candidate"] for row in ranking] == ["v00"]


def test_cutoff_ranks_successful_programs_and_skips_quarantine(tmp_path, monkeypatch):
    spec = {"task": "T21", "deadline": time.time() + 100}
    it = tmp_path / "iter_00"
    it.mkdir()
    for index, name in enumerate(("A", "B"), 1):
        source = it / f"candidate_{name}.py"
        source.write_text(f"# {name}\npass")
        for seed in range(51, 51 + index):
            trial = it / f"candidate_{name}/eval/arena/T21/00-task/{seed:04d}/arena-trial"
            trial.mkdir(parents=True)
            artifact = trial / "artifact"
            digest = freeze(source, artifact, "aspire", "mobile", "T21")["sha256"]
            write(trial / "trial.json", dict(success=True, artifact=str(artifact), sha256=digest))
    monkeypatch.setattr(evosearch, "provenance_prompt", lambda it, name, code: name)
    calls = []

    def review(prompt, **options):
        calls.append(prompt)
        return dict(source="QUARANTINED" if prompt == "candidate_B" else "APPROVED", notes="reviewed")

    monkeypatch.setattr(evosearch, "model", review)
    result = evosearch.deadline_selection(spec, tmp_path)
    assert result["candidate"] == "candidate_A"
    assert calls == ["candidate_B", "candidate_A"]
    assert evosearch.deadline_selection(spec, tmp_path) == result
    assert len(calls) == 2


def test_interrupted_client_receipt_counts_only_this_call(tmp_path, monkeypatch):
    from sharpa_bench.agents.model_client import session_receipt

    thread = "0c7a1ad1-1111-4111-8111-bbeb90e7e928"
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    path = tmp_path / "sessions" / ("rollout-test-" + thread + ".jsonl")
    path.parent.mkdir()
    with path.open("w") as log:
        for second, total in ((10, 100), (20, 160)):
            usage = dict(input_tokens=total, cached_input_tokens=total - 20, output_tokens=total // 10)
            log.write(
                json.dumps(
                    dict(
                        timestamp=f"1970-01-01T00:00:{second}Z",
                        payload=dict(type="token_count", info=dict(total_token_usage=usage)),
                    )
                )
                + "\n"
            )
    assert session_receipt(thread, 15, True) == dict(
        timestamp=20, usage=dict(input_tokens=60, cached_input_tokens=60, output_tokens=6, cache_write_input_tokens=0)
    )
    assert session_receipt(thread, 1, True) is None


def test_aspire_delivery_contract_keeps_file_writes_on_coordinator():
    request = dict(model="gpt-6.3-astra", reasoning_effort="xhigh")
    original = model_client.model_options(request)
    assert model_client.model_options(dict(request, policy="rax", mcp=["ssh"])) == original
    for tools in (False, True):
        options = model_client.model_options(dict(request, policy="aspire", mcp=tools))
        assert options[:-2] == original
        assert options[-2] == "-c"
        key, value = options[-1].split("=", 1)
        assert key == "developer_instructions"
        contract = json.loads(value)
        assert "Never edit files" in contract
        assert ("write_version" in contract) == tools
        assert ("APPROVED or QUARANTINED" in contract) != tools
        assert ("complete Python source" in contract) != tools


@pytest.mark.parametrize("method", ["rax", "aspire"])
@pytest.mark.parametrize("track", ["mobile_stereo", "mobile_stereo_tactile"])
@pytest.mark.parametrize("enabled", [False, True])
def test_explore_only_and_portable_evaluation(tmp_path, monkeypatch, method, track, enabled):
    from sharpa_bench import launch
    from sharpa_bench.agents.artifact import ENTRYPOINTS, curobo_environment

    monkeypatch.setenv("ARENA_CUROBO_HOME", str(tmp_path))
    monkeypatch.delenv("ARENA_CUROBO_PYTHON", raising=False)
    for filename in ("robot.json", "upper.urdf"):
        (tmp_path / filename).touch()
    source = tmp_path / "source.py"
    source.write_text("pass\n")
    artifact = tmp_path / "portable"
    with curobo_environment(track, enabled):
        manifest = freeze(source, artifact, method, track, "T21")
    assert manifest["curobo"] is enabled
    digest = manifest["sha256"]
    root = tmp_path / "development"
    spec = dict(root=str(root), method=method, version="example", explore_only=True, track=track, curobo=enabled)
    write(root / "campaign.json", spec)
    write(root / "selection.json", dict(artifact=str(artifact), sha256=digest))
    calls = []

    def score(config, selection):
        assert bool(os.getenv("ARENA_CUROBO_HOME")) is config["curobo"] is enabled
        calls.append((config, selection))
        return dict(status="complete", sha256=selection["sha256"])

    monkeypatch.setattr(full_eval, "evaluate", score)
    resume(monkeypatch, spec)
    assert not calls and not (root / "outcome.json").exists()
    out = tmp_path / "formal"
    command = [
        "evaluate-agent",
        "--artifact",
        str(artifact),
        "--sha256",
        digest,
        "--out",
        str(out),
        "--env-dir",
        str(tmp_path),
        "--hdr-dir",
        str(tmp_path),
        "--floor-dir",
        str(tmp_path),
    ]
    wrong = command if enabled else [*command, "--enable-curobo"]
    with pytest.raises(ValueError, match="cuRobo"):
        launch.main(wrong)
    assert not out.exists()
    if enabled:
        command = [*command, "--enable-curobo"]
    launch.main(command)
    assert os.getenv("ARENA_CUROBO_HOME") == str(tmp_path)
    config, selected = calls[0]
    assert (config["method"], config["task"], config["track"]) == (method, "T21", track)
    assert selected == {"artifact": str(artifact), "sha256": digest}
    assert json.loads((out / "outcome.json").read_text())["sha256"] == digest
    with pytest.raises(FileExistsError):
        launch.main(command)
    launch.main([*command, "--resume"])
    with pytest.raises(ValueError, match="same artifact"):
        launch.main([*command, "--resume", "--dynamic-latency"])
    with pytest.raises(ValueError, match="same artifact"):
        launch.main([*command, "--resume", "--floor-dir", str(out)])
    with pytest.raises(ValueError, match="cuRobo"):
        launch.main([*wrong, "--resume"])
    launch.main([*command, "--out", str(tmp_path / "dynamic"), "--dynamic-latency"])
    assert calls.pop()[0]["dynamic_latency"] is True
    (artifact / ENTRYPOINTS[method]).write_text("pass # changed")
    with pytest.raises(ValueError, match="identity mismatch"):
        launch.main([*command, "--resume"])
    assert len(calls) == 2


@pytest.mark.parametrize("method", ["rax", "aspire"])
@pytest.mark.parametrize("track", ["mobile_stereo", "mobile_stereo_tactile"])
@pytest.mark.parametrize("enabled", [False, True])
def test_curobo_exploration_and_tool_server(tmp_path, monkeypatch, method, track, enabled):
    from unittest.mock import MagicMock

    from sharpa_bench import launch
    from sharpa_bench.agents import explore
    from sharpa_policy_zoo.aspire import fix_loop
    from sharpa_policy_zoo.rax import research

    host = fix_loop if method == "aspire" else research
    monkeypatch.setenv("ARENA_CUROBO_HOME", str(tmp_path))
    monkeypatch.delenv("ARENA_CUROBO_PYTHON", raising=False)
    for filename in ("robot.json", "upper.urdf"):
        (tmp_path / filename).touch()
    monkeypatch.setattr(explore, "authorize", lambda *_: None)
    remote = MagicMock()
    remote.wait.return_value = 0
    monkeypatch.setattr(explore.subprocess, "Popen", lambda *a, **kw: remote)
    remote.__enter__.return_value = remote
    command = [
        "explore",
        method,
        "--task",
        "T21",
        "--execution-host",
        "gpu",
        "--remote-arena",
        str(tmp_path),
        "--remote-root",
        str(tmp_path),
        "--track",
        track,
    ]
    launch.main(command + (["--enable-curobo"] if enabled else []))
    spec = json.loads(remote.stdin.write.call_args.args[0])
    assert spec["track"] == track
    assert spec["curobo"] is enabled
    write(tmp_path / "campaign.json", spec)
    seen = []
    monkeypatch.setattr(campaign, "run", lambda spec: seen.append(bool(os.getenv("ARENA_CUROBO_HOME"))))
    monkeypatch.setattr(campaign.sys, "stdin", io.StringIO(json.dumps(spec)))
    campaign.main()
    monkeypatch.setattr(host, "_serve", lambda *_: seen.append(bool(os.getenv("ARENA_CUROBO_HOME"))))
    host.serve(tmp_path)
    assert seen == [enabled, enabled]
    assert os.environ["ARENA_CUROBO_HOME"] == str(tmp_path)


def test_curobo_requires_stereo_and_configured_runtime(monkeypatch):
    from sharpa_bench.agents.artifact import check_curobo, curobo_environment

    monkeypatch.delenv("ARENA_CUROBO_HOME", raising=False)
    for track, reason in (("mobile", "mobile_stereo"), ("mobile_stereo", "ARENA_CUROBO_HOME")):
        with pytest.raises(ValueError, match=reason), curobo_environment(track, True):
            pytest.fail("invalid configuration accepted")
    with pytest.raises(ValueError, match="lacks the boolean curobo field"):
        check_curobo({}, False)
    with pytest.raises(ValueError, match="cuRobo mismatch"):
        check_curobo({"curobo": True}, False)
    check_curobo({"curobo": False}, False)
