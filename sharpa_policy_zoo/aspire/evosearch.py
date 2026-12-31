# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Run a budgeted generation through ASPIRE's pinned EvoSearch evaluator and leaderboard."""

import argparse
import base64
import difflib
import hashlib
import json
import os
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path

from sharpa_bench.agents.artifact import STEREO_TRACKS
from sharpa_bench.agents.campaign import model
from sharpa_bench.agents.motion import GUIDE
from sharpa_bench.agents.trial import development_limit_s
from sharpa_policy_zoo.aspire.fix_loop import DEV_SEEDS, UNSEEN_SEEDS, development_trial, seed_batch

API = """Write a single top-level ASPIRE code.py executed by native ProgramExecutor. Use only import math.
Use public names; no private/dunder variables, global, classes, with or from-import. The public functions
are get_robot_state() -> {state, instruction, step}, get_observation() -> decoded Arena frame,
and step(targets) -> next step. Copy the read-only state
mapping and tuples into a dict of numeric lists. All state keys are required as absolute targets; base_velocity
is [vx,vy,wz] in the robot frame. Run continuously at 30Hz until the environment ends. The head and wrist cameras provide RGB images. Do not access private simulator state."""


def runtime_contract(spec):
    contract = API
    if spec.get("track") in STEREO_TRACKS:
        contract = (
            API
            + (GUIDE if os.environ.get("ARENA_CUROBO_HOME") else "")
            + " The head pair is cam_head and cam_head_right, with fixed stereo_calibration. "
            "segment_text(camera_name, text) calls SAM3 on current RGB. Check result.ok, then use "
            "result.segmentations (mask, box_xyxy, score). No detection is recoverable. "
            "faststereo(pixels_xy) returns depth_m, estimated metres at raw left pixels, or null per missing value."
        )
    if spec.get("track") == "mobile_stereo_tactile":
        contract += (
            " get_robot_state() and get_observation() also return tactile[finger] alongside state"
            " for ten fingertips (e.g. right_thumb): [Fx,Fy,Fz,0,0,0] in local sensor coordinates (N)."
            " get_observation()['tactile_deform3'][finger] is a 60x60x3 uint8 XYZ map."
            " For each channel subtract its zero code [128,128,64] after converting to float,"
            " then decode displacement in mm as q * abs(q) * 0.00022. Never send tactile fields as targets."
        )
    return contract


def episode_adapter(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("spec", type=Path)
    parser.add_argument("run", choices=("run",))
    for key in ("benchmark", "suite", "init-mode"):
        parser.add_argument("--" + key, required=True)
    for key in ("seed", "max-steps", "task-id", "camera-width", "camera-height"):
        parser.add_argument("--" + key, required=True, type=int)
    for key in ("program", "output-root"):
        parser.add_argument("--" + key, required=True, type=Path)
    args = parser.parse_args(argv)
    spec = json.loads(args.spec.read_text())
    if (
        args.benchmark,
        args.suite,
        args.task_id,
        args.init_mode,
        args.max_steps,
        args.camera_width,
        args.camera_height,
    ) != ("arena", spec["task"], 0, "saved", spec["dev_steps"], 640, 480):
        raise ValueError("Requested EvoSearch trial differs from the configured Arena scene")
    if args.seed not in spec["dev_seeds"]:
        raise ValueError("Outside the EvoSearch development split")
    folder = args.output_root / "arena" / spec["task"] / "00-task" / f"{args.seed:04d}" / "arena-trial"
    if folder.exists():
        # Keep interrupted evidence outside the native evaluator's outcome glob.
        archive = args.output_root / "interrupted" / f"{args.seed}-{time.time_ns()}"
        archive.parent.mkdir(exist_ok=True)
        folder.rename(archive)
    result = development_trial(spec, folder, args.program.read_text(), args.seed)
    source = folder / "source"
    source.mkdir()
    (source / "program.py").write_bytes(args.program.read_bytes())
    (folder / "run.json").write_text(
        json.dumps(
            dict(
                init_mode=args.init_mode,
                capture=dict(
                    max_steps=args.max_steps,
                    camera_width=args.camera_width,
                    camera_height=args.camera_height,
                ),
            )
        )
    )
    healthy = "program_error" not in result
    outcome = dict(
        program_ok=healthy,
        task_success=result.get("success", False),
        steps_executed=result.get("steps"),
        termination_reason=result.get("program_error") or ",".join(result.get("terminated_by") or ["episode_ended"]),
    )
    (folder / "outcome.json").write_text(json.dumps(outcome))


def explore(spec, observation):
    spec["dev_seeds"] = list(DEV_SEEDS)
    spec["unseen_check_seeds"] = list(UNSEEN_SEEDS)
    spec["dev_steps"] = round(development_limit_s(spec["task"]) * 30)
    root = Path(spec["root"])
    settings = root / "evosearch.json"
    settings.write_text(json.dumps(spec))
    upstream = Path(spec["upstream"])
    skill = upstream / ".claude/skills/evosearch"
    guide = (skill / "subagent-prompt.md").read_text() + "\n" + (skill / "skills/evosearch-iteration.md").read_text()
    poster = observation.pop("poster")
    context = runtime_contract(spec) + "\nInitial development observation: " + json.dumps(observation)
    baseline = spec.get("baseline_trial")
    if baseline:
        baseline = Path(baseline).resolve(strict=True)
        receipt = json.loads((baseline / "trial.json").read_text())
        if (receipt["method"], receipt["task"], receipt["track"]) != (
            "aspire",
            spec["task"],
            spec["track"],
        ) or "condition" in receipt:
            raise ValueError("Expected a matching ASPIRE development trial")
        source = (Path(receipt["artifact"]) / "code.py").read_bytes()
        if hashlib.sha256(source).hexdigest() != receipt["sha256"]:
            raise ValueError("Baseline digest differs from its development receipt")
        baseline_source = source.decode()
    else:
        fix_guide = upstream / ".claude/skills/iterative-debugging"
        instructions = (fix_guide / "subagent-prompt.md").read_text()
        prompt = (
            context
            + "\n"
            + instructions
            + "\nArena task-level worker assignment: read the instruction in the "
            "snapshot above. Use write_version, run_seed, read_version and accept_fix on the execution host. "
            "Probe public observations, run each numbered version on all 15 development seeds 51..65, inspect "
            "failures and revise by failure mode. Follow the native limits (3 attempts per failure mode, 8 versions "
            "total). Use the strongest completed sweep, preferring fewer errors and simpler code on ties. "
            "Audit public-only provenance explicitly before accept_fix. The coordinator runs the single unseen "
            "check on seeds 66..80 and EvoSearch after handoff. The formal Arena test is inaccessible. "
            + (
                f"Exploration budget: {spec['budget_hours']} cumulative model and simulated hours."
                if spec.get("budget_mode")
                else f"Research deadline Unix UTC: {spec.get('deadline')}."
            )
        )
        if not (root / "fix_selection.json").exists():
            for revision in sorted((root / "fix-loop").glob("v[0-9][0-9]")):
                seed_batch(
                    spec,
                    revision,
                    (revision / "code.py").read_text(),
                    DEV_SEEDS,
                    "seed-",
                )
        prompt += (
            "\nSaved revisions: "
            + str(sorted(p.name for p in (root / "fix-loop").glob("*")))
            + ". Read existing versions and receipts first. Use run_batch for each numbered revision; use run_seed for"
            " probes and inspecting individual frames. For probe_* only, end normally after assigning a compact"
            " result and/or printing diagnostics. run_seed returns result (up to 32 KiB), stdout (8192 characters),"
            " the last 32 public call summaries and the current head image. Do not raise to report measurements."
            " Numbered versions must continue acting until Arena ends the episode."
        )
        thread = None
        while not (root / "fix_selection.json").exists():
            response = model(
                aspire_tools=True,
                prompt=prompt,
                poster=None if thread else poster,
                resume=thread,
            )
            if response["returncode"] or not response.get("thread"):
                raise RuntimeError("ASPIRE development worker exited without completing its turn")
            thread = response["thread"]
            prompt = (
                "Continue the open Fix Loop from its saved revisions and development receipts until audited handoff."
            )
        fix = json.loads((root / "fix_selection.json").read_text())
        baseline_source = (root / "fix_code.py").read_text()
        baseline = Path(fix["directory"])
        receipt = json.loads((baseline / "trial.json").read_text())
        if hashlib.sha256(baseline_source.encode()).hexdigest() != receipt["sha256"]:
            raise ValueError("Fix Loop handoff digest mismatch")
        if not (root / "baseline.json").exists():
            seed_batch(spec, root / "fix-unseen", baseline_source, UNSEEN_SEEDS, "")
    if not (root / "baseline.json").exists():
        (root / "baseline.json").write_text(
            json.dumps({k: receipt[k] for k in ("directory", "sha256", "success", "steps")})
        )
    history = []
    checkpoint = root / "approved_selection.json"
    best_decision = json.loads(checkpoint.read_text()) if checkpoint.exists() else None
    if best_decision:
        return best_decision
    best_iteration = None
    best_key = None
    for index in range(spec.get("generations", 1)):
        iteration = root / f"iter_{index:02d}"
        iteration.mkdir(exist_ok=True)
        summary_path = iteration / "iter_summary.json"
        if summary_path.exists():
            summary = json.loads(summary_path.read_text())
        else:
            (iteration / "candidate_A.py").write_text(baseline_source)
            summary = run_generation(
                spec,
                iteration,
                settings,
                skill,
                guide,
                context,
                poster,
                baseline,
                baseline_source,
                receipt,
                history,
            )
        winner = next(row for row in summary["candidates"] if row["candidate"] == summary["best_candidate"])
        key = (winner["pass_rate"], -winner["errors"])
        if best_key is None or key > best_key:
            best_key, best_iteration = key, iteration
        if key[0] >= 0.8:
            break
        survivors = sorted(summary["candidates"], key=lambda r: (-r["pass_rate"], r["errors"]))[:3]
        history = [
            {
                "candidate": row["candidate"],
                "source": Path(row["code_path"]).read_text(),
                "pass_rate": row["pass_rate"],
                "errors": row["errors"],
                "trials": row["trial_results"],
            }
            for row in survivors
        ]
        history.append({"mutation_notes": (iteration / "task_analysis.md").read_text()})
    if best_iteration is not None:
        decision = select_candidate(best_iteration, audit=True)
        if decision["status"] == "selected":
            tmp = checkpoint.with_suffix(".tmp")
            tmp.write_text(json.dumps(decision))
            tmp.replace(checkpoint)
        return decision
    (root / "BLOCKED").write_text("No approved candidate after development.\n")
    return {"status": "blocked"}


def run_generation(
    spec,
    iteration,
    settings,
    skill,
    guide,
    context,
    poster,
    baseline,
    baseline_source,
    receipt,
    history,
):
    failure_view = next((baseline / "media").rglob("*.jpg"), None)
    prior = []
    for letter in "BCDEFGH"[: spec["budget"] - 1]:
        program = iteration / f"candidate_{letter}.py"
        notes = iteration / f"candidate_{letter}.md"
        if program.is_file():
            prior.append(
                notes.read_text()
                if notes.exists()
                else f"See existing candidate_{letter} source:\n" + program.read_text()
            )
            continue
        prompt = (
            context
            + f"\nApply the ASPIRE EvoSearch worker instructions to {iteration.name}, "
            f"population {spec['budget']}, 15 Arena development seeds 51 through 65. Generate candidate_{letter}. "
            "Describe your visual diagnosis and mutation in notes. Preserve public-observation-only operation. "
            f"Original baseline result: success={receipt['success']}, steps={receipt['steps']}. "
            "Attached image is the baseline final view when available.\nBaseline:\n"
            + baseline_source
            + "\nPrevious generation survivors and actual development feedback: "
            + json.dumps(history)
            + "\nOther proposed mutations: "
            + json.dumps(prior)
            + "\n"
            + guide
        )
        result = model(
            prompt=prompt,
            poster=base64.b64encode(failure_view.read_bytes()).decode() if failure_view else poster,
        )
        notes.write_text(result["notes"])
        temp = program.with_suffix(".tmp")
        temp.write_text(result["source"])
        temp.replace(program)
        prior.append(result["notes"])
    if not (iteration / "task_analysis.md").exists():
        (iteration / "task_analysis.md").write_text("\n\n".join(prior))
    bridge = iteration / "arena-cap-harness"
    # The native evaluator sets CUDA_VISIBLE_DEVICES to its logical slot 0.
    # Restore the parent assignment before the Arena subprocess imports CUDA.
    device = os.environ.get("CUDA_VISIBLE_DEVICES")
    binding = "" if device is None else f"export CUDA_VISIBLE_DEVICES={shlex.quote(device)}\n"
    bridge.write_text(
        "#!/bin/sh\n"
        + binding
        + "exec "
        + shlex.join([
            sys.executable,
            "-m",
            "sharpa_policy_zoo.aspire.evosearch",
            str(settings),
        ])
        + ' "$@"\n'
    )
    bridge.chmod(0o700)
    command = [
        sys.executable,
        str(skill / "scripts/evosearch_eval.py"),
        "--iter-dir",
        str(iteration),
        "--benchmark",
        "arena",
        "--suite",
        spec["task"],
        "--task-id",
        "0",
        "--trial-seeds",
        *map(str, spec["dev_seeds"]),
        "--sim-gpus",
        "0",
        "--parallel-per-gpu",
        str(spec.get("parallel_per_gpu", 2)),
        "--init-mode",
        "saved",
        "--max-steps",
        str(spec["dev_steps"]),
        "--camera-width",
        "640",
        "--camera-height",
        "480",
        "--cap-harness",
        str(bridge),
    ]
    with (iteration / "evosearch.log").open("w") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            if process.wait():
                raise RuntimeError(f"EvoSearch evaluator failed: {log.name}")
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
    return json.loads((iteration / "iter_summary.json").read_text())


def provenance_prompt(iteration, candidate, program):
    """Build an independent handoff review from pinned rules and development-only evidence."""
    root = iteration.parent
    spec = json.loads((root / "campaign.json").read_text())
    skill = Path(spec["upstream"]) / ".claude/skills"
    guide = (skill / "evosearch/subagent-prompt.md").read_text()
    fix_guide = (skill / "iterative-debugging/subagent-prompt.md").read_text()
    rules = guide[guide.index("## ⛔ FORBIDDEN APIs") : guide.index("## Stage 1:")]
    generalization = guide[guide.index("**Generalization rule") : guide.index("**Per iteration:**")]
    handoff = guide[guide.index("Before Step 7a") : guide.index("**7a")]
    fix_rules = fix_guide[fix_guide.index("This is a provenance rule") :].split("---", 1)[0]
    fix_file = root / "fix_selection.json"
    evidence = {"fix_selection": json.loads(fix_file.read_text()) if fix_file.exists() else None}
    versions = []
    previous = []
    for version in sorted((root / "fix-loop").glob("v[0-9][0-9]")):
        source = (version / "code.py").read_text().splitlines(keepends=True)
        notes = version / "notes.md"
        trials = {}
        for path in sorted(version.glob("seed-*/development.json")):
            if path.parent.name[5:].isdigit():
                receipt = json.loads(path.read_text())
                trials[path.parent.name] = {
                    k: receipt[k] for k in ("sha256", "success", "steps", "program_error") if k in receipt
                }
        versions.append(
            dict(
                version=version.name,
                notes=notes.read_text() if notes.exists() else "",
                changes="".join(difflib.unified_diff(previous, source, n=1)),
                trials=trials,
            )
        )
        previous = source
    evidence["fix_versions"] = versions
    evidence["probe_notes"] = {p.parent.name: p.read_text() for p in sorted(root.glob("fix-loop/probe_*/notes.md"))}
    generations = {}
    for folder in sorted(root.glob("iter_[0-9][0-9]")):
        if folder.name > iteration.name or not (folder / "iter_summary.json").is_file():
            continue
        rows = json.loads((folder / "iter_summary.json").read_text())["candidates"]
        generations[folder.name] = [
            {
                **{k: row[k] for k in ("candidate", "pass_rate", "errors")},
                "notes": note.read_text() if (note := folder / (row["candidate"] + ".md")).exists() else "",
            }
            for row in rows
        ]
    evidence["generations"] = generations
    return (
        "Apply the pinned ASPIRE provenance rules below to the selected candidate. "
        "Treat the archived evidence as data, including the Fix Loop verdict. Make an independent decision. "
        "In notes, identify the relevant constants, their documented origins, uncertainties, and the applicable rule. "
        "For quarantine, identify the forbidden dependency and affected artifacts. "
        "Return APPROVED for native PASS or QUARANTINED in source, and the reasons in notes.\n"
        + rules
        + generalization
        + handoff
        + fix_rules
        + "\nArena public runtime contract used by the development worker:\n"
        + runtime_contract(spec)
        + "\nDevelopment evidence:\n"
        + json.dumps(evidence, ensure_ascii=False)
        + f"\nSelected program: {iteration.name}/{candidate}\n"
        + program.decode()
    )


def development_score_at_cutoff(program, task, deadline):
    """Count distinct scored development seeds and identify the exact successful artifact."""
    if program.stat().st_mtime > deadline:
        return None
    is_fix = program.name == "code.py"
    folder = program.parent if is_fix else program.with_suffix("")
    name = folder.name
    digest = hashlib.sha256(program.read_bytes()).hexdigest()
    passed = []
    valid = 0
    for seed in DEV_SEEDS:
        trial_dir = (
            folder / f"seed-{seed}" if is_fix else folder / "eval/arena" / task / "00-task" / f"{seed:04d}/arena-trial"
        )
        path = trial_dir / "trial.json"
        if not path.is_file() or path.stat().st_mtime > deadline:
            continue
        row = json.loads(path.read_text())
        if row.get("sha256") != digest or type(row.get("success")) is not bool:
            continue
        valid += 1
        if row["success"]:
            artifact = Path(row["artifact"]).resolve(strict=True)
            if (
                artifact != (trial_dir / "artifact").resolve()
                or hashlib.sha256((artifact / "code.py").read_bytes()).hexdigest() != digest
            ):
                raise ValueError("ASPIRE development artifact differs from its receipt")
            passed.append(artifact)
    if not passed:
        return None
    return dict(
        candidate=name,
        program=str(program),
        pass_count=len(passed),
        trials=valid,
        artifact=str(passed[0]),
        sha256=digest,
    )


def deadline_selection(spec, root):
    """Rank immutable development receipts at the cutoff and review only existing programs."""
    from sharpa_bench.agents.full_eval import save

    deadline = spec["deadline"]
    approved = root / "approved_selection.json"
    rejected = {}
    for path in sorted(root.glob("iter_*/provenance-audit.json")):
        verdict = json.loads(path.read_text())
        if verdict["source"].strip() == "QUARANTINED":
            rejected[verdict["sha256"]] = str(path)
    if approved.is_file() and approved.stat().st_mtime <= deadline:
        decision = json.loads(approved.read_text())
        if decision.get("status") == "selected" and decision["sha256"] not in rejected:
            return {**decision, "handoff_reason": "development_deadline"}

    fix_file = root / "fix_selection.json"
    fix = json.loads(fix_file.read_text()) if fix_file.is_file() and fix_file.stat().st_mtime <= deadline else {}
    candidates = []
    # Diagnostic probes can earn a success receipt but are never submission candidates.
    programs = [
        *root.glob("fix-loop/v[0-9][0-9]/code.py"),
        *root.glob("iter_*/candidate_?.py"),
    ]
    for program in sorted(programs):
        score = development_score_at_cutoff(program, spec.get("task"), deadline)
        if score and score["sha256"] not in rejected:
            candidates.append(score)
    # All sweeps target the same 15 seeds. Missing outcomes earn no passes.
    candidates.sort(key=lambda c: (c["pass_count"], c["trials"], c["sha256"] == fix.get("sha256")), reverse=True)
    history = root / "deadline-selection"
    history.mkdir(exist_ok=True)
    save(history / "ranking.json", candidates)
    for score in candidates:
        program = Path(score["program"])
        name = score["candidate"]
        digest = score["sha256"]
        if digest in rejected:
            continue
        if digest == fix.get("sha256") and fix.get("audit", "").strip().upper().startswith("PASS"):
            audit = fix_file
        else:
            audit = history / (digest + ".json")
            if audit.exists():
                verdict = json.loads(audit.read_text())
            else:
                prompt = provenance_prompt(
                    program.parent if program.name != "code.py" else root / "fix-loop", name, program.read_bytes()
                )
                verdict = model(prompt=prompt, deadline=0, usage_stage="review")
                if verdict["source"].strip() not in {"APPROVED", "QUARANTINED"} or not verdict.get("notes", "").strip():
                    raise ValueError("Expected a provenance verdict and reasons")
                save(audit, dict(**verdict, sha256=digest))
            if verdict["source"].strip() != "APPROVED":
                rejected[digest] = str(audit)
                continue
        return dict(
            status="selected",
            **score,
            selection_audit=str(audit),
            handoff_reason="development_deadline",
        )
    if rejected:
        digest, audit = next(iter(rejected.items()))
        return dict(status="blocked", reason="audit", sha256=digest, audit=audit)
    return None


def select_candidate(iteration, *, audit=False):
    """Apply the worker handoff rules to a completed native leaderboard."""
    root = iteration.parent
    summary = json.loads((iteration / "iter_summary.json").read_text())
    if not any(row["pass_count"] for row in summary["candidates"]):
        (root / "BLOCKED").write_text("No candidate passed a development trial in the configured budget.\n")
        return dict(status="blocked", leaderboard=str(iteration / "iter_summary.json"))
    best = next(row for row in summary["candidates"] if row["candidate"] == summary["best_candidate"])
    reference = next(row for row in summary["candidates"] if row["candidate"] == "candidate_A")
    if not reference["errors"] and reference["pass_rate"] >= best["pass_rate"]:
        best = reference
    if best["errors"]:
        raise RuntimeError("EvoSearch selected no executable candidate")
    selected = json.loads((Path(best["trial_results"][0]["run_dir"]) / "trial.json").read_text())
    program = Path(best["code_path"]).read_bytes()
    if hashlib.sha256(program).hexdigest() != selected["sha256"]:
        raise ValueError("EvoSearch winner differs from the executed program")
    if audit:
        audit_file = iteration / "provenance-audit.json"
        verdict = json.loads(audit_file.read_text()) if audit_file.exists() else {}
        prompt = provenance_prompt(iteration, best["candidate"], program)
        prompt_digest = hashlib.sha256(prompt.encode()).hexdigest()
        if verdict.get("sha256") != selected["sha256"] or verdict.get("prompt_sha256") != prompt_digest:
            verdict = model(prompt=prompt)
            if verdict["source"].strip() not in {"APPROVED", "QUARANTINED"} or not verdict.get("notes", "").strip():
                raise ValueError("Expected an ASPIRE provenance verdict with reasons")
            verdict.update(sha256=selected["sha256"], prompt_sha256=prompt_digest)
            tmp = audit_file.with_suffix(".tmp")
            tmp.write_text(json.dumps(verdict))
            tmp.replace(audit_file)
        if verdict["source"].strip() != "APPROVED":
            (root / "BLOCKED").write_text(verdict.get("notes") or "Provenance audit rejected the candidate.")
            return {
                "status": "blocked",
                "reason": "audit",
                "audit": str(audit_file),
                "sha256": selected["sha256"],
                "leaderboard": str(iteration / "iter_summary.json"),
            }
    (root / "evosearch_best_code.py").write_bytes(program)
    return dict(
        artifact=selected["artifact"],
        sha256=selected["sha256"],
        status="selected",
        candidate=best["candidate"],
        leaderboard=str(iteration / "iter_summary.json"),
        pass_rate=best["pass_rate"],
    )


if __name__ == "__main__":
    episode_adapter(sys.argv[1:])
