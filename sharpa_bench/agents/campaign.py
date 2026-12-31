# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Remote campaign utilities. The held-out evaluator runs after the method exits."""

import base64
import json
import os
import signal
import sys
import time
import uuid
from argparse import Namespace
from pathlib import Path

from sharpa_bench.agents.artifact import curobo_environment
from sharpa_bench.agents.trial import run as run_trial


def model(**request):
    stage = request.pop("usage_stage", None) or (
        "rax" if os.environ["ARENA_METHOD"] == "rax" else "fix" if request.get("aspire_tools") else "evo"
    )
    ledger = Path(os.environ["ARENA_RUN_DIR"]) / "model_usage.jsonl"
    call = {"stage": stage, "call_id": uuid.uuid4().hex}

    def log_usage(**fields):
        with ledger.open("a") as stream:
            stream.write(json.dumps({**call, "timestamp": time.time(), **fields}) + "\n")

    if effort := os.environ.get("ARENA_MODEL_REASONING_EFFORT"):
        request["reasoning_effort"] = effort
    log_usage(status="requested")
    print(
        json.dumps({
            "event": "model",
            "call_id": call["call_id"],
            "usage_stage": stage,
            "deadline": float(os.environ.get("ARENA_RESEARCH_DEADLINE", 0)),
            **request,
        }),
        flush=True,
    )
    while True:
        line = sys.stdin.readline()
        if not line:
            raise ConnectionError("Model coordinator disconnected")
        response = json.loads(line)
        response_id = response.pop("call_id", None)
        if response_id is None or response_id == call["call_id"]:
            break
        # An interrupted pre-deadline request may finish during the read-only handoff.
        with ledger.open("a") as stream:
            stream.write(
                json.dumps(
                    dict(
                        stage=response.pop("usage_stage"),
                        call_id=response_id,
                        timestamp=time.time(),
                        usage=response.get("usage"),
                    )
                )
                + "\n"
            )
    response.pop("usage_stage", None)
    usage = response.pop("usage", None)
    log_usage(status="reported" if usage else "unreported", usage=usage)
    if response.get("accounted_expired"):
        from sharpa_bench.agents.budget import BudgetExpired

        raise BudgetExpired("Cumulative research budget exhausted")
    return response


def trial(spec, folder, *, source=None, artifact=None, observe=False, seed=None):
    timeout = 3600
    if spec.get("budget_mode") and not artifact:
        from sharpa_bench.agents.budget import BudgetExpired, ExplorationBudget

        if ExplorationBudget(spec["root"]).update():
            raise BudgetExpired("Development budget exhausted")
    if spec.get("deadline") and not artifact:
        timeout = min(timeout, spec["deadline"] - time.time())
        if timeout <= 0:
            raise TimeoutError("Exploration wall budget exhausted")
    args = Namespace(
        **{key: spec[key] for key in ("task", "track", "method", "method_python", "robot_config")},
        upstream=Path(spec["upstream"]),
        out=folder,
        artifact=artifact,
        observe=observe,
        aspire_probe=spec.get("aspire_probe", False),
        timeout=timeout,
        seed=seed,
    )
    return run_trial(args, source)


def main():
    spec = json.loads(input())
    with curobo_environment(spec.get("track"), spec.get("curobo", False)):
        run(spec)


def run(spec):
    root = Path(spec["root"])
    root.parent.mkdir(parents=True, exist_ok=True)
    if spec.get("version"):
        from sharpa_bench.agents.full_eval import run_lock

        with run_lock(root):
            run_campaign(spec, root)
    else:
        run_campaign(spec, root)


def explore_aspire(spec, root, resume, meter):
    from sharpa_policy_zoo.aspire.evosearch import explore

    obs = root / "observation"
    if resume and (obs / "observation.json").exists():
        observation = json.loads((obs / "observation.json").read_text())
        observation["poster"] = base64.b64encode((obs / "head.jpg").read_bytes()).decode()
    else:
        if resume and obs.exists():
            obs.rename(root / f"observation-interrupted-{time.time_ns()}")
        observation = trial(spec, obs, observe=True, seed=51)
    selection = explore(spec, observation)
    if spec.get("version") and (meter or spec.get("deadline")) and selection.get("status") == "blocked":
        from sharpa_policy_zoo.aspire.evosearch import deadline_selection

        # Search has stopped. Further work is restricted to reviewing fixed development programs.
        signal.setitimer(signal.ITIMER_REAL, 0)
        closed = min(time.time(), spec.get("deadline", float("inf")))
        if meter:
            meter.update(close=True, archive=True)
        fallback = deadline_selection({**spec, "deadline": closed}, root)
        if fallback and fallback["status"] == "selected":
            selection = {**fallback, "handoff_reason": "development_closed", "exploration_ended_at": closed}
    return selection


def select_at_cutoff(spec, root, meter):
    selection = None
    if spec["method"] == "aspire":
        from sharpa_policy_zoo.aspire.evosearch import deadline_selection

        signal.setitimer(signal.ITIMER_REAL, 0)
        selection = deadline_selection({**spec, "deadline": spec.get("deadline") or time.time()}, root)
    else:
        from sharpa_policy_zoo.rax.research import submitted_selection

        state = root / "research/state.json"
        data = json.loads(state.read_text()) if state.is_file() else {}
        if data.get("submission"):
            selection = submitted_selection(spec, data)
        elif meter:
            # Use only pre-cutoff development receipts, never held-out layouts.
            for record in reversed(data.get("results", [])):
                if record.get("mode") == "rehearsal" and record.get("task_complete"):
                    submission = dict(bundle=record["bundle"], sha256=record["sha256"], at=time.time())
                    selection = submitted_selection(spec, {**data, "submission": submission})
                    selection.pop("native_submission")
                    selection["budget_handoff"] = "successful_rehearsal"
                    break
    return selection


def run_campaign(spec, root):
    os.environ["ARENA_RUN_DIR"] = str(root)
    os.environ["ARENA_METHOD"] = spec["method"]
    resume = spec.pop("resume_fix_loop", False)
    if resume:
        previous = json.loads((root / "campaign.json").read_text())
        saved_fields = {"started_at", "deadline", "fix_workers", "reasoning_effort"} - spec.keys()
        if "parallel_per_gpu" not in spec and "parallel_per_gpu" in previous:
            spec["parallel_per_gpu"] = previous["parallel_per_gpu"]
        if spec != {k: v for k, v in previous.items() if k not in saved_fields}:
            raise ValueError("Resume requires the exact original campaign configuration")
        spec = previous
    else:
        root.mkdir(exist_ok=False)
        if spec.get("budget_hours"):
            spec["started_at"] = time.time()
            if not spec.get("budget_mode"):
                spec["deadline"] = spec["started_at"] + spec["budget_hours"] * 3600
        (root / "campaign.json").write_text(json.dumps(spec, indent=2))
    from sharpa_bench.agents.budget import BudgetExpired, ExplorationBudget

    meter = None
    if spec.get("budget_mode"):
        meter = ExplorationBudget(root)
        meter.initialize(spec["budget_hours"] * 3600)
        os.environ["ARENA_EXPLORATION_CLOCK"] = str(root)
    os.environ["ARENA_MODEL_REASONING_EFFORT"] = spec.get("reasoning_effort", "")
    if spec.get("deadline"):
        os.environ["ARENA_RESEARCH_DEADLINE"] = str(spec["deadline"])

    def expire(*_):
        raise TimeoutError("Exploration wall budget exhausted")

    from sharpa_bench.agents.full_eval import save

    if resume and (root / "outcome.json").exists():
        print(json.dumps(json.loads((root / "outcome.json").read_text())), flush=True)
        return
    frozen = root / "selection.json"
    if resume and frozen.is_file():
        selection = json.loads(frozen.read_text())
    else:
        if spec.get("deadline"):
            signal.signal(signal.SIGALRM, expire)
        try:
            if spec.get("deadline"):
                remaining = spec["deadline"] - time.time()
                if remaining <= 0:
                    expire()
                signal.setitimer(signal.ITIMER_REAL, remaining)
            if meter and spec["method"] == "aspire":

                def check_budget(*_):
                    if meter.update(archive=True):
                        raise BudgetExpired("Cumulative exploration budget exhausted")
                    signal.setitimer(signal.ITIMER_REAL, 1)

                signal.signal(signal.SIGALRM, check_budget)
                check_budget()
            if spec["method"] == "rax":
                from sharpa_policy_zoo.rax.research import explore, submitted_selection

                state = root / "research/state.json"
                data = json.loads(state.read_text()) if resume and state.is_file() else {}
                selection = submitted_selection(spec, data) if data.get("submission") else explore(spec)
            else:
                selection = explore_aspire(spec, root, resume, meter)
        except Exception as exc:
            accounted_cutoff = meter and (isinstance(exc, BudgetExpired) or meter.update(archive=True))
            wall_cutoff = isinstance(exc, TimeoutError) and spec.get("deadline") and time.time() >= spec["deadline"] - 1
            if not (accounted_cutoff or wall_cutoff):
                raise
            selection = select_at_cutoff(spec, root, meter)
            if not selection:
                save(root / "outcome.json", {"status": "no_submission", "reason": "budget_expired"})
                print(json.dumps({"event": "no_submission"}), flush=True)
                return
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            if meter:
                meter.update(close=sys.exc_info()[0] is None, archive=True)
                os.environ.pop("ARENA_EXPLORATION_CLOCK", None)
        selection.setdefault("exploration_ended_at", min(time.time(), spec.get("deadline", float("inf"))))
        if meter and selection.get("sha256"):
            clock = json.loads((root / "budget.json").read_text())
            selection["freeze_budget_seconds"] = clock["model_seconds"] + clock["simulation_seconds"]
        save(frozen, selection)
    os.environ.pop("ARENA_EXPLORATION_CLOCK", None)
    if selection.get("status") == "blocked":
        save(root / "outcome.json", {"status": "blocked", "episodes": 0})
        print(json.dumps({"event": "blocked", "selection": selection}), flush=True)
        return
    if spec.get("explore_only"):
        print(
            json.dumps({"event": "frozen", "artifact": selection["artifact"], "sha256": selection["sha256"]}),
            flush=True,
        )
        return
    if spec.get("version"):
        from sharpa_bench.agents.full_eval import evaluate

        evaluation = evaluate(spec, selection)
    else:
        artifact = Path(selection["artifact"])
        evaluation = trial(spec, root / "evaluation", artifact=artifact)
    if evaluation["sha256"] != selection["sha256"]:
        raise RuntimeError("Held-out program digest differs from method selection")
    if spec.get("version"):
        save(root / "outcome.json", evaluation)
    print(json.dumps(evaluation), flush=True)


if __name__ == "__main__":
    main()
