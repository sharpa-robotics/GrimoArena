# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Expose Arena development trials to the ASPIRE iterative-debugging worker."""

import base64
import fcntl
import json
import multiprocessing
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from pathlib import Path

from sharpa_bench.agents.artifact import curobo_environment
from sharpa_bench.agents.campaign import trial

DEV_SEEDS = tuple(range(51, 66))
UNSEEN_SEEDS = tuple(range(66, 81))


def schema(name, description, **properties):
    return dict(
        name=name,
        description=description,
        inputSchema=dict(
            type="object",
            properties={k: {"type": t} for k, t in properties.items()},
            required=list(properties),
            additionalProperties=False,
        ),
    )


TOOLS = [
    schema(
        "write_version",
        "Save a new immutable program revision or observation probe and its rationale.",
        version="string",
        source="string",
        notes="string",
    ),
    schema(
        "run_seed",
        "Execute a saved program on one development layout. Returns real outcome and final camera view.",
        version="string",
        seed="integer",
    ),
    schema(
        "run_batch",
        "Run all 15 development seeds for a numbered version, reusing completed trials.",
        version="string",
    ),
    schema(
        "read_version",
        "Read a saved revision and completed development receipts.",
        version="string",
    ),
    schema(
        "accept_fix",
        "Select the best completed 15-seed development sweep after auditing its source. Ends the Fix Loop.",
        version="string",
        audit="string",
    ),
]


@contextmanager
def development_slot(root):
    """Share a per-run limit between Fix Loop and native EvoSearch subprocesses."""
    marker = root / "gpu_oom.json"
    while True:
        # Serialize admission only. A downshift lets occupied high slots drain.
        with (root / ".admission").open("a") as gate:
            fcntl.flock(gate, fcntl.LOCK_EX)
            limit = 2 if marker.exists() else 4
            busy = 0
            slot = None
            for index in range(4):
                candidate = (root / f".slot-{index}").open("a")
                try:
                    fcntl.flock(candidate, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    busy += 1
                    candidate.close()
                else:
                    if slot is None:
                        slot = candidate
                    else:
                        candidate.close()
            if slot is not None and busy < limit:
                break
            if slot is not None:
                slot.close()
        time.sleep(0.5)
    with slot:
        yield limit


def gpu_oom(folder):
    for filename in ("arena.log", "policy.log"):
        path = folder / filename
        if path.exists():
            with path.open("rb") as log:
                log.seek(max(0, path.stat().st_size - 131072))
                text = log.read().lower()
            if any(
                term in text
                for term in (
                    b"cuda out of memory",
                    b"cuda_error_out_of_memory",
                    b"cuda error: out of memory",
                    b"cuda failure 2: out of memory",
                )
            ):
                return True
    return False


def development_trial(spec, folder, source, seed):
    """Retry a CUDA allocation failure once, never a scored or ordinary failed episode."""
    if not os.environ.get("ARENA_ASPIRE_OOM_FALLBACK"):
        return trial(spec, folder, source=source, seed=seed)
    root = Path(spec["root"])
    with development_slot(root) as limit:
        try:
            result = trial(spec, folder, source=source, seed=seed)
        except (RuntimeError, subprocess.CalledProcessError):
            if limit != 4 or not gpu_oom(folder):
                raise
        else:
            if limit != 4 or "program_error" not in result or not gpu_oom(folder):
                return result
        if (folder / "trial.json").exists():
            raise RuntimeError("Refusing to retry a completed development trial")
        archive = root / "interrupted" / f"oom-{time.time_ns()}-{seed}"
        archive.parent.mkdir(exist_ok=True)
        (root / "gpu_oom.json").write_text(json.dumps(dict(seed=seed, folder=str(folder), workers=2)))
        folder.rename(archive)
    with development_slot(root):
        return trial(spec, folder, source=source, seed=seed)


def seed_trial(spec, folder, source, seed):
    receipt = folder / "development.json"
    if receipt.exists():
        return json.loads(receipt.read_text())
    if (folder / "trial.json").exists():
        data = json.loads((folder / "trial.json").read_text())
    else:
        if folder.exists():
            folder.rename(folder.with_name(f"{folder.name}.interrupted-{time.time_ns()}"))
        if folder.parent.name.startswith("probe_"):
            spec = dict(spec, aspire_probe=True)
        data = development_trial(spec, folder, source, seed)
    data.pop("poster", None)
    tmp = receipt.with_suffix(".tmp")
    tmp.write_text(json.dumps(data))
    tmp.replace(receipt)
    return data


def seed_batch(spec, folder, source, seeds, prefix):
    with ProcessPoolExecutor(
        max_workers=spec.get("fix_workers", 4),
        mp_context=multiprocessing.get_context("spawn"),
    ) as pool:
        jobs = {seed: pool.submit(seed_trial, spec, folder / f"{prefix}{seed}", source, seed) for seed in seeds}
        return {seed: job.result() for seed, job in jobs.items()}


def dispatch(spec, name, args):
    version = args["version"]
    if not re.fullmatch(r"(v[0-9]{2}|probe_[a-zA-Z0-9_-]{1,48})", version):
        raise ValueError("Use v00, v01, etc. or probe_<name>")
    root = Path(spec["root"])
    accepted = root / "fix_selection.json"
    if accepted.exists():
        raise ValueError("Fix Loop has already handed off")
    folder = root / "fix-loop" / version
    code = folder / "code.py"
    if name == "write_version":
        compile(args["source"], "code.py", "exec")
        folder.mkdir(parents=True, exist_ok=False)
        code.write_text(args["source"])
        (folder / "notes.md").write_text(args["notes"])
        return {"version": version}
    source = code.read_text()
    if name == "run_seed":
        seed = args["seed"]
        if type(seed) is not int or seed not in DEV_SEEDS:
            raise ValueError("Only development seeds 51–65 are available to the worker")
        out = folder / f"seed-{seed}"
        data = seed_trial(spec, out, source, seed)
        reply = {k: data[k] for k in ("success", "terminated_by", "program_error", "steps") if k in data}
        if version.startswith("probe_"):
            reply.update({k: data[k] for k in ("result", "stdout", "calls", "truncated", "ok") if k in data})
        image = out / "head.jpg" if (out / "head.jpg").exists() else next((out / "media").rglob("*.jpg"), None)
        if image:
            reply["poster"] = base64.b64encode(image.read_bytes()).decode()
        return reply
    if name == "run_batch":
        if version.startswith("probe_"):
            raise ValueError("Use run_seed for a probe")
        return seed_batch(spec, folder, source, DEV_SEEDS, "seed-")
    rows = {
        seed: json.loads(p.read_text())
        for seed in DEV_SEEDS
        if (p := folder / f"seed-{seed}/development.json").exists()
    }
    if name == "read_version":
        return {
            "source": source,
            "notes": (folder / "notes.md").read_text(),
            "trials": rows,
        }
    if name != "accept_fix":
        raise ValueError(name)
    if version.startswith("probe_") or len(rows) != len(DEV_SEEDS) or not args["audit"].strip():
        raise ValueError("Select an audited version with a complete development sweep")
    usable = [r for r in rows.values() if r.get("sha256")]
    if not usable:
        raise ValueError("This version has no executable artifact")
    winner = next((r for r in usable if r.get("success")), usable[0])
    decision = dict(
        version=version,
        audit=args["audit"],
        artifact=winner["artifact"],
        sha256=winner["sha256"],
        directory=winner["directory"],
        pass_count=sum(bool(r.get("success")) for r in rows.values()),
        trials=len(rows),
    )
    (root / "fix_code.py").write_text(source)
    tmp = accepted.with_suffix(".tmp")
    tmp.write_text(json.dumps(decision, indent=2))
    tmp.replace(accepted)
    return decision


def serve(root):
    spec = json.loads((root / "campaign.json").read_text())
    with curobo_environment(spec["track"], spec.get("curobo", False)):
        _serve(root, spec)


def _serve(root, spec):
    if spec.get("budget_mode"):
        os.environ["ARENA_EXPLORATION_CLOCK"] = str(root)
    for line in sys.stdin:
        req = json.loads(line)
        if "id" not in req:
            continue
        method = req["method"]
        if method == "initialize":
            result = {
                "protocolVersion": req["params"]["protocolVersion"],
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "aspire-development", "version": "1"},
            }
        elif method == "tools/list":
            result = {"tools": TOOLS}
        elif method == "tools/call":
            try:
                if spec.get("deadline") and time.time() >= spec["deadline"]:
                    raise TimeoutError("Development budget exhausted")
                if spec.get("budget_mode"):
                    from sharpa_bench.agents.budget import BudgetExpired, ExplorationBudget

                    if ExplorationBudget(root).update():
                        raise BudgetExpired("Development budget exhausted")
                data = dispatch(spec, req["params"]["name"], req["params"].get("arguments", {}))
                poster = data.pop("poster", None)
                result = {"content": [{"type": "text", "text": json.dumps(data)}]}
                if poster:
                    result["content"].append({"type": "image", "mimeType": "image/jpeg", "data": poster})
            except Exception as exc:
                result = {
                    "isError": True,
                    "content": [{"type": "text", "text": str(exc)}],
                }
        elif method == "ping":
            result = {}
        else:
            print(
                json.dumps({
                    "jsonrpc": "2.0",
                    "id": req["id"],
                    "error": {"code": -32601, "message": "Unknown method"},
                }),
                flush=True,
            )
            continue
        print(
            json.dumps({"jsonrpc": "2.0", "id": req["id"], "result": result}),
            flush=True,
        )


if __name__ == "__main__":
    serve(Path(sys.argv[1]))
