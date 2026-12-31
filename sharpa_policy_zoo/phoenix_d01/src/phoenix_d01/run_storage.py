# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Output ownership and bounded retention of this run's committed checkpoints."""

import fcntl
import json
import shutil
import subprocess
import time
from pathlib import Path

from phoenix_d01.io import atomic_json, file_sha256
from phoenix_d01.training_state import geometry, verify_checkpoint


def prepare_output(output, recipe, resume_path=None):
    output = Path(output)
    if output.exists():
        if resume_path is None:
            raise FileExistsError("Existing training output requires explicit full-state resume")
        if json.loads((output / "recipe.json").read_text()) != recipe:
            raise ValueError("Existing output belongs to a different training recipe")
    else:
        output.mkdir(parents=True)
        atomic_json(output / "recipe.json", recipe)
    lock = (output / ".training.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if resume_path is not None:
        pins_path = output / "resume-checkpoint-pins.json"
        pins = json.loads(pins_path.read_text()) if pins_path.exists() else []
        resume = str(Path(resume_path).resolve())
        if resume not in pins:
            atomic_json(pins_path, pins + [resume])
        atomic_json(output / f"resume-session-{time.time_ns()}.json", dict(checkpoint=resume, time=time.time()))
    return lock


def retain_checkpoints(output, recipe):
    """Keep every epoch, latest periodic saves and explicit resume ancestors.

    Validation precedes any deletion. Acceptance and other runs are untouched;
    partial files are retained for diagnosis. Nothing follows directory symlinks.
    """
    output = Path(output)
    keep = recipe.get("keep_periodic_checkpoints")
    if keep is None or recipe.get("purpose") == "bounded_gpu_acceptance":
        return dict(deleted=[], deferred=[])
    per_epoch = geometry(recipe)["updates_per_epoch"]
    pins_path = output / "resume-checkpoint-pins.json"
    pins = set(json.loads(pins_path.read_text())) if pins_path.exists() else set()
    entries = []
    for path in (output / "checkpoints").glob("step_*"):
        if path.name.endswith(".partial"):
            continue
        if path.is_symlink() or not path.is_dir():
            raise ValueError("Unexpected checkpoint path; refusing cleanup")
        marker = verify_checkpoint(path, recipe, deep=False)
        if path.name != f"step_{marker['step']:08d}":
            raise ValueError("Checkpoint directory and step differ")
        entries.append((marker["step"], path, file_sha256(path / "COMPLETE.json")))
    periodic = sorted((step for step, _, _ in entries if step % per_epoch), reverse=True)
    retained = set(periodic[:keep])
    result = dict(deleted=[], deferred=[])
    for step, path, sha in sorted(entries):
        if step % per_epoch == 0 or step in retained or str(path.resolve()) in pins:
            continue
        record = dict(step=step, path=str(path), complete_sha256=sha)
        try:
            shutil.rmtree(path)
            result["deleted"].append(record)
        except OSError as error:
            result["deferred"].append({**record, "error": repr(error)})
    atomic_json(output / "checkpoint-retention.json", dict(time=time.time(), **result))
    if result["deleted"]:
        with (output / "checkpoint-retention-history.jsonl").open("a") as stream:
            stream.write(json.dumps(dict(time=time.time(), **result)) + "\n")
    return result


def storage_within_budget(output, recipe):
    cap = recipe.get("run_storage_cap_gib")
    if cap is None:
        return True
    size = int(subprocess.check_output(["du", "-sb", str(output)], text=True).split()[0])
    good = size <= cap * 1024**3
    atomic_json(
        Path(output) / "storage-latest.json", dict(time=time.time(), bytes=size, cap_gib=cap, within_budget=good)
    )
    return good
