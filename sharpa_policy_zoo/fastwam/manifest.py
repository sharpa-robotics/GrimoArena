# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Versioned nested-recording manifests with original-trajectory split isolation."""

import h5py
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path


def digest(payload):
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    ).hexdigest()


def _choose(meta, annotation, key):
    native = meta.get("native_metadata", {})
    value = meta.get(key, native.get(key))
    if key == "task_id" and value is None:
        value = (meta.get("task") or {}).get("id")
    other = annotation.get(key)
    if value is not None and other is not None and value != other:
        raise ValueError(f"Annotation conflicts with recorded {key}")
    return value if value is not None else other


def scan(root, annotations=None, sessions=None):
    root = Path(root).resolve()
    annotations = annotations or {}
    records, rejected = [], []
    paths = (
        sorted(root.rglob("meta.json")) if sessions is None else [root / session / "meta.json" for session in sessions]
    )
    for meta_path in paths:
        relative = meta_path.parent.relative_to(root).as_posix()
        try:
            if meta_path.is_symlink() or not meta_path.resolve().is_relative_to(root):
                raise ValueError("Recording path escapes the selected root")
            meta = json.loads(meta_path.read_text())
            if "dataset" in meta:
                if meta.get("status") != "complete" or meta.get("native_metadata", {}).get("finalized") is not True:
                    raise ValueError("Export is not complete and natively finalized")
                name = meta["dataset"]
            else:
                if meta.get("finalized") is not True:
                    raise ValueError("Session is not finalized")
                name = meta_path.parent.name + ".h5"
            if not isinstance(name, str) or Path(name).name != name or name in (".", ".."):
                raise ValueError("Dataset filename must stay inside the recording directory")
            path = meta_path.parent / name
            if path.is_symlink() or not path.resolve().is_relative_to(root):
                raise ValueError("Dataset path escapes the selected root")
            with h5py.File(path, "r") as f:
                if int(f.attrs.get("complete", 0)) != 1:
                    raise ValueError("H5 complete flag is not 1")
            annotation = annotations.get(relative, {})
            original = _choose(meta, annotation, "recording_id")
            instruction = _choose(meta, annotation, "instruction")
            task = _choose(meta, annotation, "task_id")
            if not all(isinstance(x, str) and x.strip() for x in (original, instruction, task)):
                raise ValueError("recording_id, task_id and instruction require explicit metadata or annotations")
            if _choose(meta, annotation, "success") is not True:
                raise ValueError("Recording lacks an explicit successful-demonstration label")
            records.append({
                "path": path.relative_to(root).as_posix(),
                "recording_id": original,
                "task_id": task,
                "instruction": instruction,
                "success_type": _choose(meta, annotation, "success_type"),
                "meta_sha256": hashlib.sha256(meta_path.read_bytes()).hexdigest(),
            })
        except (ValueError, OSError, KeyError, TypeError) as error:
            rejected.append({"path": relative, "reason": str(error)})
    return records, rejected


def import_shared_manifest(path, annotations=None, data_root=None):
    """Preserve the benchmark's version1 split exactly, while auditing labels and UUID leakage."""
    shared = json.loads(Path(path).read_text())
    if shared.get("version") != 1:
        raise ValueError("Expected the benchmark version1 manifest")
    root = Path(data_root or Path(path).parent / shared["root"]).resolve()
    train, val = shared["train"], shared["val"]
    # The shared format has no validation_mode field; an empty val split already declares a train-only dataset.
    mode = shared.get("validation_mode", None if val else "none")
    if set(train) & set(val) or len(set(train + val)) != len(train + val):
        raise ValueError("Duplicate sessions or overlap in shared manifest")
    merged = {key: dict(value) for key, value in (annotations or {}).items()}
    for session in train + val:
        prompt = shared.get("instructions", {}).get(session, shared.get("instruction", ""))
        annotation = merged.setdefault(session, {})
        if annotation.get("instruction", prompt) != prompt:
            raise ValueError("Annotation would change a shared task instruction")
        annotation["instruction"] = prompt
    records, rejected = scan(root, merged, sessions=train + val)
    if rejected:
        raise ValueError(f"Shared manifest requires recording QC/annotations: {rejected}")
    by_session = {str(Path(r["path"]).parent): r for r in records}
    for session, end_row in shared.get("end_rows", {}).items():
        if session in by_session:
            by_session[session]["end_row"] = int(end_row)
    output = {
        "version": 2,
        "root": str(root),
        "seed": None,
        **({"validation_mode": mode} if mode else {}),
        "source_shared_manifest_sha256": digest(shared),
        "train": [by_session[s] for s in train],
        "val": [by_session[s] for s in val],
    }
    output["content_sha256"] = digest({k: v for k, v in output.items() if k != "root"})
    train_ids = {r["recording_id"] for r in output["train"]}
    val_ids = {r["recording_id"] for r in output["val"]}
    if train_ids & val_ids:
        raise ValueError(
            "Shared split leaks appearance variants of the same original trajectory; fix the split for every baseline"
            " together"
        )
    return output


def export_shared_manifest(manifest):
    """Export the same audited split for existing benchmark policies; never reshuffle it."""
    records = manifest["train"] + manifest["val"]
    return {
        "version": 1,
        "root": manifest["root"],
        "instruction": "",
        **({"validation_mode": manifest["validation_mode"]} if "validation_mode" in manifest else {}),
        "train": [str(Path(r["path"]).parent) for r in manifest["train"]],
        "val": [str(Path(r["path"]).parent) for r in manifest["val"]],
        "end_rows": {str(Path(r["path"]).parent): r["end_row"] for r in records if "end_row" in r},
        "instructions": {str(Path(r["path"]).parent): r["instruction"] for r in records},
    }


def make_manifest(root, records, val_fraction=0.1, seed=42):
    if not 0 < val_fraction < 1 or not records:
        raise ValueError("A nonempty dataset and validation fraction in (0,1) are required")
    groups, tasks = defaultdict(list), defaultdict(list)
    for record in records:
        groups[record["recording_id"]].append(record)
    for original, variants in groups.items():
        labels = {(v["task_id"], v["instruction"]) for v in variants}
        if len(labels) != 1:
            raise ValueError(f"Variants disagree on task/instruction: {original}")
        tasks[variants[0]["task_id"]].append(original)
    train_ids, val_ids = [], []
    rng = random.Random(seed)
    for task, originals in sorted(tasks.items()):
        originals = sorted(originals)
        if len(originals) < 2:
            raise ValueError(f"Task {task} needs at least two original recordings for a held-out split")
        rng.shuffle(originals)
        count = max(1, min(len(originals) - 1, round(len(originals) * val_fraction)))
        val_ids.extend(originals[:count])
        train_ids.extend(originals[count:])
    output = {
        "version": 2,
        "root": str(Path(root).resolve()),
        "seed": seed,
        "train": sorted((r for x in train_ids for r in groups[x]), key=lambda r: r["path"]),
        "val": sorted((r for x in val_ids for r in groups[x]), key=lambda r: r["path"]),
    }
    output["content_sha256"] = digest({k: v for k, v in output.items() if k != "root"})
    return output


def load_manifest(path, data_root=None):
    manifest = json.loads(Path(path).read_text())
    if manifest.get("version") != 2:
        raise ValueError(
            "Expected a version 2 manifest written by fastwam.workflow prepare, not a shared version 1 manifest"
        )
    expected = digest({k: v for k, v in manifest.items() if k not in ("root", "content_sha256")})
    if expected != manifest.get("content_sha256"):
        raise ValueError("Manifest content hash differs")
    train = {r["recording_id"] for r in manifest["train"]}
    val = {r["recording_id"] for r in manifest["val"]}
    if train & val:
        raise ValueError("Original-trajectory leakage across train/val")
    mode = manifest.get("validation_mode", "held_out")
    if mode not in ("held_out", "none") or (mode == "none" and manifest["val"]):
        raise ValueError("Invalid validation_mode or nonempty validation in train-only mode")
    root = Path(data_root or manifest["root"]).resolve()
    for split in ("train", "val"):
        if not manifest[split] and not (split == "val" and mode == "none"):
            raise ValueError(f"Empty {split} split")
        for record in manifest[split]:
            path = root / record["path"]
            if Path(record["path"]).is_absolute() or not path.resolve().is_relative_to(root):
                raise ValueError("Manifest path escapes data root")
    manifest["root"] = str(root)
    return manifest
