# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Immutable artifact manifests and atomic completion publication."""

import hashlib
import json
import os
from pathlib import Path


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_sha256(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()
    ).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    with temporary.open("x") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def inventory(root):
    root = Path(root)
    if any(p.is_symlink() for p in root.rglob("*")):
        raise ValueError("Published artifacts must contain files, not symlinks")
    return {
        p.relative_to(root).as_posix(): file_sha256(p)
        for p in sorted(root.rglob("*"))
        if p.is_file() and p.name != "COMPLETE.json"
    }


def publish(stage, final, metadata):
    stage, final = Path(stage), Path(final)
    if final.exists():
        raise FileExistsError(final)
    atomic_json(stage / "COMPLETE.json", {**metadata, "files": inventory(stage)})
    stage.rename(final)
    return final


def verify(root, schema, *, deep=True):
    root = Path(root)
    marker = json.loads((root / "COMPLETE.json").read_text())
    if marker.get("schema") != schema or not marker.get("files"):
        raise ValueError("Artifact schema or file inventory is missing")
    for name, digest in marker["files"].items():
        p = root / name
        if Path(name).is_absolute() or ".." in Path(name).parts or not p.is_file() or p.is_symlink():
            raise ValueError(f"Missing or unsafe artifact member: {name}")
        if deep and file_sha256(p) != digest:
            raise ValueError(f"Artifact checksum mismatch: {name}")
    if deep:
        # Membership is independent of the checksums already checked above;
        # do not re-read terabytes of immutable feature payload a second time.
        paths = list(root.rglob("*"))
        if any(p.is_symlink() for p in paths):
            raise ValueError("Published artifacts must not contain symlinks")
        names = {p.relative_to(root).as_posix() for p in paths if p.is_file() and p.name != "COMPLETE.json"}
        if names != set(marker["files"]):
            raise ValueError("Artifact inventory changed")
    return marker
