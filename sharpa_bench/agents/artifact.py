# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Freeze and verify single-file Arena robot programs."""

import argparse
import hashlib
import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path

STEREO_TRACKS = ("mobile_stereo", "mobile_stereo_tactile")
AGENT_TRACKS = ("core", "mobile", *STEREO_TRACKS)
ENTRYPOINTS = {"rax": "controller.py", "aspire": "code.py"}
UPSTREAM_REVISIONS = {
    "rax": "4b577aa2ba0039ad01707ede236be9913274180e",
    "aspire": "fa00f0ef2bc1d91d594b9aa502c22133c9f538f7",
}


def validate_track(method, track):
    if track not in AGENT_TRACKS or method not in ENTRYPOINTS:
        raise ValueError(f"Unsupported agent track {track!r} for {method}")


def add_curobo_argument(parser):
    parser.add_argument(
        "--enable-curobo", action="store_true", help="Expose optional cuRobo tools on stereo tracks (default: off)"
    )


@contextmanager
def curobo_environment(track, enabled):
    """Scope inherited GPU-host settings to one explicitly opted-in process tree."""
    if enabled:
        if track not in STEREO_TRACKS:
            raise ValueError("--enable-curobo requires mobile_stereo or mobile_stereo_tactile")
        home = Path(os.getenv("ARENA_CUROBO_HOME", ""))
        if not home.is_absolute() or not all((home / name).is_file() for name in ("robot.json", "upper.urdf")):
            raise ValueError("--enable-curobo requires ARENA_CUROBO_HOME with robot.json and upper.urdf")
        python = os.getenv("ARENA_CUROBO_PYTHON")
        if python and not (Path(python).is_absolute() and Path(python).is_file() and os.access(python, os.X_OK)):
            raise ValueError("Invalid ARENA_CUROBO_PYTHON executable")
        yield
        return
    home = os.environ.pop("ARENA_CUROBO_HOME", None)
    try:
        yield
    finally:
        if home is not None:
            os.environ["ARENA_CUROBO_HOME"] = home


def check_curobo(manifest, enabled):
    if not isinstance(manifest.get("curobo"), bool):
        raise ValueError(
            "artifact.json lacks the boolean curobo field, which records whether the exploration had cuRobo"
        )
    if manifest["curobo"] is not enabled:
        raise ValueError("cuRobo mismatch: --enable-curobo must match artifact.json's boolean curobo field")


def freeze(source, destination, method, track, task):
    """Publish a complete single-file program and its manifest together."""
    validate_track(method, track)
    destination = Path(destination)
    program = Path(source).read_bytes()
    if not program.strip():
        raise ValueError("The program is empty")
    compile(program, ENTRYPOINTS[method], "exec")
    manifest = dict(
        schema="sharpa.agent.v1",
        method=method,
        track=track,
        task=task,
        sha256=hashlib.sha256(program).hexdigest(),
        upstream_revision=UPSTREAM_REVISIONS[method],
        curobo=track in STEREO_TRACKS and bool(os.getenv("ARENA_CUROBO_HOME")),
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(destination)
    with tempfile.TemporaryDirectory(dir=destination.parent) as staging:
        folder = Path(staging) / "frozen"
        folder.mkdir()
        (folder / ENTRYPOINTS[method]).write_bytes(program)
        (folder / "artifact.json").write_text(json.dumps(manifest, indent=2) + "\n")
        os.rename(folder, destination)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--method", choices=ENTRYPOINTS, required=True)
    parser.add_argument("--track", choices=AGENT_TRACKS, required=True)
    parser.add_argument("--task", required=True)
    add_curobo_argument(parser)
    args = parser.parse_args()
    with curobo_environment(args.track, args.enable_curobo):
        print(json.dumps(freeze(args.source, args.out, args.method, args.track, args.task)))
