# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Verify or extract the exact source-only snapshot of the completed training run."""

import argparse
import hashlib
import io
import json
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Optional new directory for the verified frozen source")
    args = parser.parse_args()
    folder = ROOT / "provenance"
    manifest = json.loads((folder / "frozen-model-source.json").read_text())
    payload = (folder / manifest["archive"]).read_bytes()
    if hashlib.sha256(payload).hexdigest() != manifest["archive_sha256"]:
        raise ValueError("Frozen source archive checksum mismatch")
    contents = {}
    with tarfile.open(fileobj=io.BytesIO(payload), mode="r:gz") as archive:
        for item in archive.getmembers():
            path = Path(item.name)
            if not item.isfile() or path.is_absolute() or ".." in path.parts or item.name not in manifest["files"]:
                raise ValueError("Unexpected frozen source member")
            data = archive.extractfile(item).read()
            if item.name in contents or hashlib.sha256(data).hexdigest() != manifest["files"][item.name]:
                raise ValueError("Frozen source member checksum mismatch")
            contents[item.name] = data
    if set(contents) != set(manifest["files"]):
        raise ValueError("Incomplete frozen source archive")
    if args.output:
        args.output.mkdir(parents=True, exist_ok=False)
        for name, data in contents.items():
            target = args.output / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
    print(json.dumps(dict(verified_files=len(contents), deployment_release=manifest["deployment_release"])))


if __name__ == "__main__":
    main()
