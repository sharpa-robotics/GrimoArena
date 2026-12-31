# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Scan a complete cache before GPU admission; bind the result to file state.

The CPU stage reads every manifest payload once and reconciles shard/root
hashes. GPU startup rechecks that exact root, validator and complete file
snapshot, rather than rescanning a terabyte inside a live NCCL process group.
"""

import json
import time
from pathlib import Path

from phoenix_d01.io import atomic_json, file_sha256, json_sha256, verify

SCHEMA = "phoenix.d01.full_cache_validation.v1"


def file_snapshot(root):
    root = Path(root)
    values = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError("Cache validation rejects symlinks")
        if path.is_file():
            stat = path.stat()
            values[path.relative_to(root).as_posix()] = [stat.st_size, stat.st_mtime_ns]
    return values


def validate_and_publish(cache, output):
    from phoenix_d01.cache import CACHE_SCHEMA, plan_shards
    from phoenix_d01.contract import semantics

    cache, output = Path(cache).resolve(), Path(output)
    if output.exists():
        raise FileExistsError(output)
    if output.resolve().is_relative_to(cache):
        raise ValueError("Validation evidence must be outside the immutable cache")
    started = time.time()
    before = file_snapshot(cache)
    marker = verify(cache, CACHE_SCHEMA, deep=True)
    contract = json.loads((cache / "contract.json").read_text())
    identity = json_sha256(contract)
    if (
        marker.get("gpu_features") is not True
        or marker.get("producer_scope") != "assigned_gpu"
        or contract.get("scope") != "full"
        or contract.get("selections") is not None
        or contract.get("semantics") != semantics()
        or marker.get("contract_sha256") != identity
        or marker.get("counts") != contract.get("counts")
    ):
        raise ValueError("Complete assigned-GPU full-cache contract required")
    shards = plan_shards(contract)
    for shard in shards:
        value = verify(cache / shard["path"], CACHE_SCHEMA, deep=False)
        if value.get("shard") != shard or value.get("contract_sha256") != identity:
            raise ValueError("Shard contract or window range changed")
        for name, digest in value["files"].items():
            if marker["files"].get(shard["path"] + "/" + name) != digest:
                raise ValueError("Shard and root payload hashes disagree")
    after = file_snapshot(cache)
    if after != before:
        raise ValueError("Cache changed during full validation")
    value = dict(
        schema=SCHEMA,
        passed=True,
        cache=str(cache),
        complete_sha256=file_sha256(cache / "COMPLETE.json"),
        contract_sha256=identity,
        counts=contract["counts"],
        shard_count=len(shards),
        validator_sha256=file_sha256(__file__),
        files=after,
        payload_bytes=sum(v[0] for v in after.values()),
        validated_at=time.time(),
        validation_seconds=time.time() - started,
        scope=(
            "Full root payload checksums, shard/root consistency and stable file membership/size/mtime. Startup"
            " rechecks this immutable snapshot; no repeat payload scan inside NCCL."
        ),
    )
    atomic_json(output, value)
    return value


def verify_validation(cache, proof):
    cache = Path(cache).resolve()
    value = json.loads(Path(proof).read_text())
    if (
        value.get("schema") != SCHEMA
        or value.get("passed") is not True
        or value.get("cache") != str(cache)
        or value.get("validator_sha256") != file_sha256(__file__)
        or value.get("complete_sha256") != file_sha256(cache / "COMPLETE.json")
    ):
        raise ValueError("Cache validation proof identity changed")
    if value.get("files") != file_snapshot(cache):
        raise ValueError("Cache file membership, size or mtime changed after validation")
    return value
