# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import json
import os
import torch
from pathlib import Path

import pytest
from phoenix_d01.cache_validation import validate_and_publish, verify_validation
from test_cache import build_fixture_cache


def cache_fixture(data, tmp_path, *, gpu_marker=True):
    root, numeric, _ = build_fixture_cache(data, tmp_path)
    numeric.close()
    if gpu_marker:
        # Synthetic unit fixture only. This exercises manifest admission, not
        # a claim that these fixture features were produced by a real GPU.
        path = root / "COMPLETE.json"
        marker = json.loads(path.read_text())
        marker.update(gpu_features=True, producer_scope="assigned_gpu")
        path.write_text(json.dumps(marker))
    return root


def test_full_scan_then_startup_checks_metadata_without_rereading_payload(data, tmp_path, monkeypatch):
    root = cache_fixture(data, tmp_path)
    proof = tmp_path / "validation.json"
    record = validate_and_publish(root, proof)
    assert record["passed"] and record["counts"] == {"train": 34, "val": 34}
    import phoenix_d01.cache_validation as module

    original = module.file_sha256

    def bounded_hash(path):
        if Path(path).name == "visual.uint16":
            pytest.fail("GPU admission repeated the full feature payload scan")
        return original(path)

    monkeypatch.setattr(module, "file_sha256", bounded_hash)
    assert verify_validation(root, proof) == record
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize("damage", ["payload", "extra", "marker", "symlink"])
def test_changed_cache_invalidates_prior_cpu_validation(data, tmp_path, damage):
    root = cache_fixture(data, tmp_path)
    proof = tmp_path / "validation.json"
    validate_and_publish(root, proof)
    if damage == "payload":
        path = root / "train/000000000/visual.uint16"
        stat = path.stat()
        with path.open("r+b") as stream:
            stream.write(b"XX")
        os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))
    elif damage == "marker":
        path = root / "COMPLETE.json"
        path.write_text(path.read_text() + "\n")
    elif damage == "symlink":
        (root / "unexpected-link").symlink_to(root / "contract.json")
    else:
        (root / "unexpected-file").write_text("extra")
    with pytest.raises(ValueError, match="validation|symlinks"):
        verify_validation(root, proof)


def test_shard_root_hash_disagreement_blocks_proof_publication(data, tmp_path):
    root = cache_fixture(data, tmp_path)
    path = root / "train/000000000/COMPLETE.json"
    marker = json.loads(path.read_text())
    marker["files"]["visual.uint16"] = "0" * 64
    path.write_text(json.dumps(marker))
    proof = tmp_path / "validation.json"
    with pytest.raises(ValueError, match="hashes disagree"):
        validate_and_publish(root, proof)
    assert not proof.exists()


def test_synthetic_producer_is_rejected_and_proof_cannot_mutate_cache(data, tmp_path):
    root = cache_fixture(data, tmp_path, gpu_marker=False)
    with pytest.raises(ValueError, match="assigned-GPU"):
        validate_and_publish(root, tmp_path / "validation.json")
    with pytest.raises(ValueError, match="outside"):
        validate_and_publish(root, root / "validation.json")
