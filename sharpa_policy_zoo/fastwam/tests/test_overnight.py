# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import pytest

from sharpa_policy_zoo.fastwam.manifest import digest, export_shared_manifest, import_shared_manifest, load_manifest
from sharpa_policy_zoo.fastwam.run_loop import finalize_checkpoint
from sharpa_policy_zoo.fastwam.workflow import configure, prepare


def test_explicit_alltrain_preparation(mobile_dataset_manifest, tmp_path):
    original = json.loads(mobile_dataset_manifest.read_text())
    original["train"] += original["val"]
    original["val"] = []
    original["validation_mode"] = "none"
    original["content_sha256"] = digest({k: v for k, v in original.items() if k not in ("root", "content_sha256")})
    path = tmp_path / "alltrain.json"
    path.write_text(json.dumps(original))
    assert not load_manifest(path)["val"]
    shared = tmp_path / "shared.json"
    shared.write_text(json.dumps(export_shared_manifest(original)))
    # The shared format of a released dataset has no validation_mode; its empty val split means train-only.
    plain = export_shared_manifest(original)
    plain.pop("validation_mode")
    (tmp_path / "plain.json").write_text(json.dumps(plain))
    assert import_shared_manifest(tmp_path / "plain.json")["validation_mode"] == "none"
    out = tmp_path / "prepared"
    prepare(shared, Path(original["root"]), out, "mobile")
    ready = json.loads((out / "data-ready.json").read_text())
    assert ready["val_recordings"] == 0
    cfg = configure(
        data_dir=out,
        derived=tmp_path / "derived",
        weights_root=tmp_path / "weights",
        output_dir=tmp_path / "run",
        epochs=5,
    )
    assert cfg.data.val is None and cfg.eval_every == 0 and cfg.validation_mode == "none"
    original.pop("validation_mode")
    original["content_sha256"] = digest({k: v for k, v in original.items() if k not in ("root", "content_sha256")})
    path.write_text(json.dumps(original))
    with pytest.raises(ValueError, match="Empty val"):
        load_manifest(path)
    original["validation_mode"] = "none"
    original["val"] = original["train"]
    original["train"] = []
    original["content_sha256"] = digest({k: v for k, v in original.items() if k not in ("root", "content_sha256")})
    path.write_text(json.dumps(original))
    with pytest.raises(ValueError):
        load_manifest(path)


def test_partial_checkpoint_never_committed_or_pruned(tmp_path):
    old = tmp_path / "checkpoints/state/step_000001"
    old.mkdir(parents=True)
    (old / "COMPLETE.json").write_text("{}")
    with pytest.raises(ValueError):
        finalize_checkpoint(tmp_path, 2, 32)
    assert old.exists() and not (old.parent / "step_000002/COMPLETE.json").exists()
