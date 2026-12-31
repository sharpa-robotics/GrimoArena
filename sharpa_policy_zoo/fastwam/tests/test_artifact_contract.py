# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Check atomic configuration publication and exported normalization bindings on CPU."""

import hashlib
import json

import pytest
from omegaconf import OmegaConf

from sharpa_policy_zoo.fastwam import train
from sharpa_policy_zoo.fastwam.export_checkpoint import export_checkpoint


def test_configuration_remains_complete_until_atomic_replacement(tmp_path, monkeypatch):
    output = tmp_path / "run"
    output.mkdir()
    final = output / "requested-config.yaml"
    final.write_text("old: complete\n")
    config = OmegaConf.create({"new": "complete"})
    monkeypatch.setattr(train, "build_config", lambda args: config)
    save = OmegaConf.save

    def interrupted_write(config, destination):
        destination.write_text("new:")
        assert final.read_text() == "old: complete\n"
        save(config, destination)

    monkeypatch.setattr(OmegaConf, "save", interrupted_write)
    assert (
        train.main([
            "--prepared",
            str(tmp_path),
            "--derived",
            str(tmp_path),
            "--weights-root",
            str(tmp_path),
            "--out",
            str(output),
            "--steps",
            "1",
            "--plan-only",
        ])
        == 0
    )
    assert OmegaConf.load(final) == config
    assert not final.with_suffix(".yaml.pending").exists()


def test_export_validates_and_binds_exact_normalization(tmp_path):
    stats = {
        "track": "mobile",
        "action_mode": "arm_hand_delta_torso_base_absolute",
        "std_reg": 1e-8,
        "state": {"mean": [0] * 69, "std": [1] * 69},
        "action": {"mean": [0] * 69, "std": [1] * 69},
    }
    norm = tmp_path / "stats.json"
    norm.write_text(json.dumps(stats))
    text = tmp_path / "text"
    text.mkdir()
    (text / "fixture.pt").write_bytes(b"fixture cache, not a model")
    weights = tmp_path / "checkpoint.pt"
    weights.write_bytes(b"copied only; strict model loading belongs to inference")
    config = OmegaConf.create({
        "track": "mobile",
        "model": {"proprio_dim": 69, "action_dit_config": {"action_dim": 69}, "video_dit_config": {"action_dim": 69}},
        "paths": {"norm_stats": str(norm), "text_cache": str(text), "weights_root": "/external/vae"},
    })
    path = tmp_path / "config.yaml"
    OmegaConf.save(config, path)
    exported = export_checkpoint(path, weights, tmp_path / "export")
    bound = OmegaConf.load(exported / "config.yaml")
    digest = hashlib.sha256(norm.read_bytes()).hexdigest()
    assert bound.eval_binding.norm_stats_sha256 == digest
    assert bound.paths.norm_stats == str(exported / "norm_stats.json")
    assert json.loads((exported / "EXPORT_COMPLETE.json").read_text())["normalization_sha256"] == digest
    config.eval_binding = {"norm_stats_sha256": "different-run"}
    OmegaConf.save(config, path)
    with pytest.raises(ValueError, match="training binding"):
        export_checkpoint(path, weights, tmp_path / "bad-export")
    assert not (tmp_path / "bad-export").exists()
