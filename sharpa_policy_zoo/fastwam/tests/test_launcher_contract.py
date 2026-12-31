# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Check policy registration and configuration without starting distributed training."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from sharpa_bench.launch import load_registry
from sharpa_policy_zoo.fastwam.train import build_config
from sharpa_policy_zoo.fastwam.workflow import prepare


def test_public_launcher_can_format_policy_commands():
    entry = load_registry()["fastwam"]
    values = dict(
        python="python",
        torchrun="torchrun --nnodes 4 --nproc_per_node 8",
        manifest="manifest.json",
        data_root="/data",
        track="mobile",
        pretrained="/weights",
        run_dir="/run",
        out="/run/train",
        upstream="/upstream",
        gpus=8,
        port=8000,
    )
    assert entry["tracks"] == ["core", "mobile"]
    for key in ("prepare", "train", "serve"):
        command = entry[key].format(**values)
        assert "{" not in command
        assert "sharpa_policy_zoo.fastwam" in command
    assert entry["train"].startswith("{torchrun}")


def test_prepared_mobile_recipe_consumes_torchrun_topology(mobile_dataset_manifest, tmp_path, monkeypatch):
    import json

    data = json.loads(mobile_dataset_manifest.read_text())
    prepared = tmp_path / "prepared"
    prepare(mobile_dataset_manifest, Path(data["root"]), prepared, "mobile")
    monkeypatch.setenv("WORLD_SIZE", "32")
    args = SimpleNamespace(
        prepared=prepared,
        derived=tmp_path / "derived",
        weights_root=tmp_path / "weights",
        out=tmp_path / "train",
        track="mobile",
        steps=10,
        epochs=5,
        batch_size=2,
        grad_accum=16,
        workers=2,
        save_every=10,
        eval_every=0,
        seed=42,
    )
    config = build_config(args)
    from sharpa_policy_zoo.fastwam.train_gpu import training_contract

    assert training_contract(config)["lr_scheduler_type"] == "cosine"
    assert config.learning_rate == 1e-4 and config.weight_decay == 0.01
    assert config.runtime.expected_world_size == 32
    assert config.model.proprio_dim == config.model.action_dit_config.action_dim == 69
    assert config.data.train._target_ == "sharpa_policy_zoo.fastwam.torch_data.D01Dataset"
    assert config.paths.manifest == str(prepared / "manifest.json")


def test_default_recipe_uses_official_global_batch(mobile_dataset_manifest, tmp_path, monkeypatch):
    import json

    from sharpa_policy_zoo.fastwam.train import GLOBAL_BATCH, gradient_accumulation, main

    data = json.loads(mobile_dataset_manifest.read_text())
    prepared = tmp_path / "prepared"
    prepare(mobile_dataset_manifest, Path(data["root"]), prepared, "mobile")
    monkeypatch.setenv("WORLD_SIZE", "32")
    out = tmp_path / "train"
    argv = ["--prepared", str(prepared), "--derived", str(tmp_path / "derived"), "--weights-root", str(tmp_path / "w")]
    assert main(argv + ["--out", str(out), "--plan-only"]) == 0
    from omegaconf import OmegaConf

    config = OmegaConf.load(out / "requested-config.yaml")
    assert GLOBAL_BATCH == 1024 and config.num_epochs == 5
    assert config.batch_size == 8 and config.gradient_accumulation_steps == 4
    assert gradient_accumulation(1024, 16, 8) == 8
    with pytest.raises(AssertionError):
        gradient_accumulation(1024, 3, 32)
