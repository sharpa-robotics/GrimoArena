# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Verify the mixed and the absolute action representation."""

import json
import numpy as np

import pytest

from sharpa_policy_protocol.dataset import DatasetManifest
from sharpa_policy_zoo.openwam.cache.cache_data import prepare_dataset
from sharpa_policy_zoo.openwam.contract import MIXED_ACTION_MODE, decode_actions, encode_actions, validate_bounds
from sharpa_policy_zoo.openwam.data import DataConfig, OpenWAMDataset
from sharpa_policy_zoo.openwam.tests_cpu.test_mobile import write_episode


def test_absolute_and_mixed_chunks_have_distinct_semantics():
    anchor = np.full(69, 10, np.float32)
    commands = np.full((32, 69), 12, np.float32)
    commands[1, :58] = 13
    encoded = encode_actions(commands, anchor, "mobile", MIXED_ACTION_MODE)
    np.testing.assert_array_equal(encoded[0, :58], 2)
    np.testing.assert_array_equal(encoded[1, :58], 3)
    np.testing.assert_array_equal(encoded[:, 58:], commands[:, 58:])
    np.testing.assert_array_equal(decode_actions(encoded, anchor, "mobile", MIXED_ACTION_MODE), commands)
    np.testing.assert_array_equal(decode_actions(commands, anchor, "mobile", "absolute"), commands)
    assert DataConfig.from_payload({"track": "mobile"}).action_mode == "absolute"
    assert DataConfig(track="mobile").action_mode == MIXED_ACTION_MODE


def test_mixed_statistics_and_samples_use_same_anchor(tmp_path):
    state, action = write_episode(tmp_path / "data", "train", 40)
    write_episode(tmp_path / "data", "val", 4, offset=100)
    manifest = DatasetManifest(tmp_path / "data", "push the chair", ["train"], ["val"], {}, {"train": 35})
    config = DataConfig(track="mobile", color_jitter=0)
    output = tmp_path / "prepared"
    output.mkdir()
    entries = prepare_dataset(manifest, output, config)
    assert entries["train"]["num_rows"] == 35
    ranges = validate_bounds(json.loads((output / "normalization.json").read_text()), "mobile")
    assert ranges["version"] == 3 and ranges["action_mode"] == MIXED_ACTION_MODE
    # The large validation offset must never affect train-only bounds.
    assert ranges["state"][1].max() < 10
    dataset = OpenWAMDataset(manifest, "train", augment=False, config=config)
    try:
        sample = dataset[2]
        np.testing.assert_allclose(sample["action"][:, :58], action[3:35, :58] - state[2, :58], atol=1e-7)
        np.testing.assert_array_equal(sample["action"][:, 58:], action[3:35, 58:])
        assert len(dataset) == 34
    finally:
        dataset.close()
    # An absolute config cannot silently reuse mixed-action normalization.
    with pytest.raises(ValueError, match="representation"):
        OpenWAMDataset(
            manifest,
            "train",
            statistics=output / "normalization.json",
            config=DataConfig(track="mobile", color_jitter=0, action_mode="absolute"),
        )


def test_default_training_disables_augmentation_for_frozen_cache(tmp_path):
    write_episode(tmp_path / "data", "train", 34)
    manifest = DatasetManifest(tmp_path / "data", "push the chair", ["train"], [], {})
    dataset = OpenWAMDataset(manifest, "train", config=DataConfig(track="mobile"))
    try:
        assert dataset.jitter is None
    finally:
        dataset.close()


@pytest.mark.parametrize("mode,version", [("absolute", 2), (MIXED_ACTION_MODE, 3)])
def test_export_restores_actions_using_its_declared_representation(tmp_path, monkeypatch, mode, version):
    import torch
    from dataclasses import asdict
    from types import SimpleNamespace

    from sharpa_policy_protocol.frames import make_obs_frame
    from sharpa_policy_protocol.spec import D01, MOBILE
    from sharpa_policy_zoo.openwam import policy_model as module
    from sharpa_policy_zoo.openwam.export_checkpoint import export_final
    from sharpa_policy_zoo.openwam.tests_cpu.test_mobile import TinyProjectionFixture, foundation_config

    state, _ = write_episode(tmp_path / "data", "train", 35)
    manifest = DatasetManifest(tmp_path / "data", "push chair", ["train"], [], {})
    config = DataConfig(track="mobile", action_mode=mode, color_jitter=0)
    cache = tmp_path / "cache"
    cache.mkdir()
    prepare_dataset(manifest, cache, config)
    (cache / "contract.json").write_text(json.dumps({"data_config": asdict(config)}))
    import hashlib

    (cache / "COMPLETE.json").write_text(
        json.dumps({
            "contract_sha256": hashlib.sha256((cache / "contract.json").read_bytes()).hexdigest(),
            "normalization_sha256": hashlib.sha256((cache / "normalization.json").read_bytes()).hexdigest(),
        })
    )
    weights = tmp_path / "weights"
    (weights / "tokenizer").mkdir(parents=True)
    (weights / "tokenizer/test.json").write_text("{}")
    final = tmp_path / "export"
    architecture = foundation_config(69)
    export_final(final, architecture, TinyProjectionFixture(69).state_dict(), weights, cache, 123)
    assert json.loads((final / "d01_config.json").read_text())["version"] == version

    class Generator(TinyProjectionFixture):
        def __init__(self):
            torch.nn.Module.__init__(self)
            self.action_backbone = self.video_backbone = SimpleNamespace(shift_action=1, shift_video=1)
            self.action_scheduler = self.video_scheduler = object()

        def generate(self, **kwargs):
            return {"actions": np.zeros((32, 69), np.float32)}

    monkeypatch.setattr(module, "make_schedule", lambda *a, **k: object())
    monkeypatch.setattr(module, "build_architecture_from_ckpt_dir", lambda *a, **k: (None, Generator(), architecture))
    policy = module.D01InferencePolicy(final, device="cpu")
    images = {c.key: np.zeros((c.height, c.width, 3), np.uint8) for c in D01.cameras}
    frame = make_obs_frame(0, "push chair", images, MOBILE.split(state[3], D01))
    result = policy.predict(frame)
    lo, hi = policy.ranges["action"]
    expected = (hi + lo) / 2
    if mode != "absolute":
        expected[:58] += state[3, :58]
    np.testing.assert_allclose(result[0], expected, atol=1e-6)
