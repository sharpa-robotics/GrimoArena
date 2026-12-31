# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Reject malformed service metadata before constructing any model."""

import json

import pytest

from sharpa_policy_protocol.dataset import DatasetManifest
from sharpa_policy_protocol.spec import D01, MOBILE
from sharpa_policy_zoo.openwam import policy_model as module
from sharpa_policy_zoo.openwam.contract import MIXED_ACTION_MODE, vector_names, vector_units
from sharpa_policy_zoo.openwam.data import DataConfig, OpenWAMDataset
from sharpa_policy_zoo.openwam.tests_cpu.test_mobile import write_episode


@pytest.mark.parametrize(
    "field,value",
    [
        ("joint_names", list(reversed(vector_names("mobile")))),
        ("units", "rad"),
        ("cameras", list(reversed(MOBILE.camera_keys))),
        ("control_hz", 50),
        ("embodiment", "other_robot"),
        ("action_mode", "incremental_delta"),
        ("image_height", 383),
        ("image_height", 384.0),
        ("image_width", 0),
        ("video_stride", 0),
        ("action_horizon", 31),
        ("action_horizon", 32.0),
        ("denoise_steps", 0),
        ("denoise_steps", 1.5),
    ],
)
def test_bad_export_metadata_fails_before_model_load(tmp_path, monkeypatch, field, value):
    spec = {
        "version": 3,
        "track": "mobile",
        "embodiment": D01.name,
        "control_hz": 30,
        "joint_names": vector_names("mobile"),
        "units": vector_units("mobile"),
        "cameras": list(MOBILE.camera_keys),
        "action_mode": MIXED_ACTION_MODE,
        "image_height": 384,
        "image_width": 320,
        "video_stride": 4,
        "action_horizon": 32,
        "denoise_steps": 10,
        **{field: value},
    }
    (tmp_path / "d01_config.json").write_text(json.dumps(spec))
    (tmp_path / "EXPORT_COMPLETE").write_text("20\n")

    def forbidden(*args, **kwargs):
        pytest.fail("Invalid metadata reached model construction")

    monkeypatch.setattr(module, "build_architecture_from_ckpt_dir", forbidden)
    with pytest.raises(ValueError):
        module.D01InferencePolicy(tmp_path, device="cpu")


def test_training_rejects_empty_task_instruction(tmp_path):
    write_episode(tmp_path / "data", "train", 3)
    manifest = DatasetManifest(tmp_path / "data", "", ["train"], [], {})
    with pytest.raises(ValueError, match="instruction"):
        OpenWAMDataset(manifest, "train", config=DataConfig(track="mobile"))


def test_export_weights_of_released_and_step_exports(tmp_path):
    (tmp_path / "EXPORT_COMPLETE").write_text("release\n")
    assert module.export_weights(tmp_path) == ("release", tmp_path / "model.safetensors")
    (tmp_path / "EXPORT_COMPLETE").write_text("100\n")
    assert module.export_weights(tmp_path) == ("100", tmp_path / "checkpoint_step_100.safetensors")
