# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Locate TouchWAM weights of a training run and of a released checkpoint without a step."""

import pytest

from sharpa_policy_zoo.touchwam.policy_model import resolve_checkpoint, weights_name


def test_released_checkpoint_uses_fixed_weights_name(tmp_path):
    (tmp_path / "model.safetensors").touch()
    assert weights_name(None) == "model.safetensors"
    assert resolve_checkpoint(tmp_path, None) == tmp_path
    with pytest.raises(FileNotFoundError):
        resolve_checkpoint(tmp_path, 100)


def test_step_checkpoint_resolves_under_checkpoints(tmp_path):
    step_dir = tmp_path / "checkpoints" / "100"
    step_dir.mkdir(parents=True)
    (step_dir / "checkpoint_step_100.safetensors").touch()
    assert resolve_checkpoint(tmp_path, 100) == step_dir
