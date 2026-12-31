# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Locate FTP-1 checkpoints of a training run and released checkpoints without a step."""

from sharpa_policy_zoo.ftp1.policy_model import resolve_checkpoint


def _checkpoint(path):
    path.mkdir(parents=True, exist_ok=True)
    (path / "model.safetensors").touch()
    (path / "normalization").mkdir()
    return path


def test_released_checkpoint_resolves_without_step(tmp_path):
    release = _checkpoint(tmp_path / "release")
    assert resolve_checkpoint(release, None) == release


def test_step_checkpoint_resolves_in_run_layouts(tmp_path):
    bench = _checkpoint(tmp_path / "bench" / "checkpoints" / "100")
    assert resolve_checkpoint(tmp_path / "bench", 100) == bench
    trained = _checkpoint(tmp_path / "work" / "checkpoints" / "ftp1" / "exp" / "100")
    assert resolve_checkpoint(tmp_path / "work", 100) == trained
