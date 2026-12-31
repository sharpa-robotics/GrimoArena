# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Verify retention and storage stops preserve complete checkpoints using sparse CPU fixtures."""

import json

import pytest

from sharpa_policy_zoo.fastwam.run_loop import finalize_checkpoint


def checkpoint(root, step):
    state = root / "checkpoints/state" / f"step_{step:06d}"
    state.mkdir(parents=True)
    (state / "trainer_state.json").write_text("{}")
    weights = root / "checkpoints/weights" / f"step_{step:06d}.pt"
    weights.parent.mkdir(parents=True, exist_ok=True)
    # Sparse length fixture for publication checks; no tensors or model are written.
    with weights.open("wb") as stream:
        stream.truncate(1000000001)
    return state, weights


def test_only_old_completed_unpinned_checkpoints_are_removed(tmp_path):
    run = tmp_path / "train"
    paths = {}
    for step in range(1, 5):
        paths[step] = checkpoint(run, step)
        finalize_checkpoint(run, step, 1, keep=1, pinned_steps=(1,))
    assert paths[1][0].exists() and paths[1][1].exists()
    assert paths[4][0].exists() and paths[4][1].exists()
    assert not paths[2][0].exists() and not paths[3][1].exists()
    partial, _ = checkpoint(run, 5)
    assert not (partial / "COMPLETE.json").exists()
    finalize_checkpoint(run, 4, 1, keep=1, pinned_steps=(1,))
    assert partial.exists(), "Uncommitted checkpoint must never be pruned"


def test_budget_failure_keeps_the_just_committed_checkpoint(tmp_path):
    run = tmp_path / "train"
    state, weights = checkpoint(run, 1)
    with pytest.raises(RuntimeError, match="checkpoint preserved"):
        finalize_checkpoint(run, 1, 1, budget_gib=0.01)
    assert json.loads((state / "COMPLETE.json").read_text())["step"] == 1
    assert weights.exists()
