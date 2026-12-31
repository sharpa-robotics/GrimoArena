# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0


import json
import torch

import pytest
from phoenix_d01.run_storage import prepare_output, retain_checkpoints, storage_within_budget
from phoenix_d01.training_state import publish_checkpoint, verify_checkpoint
from test_training import recipe


def checkpoint(run, value, step):
    partial = run / "checkpoints" / f"step_{step:08d}.partial"
    partial.mkdir(parents=True)
    torch.save(dict(module={"weight": torch.ones(2)}), partial / "mp_rank_00_model_states.pt")
    for rank in range(value["world_size"]):
        torch.save(dict(fixture=True), partial / f"zero_pp_rank_{rank}_mp_rank_00_optim_states.pt")
        torch.save(dict(fixture=True), partial / f"rank_{rank}.pt")
    return publish_checkpoint(partial, value, step)


def test_retention_preserves_every_epoch_and_two_periodic_states(tmp_path):
    value = {**recipe(), "keep_periodic_checkpoints": 2}
    paths = {step: checkpoint(tmp_path, value, step) for step in range(1, 7)}
    partial = tmp_path / "checkpoints/step_00000007.partial"
    partial.mkdir()
    (partial / "diagnostic").write_text("preserve")
    result = retain_checkpoints(tmp_path, value)
    assert [r["step"] for r in result["deleted"]] == [1]
    assert not paths[1].exists() and partial.is_dir()
    for step in [2, 3, 4, 5, 6]:
        assert verify_checkpoint(paths[step], value)["step"] == step


def test_resume_ownership_pins_ancestor_and_preserves_existing_metrics(tmp_path):
    run = tmp_path / "run"
    value = {**recipe(), "keep_periodic_checkpoints": 1}
    lock = prepare_output(run, value)
    (run / "metrics_rank_0.jsonl").write_text("prior evidence\n")
    paths = {step: checkpoint(run, value, step) for step in range(1, 7)}
    with pytest.raises(FileExistsError):
        prepare_output(run, value)
    with pytest.raises(BlockingIOError):
        prepare_output(run, value, paths[1])
    lock.close()
    resumed = prepare_output(run, value, paths[1])
    retain_checkpoints(run, value)
    assert paths[1].is_dir() and paths[5].is_dir()
    assert not paths[3].exists()
    assert (run / "metrics_rank_0.jsonl").read_text() == "prior evidence\n"
    with pytest.raises(ValueError):
        prepare_output(run, {**value, "seed": 43}, paths[1])
    resumed.close()


def test_foreign_checkpoint_aborts_retention_before_any_deletion(tmp_path):
    value = {**recipe(), "keep_periodic_checkpoints": 1}
    paths = [checkpoint(tmp_path, value, step) for step in range(1, 6)]
    checkpoint(tmp_path, {**value, "seed": 43}, 6)
    with pytest.raises(ValueError):
        retain_checkpoints(tmp_path, value)
    assert all(p.exists() for p in paths)


def test_acceptance_artifacts_and_symlink_targets_are_preserved(tmp_path):
    value = {**recipe(), "purpose": "bounded_gpu_acceptance", "keep_periodic_checkpoints": 1}
    paths = [checkpoint(tmp_path, value, step) for step in range(1, 7)]
    assert retain_checkpoints(tmp_path, value)["deleted"] == []
    assert all(p.exists() for p in paths)
    formal = {**recipe(), "keep_periodic_checkpoints": 1}
    other = tmp_path / "other"
    target = checkpoint(other, formal, 1)
    (other / "checkpoints/step_00000002").symlink_to(target, target_is_directory=True)
    with pytest.raises(ValueError):
        retain_checkpoints(other, formal)
    assert target.is_dir()


def test_storage_budget_reports_without_removing_data(tmp_path):
    (tmp_path / "weights").write_bytes(b"x" * 4096)
    assert not storage_within_budget(tmp_path, {"run_storage_cap_gib": 0.000001})
    assert (tmp_path / "weights").stat().st_size == 4096
    assert json.loads((tmp_path / "storage-latest.json").read_text())["within_budget"] is False
