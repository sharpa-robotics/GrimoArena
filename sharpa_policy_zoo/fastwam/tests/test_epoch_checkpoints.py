# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import json
import torch
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

from sharpa_policy_zoo.fastwam.run_loop import train_loop


def make_trainer(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda value: None)
    monkeypatch.setattr(torch.distributed, "broadcast", lambda value, src: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 0)
    accelerator = SimpleNamespace(
        accumulate=lambda model: nullcontext(),
        autocast=nullcontext,
        sync_gradients=True,
        backward=lambda loss: None,
        clip_grad_norm_=lambda *args: None,
        optimizer_step_was_skipped=False,
        device="cpu",
        num_processes=1,
        is_main_process=True,
        wait_for_everyone=lambda: None,
    )
    optimizer = SimpleNamespace(step=lambda: None, zero_grad=lambda **kwargs: None, param_groups=[{"lr": 1e-4}])
    model = SimpleNamespace(training_loss=lambda sample: (torch.tensor(1.0), {}), parameters=lambda: [])
    trainer = SimpleNamespace(
        _set_dit_only_train_mode=lambda: None,
        global_step=0,
        cfg={},
        train_loader=[0, 1],
        batch_in_epoch=0,
        train_sampler=SimpleNamespace(clear_resume_batch_offset=lambda: None),
        epoch=0,
        max_steps=4,
        accelerator=accelerator,
        model=model,
        max_grad_norm=1.0,
        optimizer=optimizer,
        scheduler=SimpleNamespace(step=lambda: None),
        batch_size=1,
        output_dir=str(tmp_path),
        log_every=100,
        save_every=100,
    )
    saved = []

    def save():
        saved.append((trainer.global_step, trainer.epoch, trainer.batch_in_epoch))
        state = tmp_path / f"checkpoints/state/step_{trainer.global_step:06d}"
        state.mkdir(parents=True, exist_ok=True)
        (state / "COMPLETE.json").write_text(
            json.dumps(dict(step=trainer.global_step, world_size=1, weights_bytes=123, completed_at=1.0))
        )

    trainer.save_checkpoint = save
    return trainer, saved


def test_epoch_boundaries_commit_before_next_epoch_and_final_exit(tmp_path, monkeypatch):
    trainer, saved = make_trainer(tmp_path, monkeypatch)
    train_loop(trainer, event=Mock())
    assert saved == [(2, 0, 2), (4, 1, 2)]
    for epoch, step in [(1, 2), (2, 4)]:
        record = json.loads((tmp_path / f"checkpoints/epochs/epoch_{epoch:02d}.json").read_text())
        assert record["epoch"] == epoch and record["step"] == step


def test_mid_epoch_stop_is_not_published_as_a_completed_epoch(tmp_path, monkeypatch):
    trainer, saved = make_trainer(tmp_path, monkeypatch)
    train_loop(trainer, event=Mock(), stop_after_step=1)
    assert saved == [(1, 0, 1)]
    assert not (tmp_path / "checkpoints/epochs").exists()


def test_explicit_step_horizon_is_not_claimed_as_a_complete_epoch(tmp_path, monkeypatch):
    trainer, saved = make_trainer(tmp_path, monkeypatch)
    trainer.max_steps = 1
    trainer.cfg["max_steps"] = 1
    train_loop(trainer, event=Mock())
    assert saved == [(1, 0, 1)]
    assert not (tmp_path / "checkpoints/epochs").exists()
