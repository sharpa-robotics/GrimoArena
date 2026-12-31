# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import copy
import numpy as np
import random
import torch

import pytest
from phoenix_d01.contract import CONTRACT
from phoenix_d01.training_state import (
    RECIPE_SCHEMA,
    capture_rng,
    deep_speed_config,
    geometry,
    lr_multiplier,
    publish_checkpoint,
    restore_rng,
    sample_indices,
    validate_recipe,
    verify_checkpoint,
)


def recipe(world=2):
    return dict(
        schema=RECIPE_SCHEMA,
        contract=CONTRACT,
        world_size=world,
        micro_batch=2,
        accumulation=2,
        epochs=3,
        train_windows=13,
        zero_stage=2,
        ema=False,
        attention_backend="sdpa_math",
        augmentation="none",
        lr=2.5e-5,
        adam_betas=[0.9, 0.95],
        adam_eps=1e-8,
        activation_checkpointing=False,
        warmup_fraction=0.05,
        min_lr_ratio=0.01,
        save_every=2,
        sampler="epoch_permutation_pad_to_global_batch",
        seed=42,
        weight_decay=0.01,
    )


@pytest.mark.parametrize("world", [1, 2, 8, 32])
def test_epoch_sampler_and_resume(world):
    r = recipe(world)
    g = geometry(r)
    result = [
        i
        for step in range(g["updates_per_epoch"])
        for micro in range(2)
        for rank in range(world)
        for i in sample_indices(r, step, micro, rank)
    ]
    assert sorted(result[:13]) == list(range(13))
    assert len(result) - 13 == g["repeated_windows_per_epoch"]
    cut = g["updates_per_epoch"]
    reference = [
        sample_indices(r, step, micro, rank)
        for step in range(g["total_updates"])
        for micro in range(2)
        for rank in range(world)
    ]
    restarted = [
        sample_indices(r, step, micro, rank)
        for step in range(cut, g["total_updates"])
        for micro in range(2)
        for rank in range(world)
    ]
    assert restarted == reference[cut * 2 * world :]
    assert deep_speed_config(r)["train_batch_size"] == world * 4


def test_real_cpu_optimizer_rng_resume_matches_next_update(tmp_path):
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)
    model = torch.nn.Linear(3, 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: lr_multiplier(step, recipe()))

    def update():
        optimizer.zero_grad()
        value = torch.randn(4, 3) * (np.random.random() + random.random())
        model(value).square().mean().backward()
        optimizer.step()
        scheduler.step()

    update()
    state = copy.deepcopy(
        dict(
            model=model.state_dict(),
            optimizer=optimizer.state_dict(),
            scheduler=scheduler.state_dict(),
            rng=capture_rng(),
        )
    )
    update()
    expected = copy.deepcopy(model.state_dict())
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    restore_rng(state["rng"])
    update()
    for k in expected:
        assert torch.equal(expected[k], model.state_dict()[k])
    assert not torch.cuda.is_initialized()


def fixture_checkpoint(tmp_path, r, *, zip_serialization=True):
    p = tmp_path / "step_00000002.partial"
    p.mkdir()
    torch.save(
        dict(module={"mot.weight": torch.ones(2, 3), "proprio_encoder.weight": torch.zeros(2, 3)}),
        p / "mp_rank_00_model_states.pt",
        _use_new_zipfile_serialization=zip_serialization,
    )
    for i in range(r["world_size"]):
        torch.save(dict(fixture=True), p / f"zero_pp_rank_{i}_mp_rank_00_optim_states.pt")
        torch.save(dict(rng=capture_rng()), p / f"rank_{i}.pt")
    return publish_checkpoint(p, r, 2)


@pytest.mark.parametrize("damage", ["rank", "optimizer", "recipe", "bytes"])
def test_checkpoint_corruption_and_topology_rejected(tmp_path, damage):
    r = recipe()
    path = fixture_checkpoint(tmp_path, r)
    assert verify_checkpoint(path, r)["step"] == 2
    altered = {**r, "world_size": 4}
    with pytest.raises(ValueError):
        verify_checkpoint(path, altered)
    if damage == "rank":
        (path / "rank_0.pt").unlink()
    elif damage == "optimizer":
        next(path.glob("*optim_states.pt")).unlink()
    elif damage == "recipe":
        (path / "recipe.json").write_text("{}")
    else:
        (path / "rank_0.pt").write_bytes(b"corrupt")
    with pytest.raises(ValueError):
        verify_checkpoint(path, r)


def test_acceptance_recipe_cannot_expand_to_formal_workload():
    r = {
        **recipe(32),
        "purpose": "bounded_gpu_acceptance",
        "micro_batch": 1,
        "accumulation": 1,
        "epochs": 4,
        "train_windows": 64,
    }
    assert geometry(r)["total_updates"] == 8
    for change in ({"train_windows": 65}, {"epochs": 5}, {"world_size": 64}):
        with pytest.raises(ValueError, match="Acceptance"):
            geometry({**r, **change})


def test_measured_bf16_recipe_keeps_geometry_and_rejects_mixed_precision_contracts():
    r = {
        **recipe(32),
        "micro_batch": 16,
        "accumulation": 2,
        "parameter_dtype": "bfloat16",
        "attention_backend": "flex",
        "zero_stage": 1,
        "deterministic_algorithms": False,
    }
    assert geometry(r)["global_batch"] == 1024
    config = deep_speed_config(r)
    assert config["bf16"]["enabled"] and config["zero_optimization"]["stage"] == 1
    assert "torch_autocast" not in config
    for change in (
        {"zero_stage": 2},
        {"attention_backend": "sdpa_math"},
        {"parameter_dtype": "float16"},
        {"deterministic_algorithms": "false"},
    ):
        with pytest.raises(ValueError):
            validate_recipe({**r, **change})


def test_zero_param_groups_keep_each_rank_partition_below_int32():
    from phoenix_d01.train import zero_param_groups

    class Sized:
        def __init__(self, numel):
            self.size = numel

        def numel(self):
            return self.size

    parameters = [Sized(n) for n in (2**30, 2**30, 2**30, 2**29, 7)]
    for world in (1, 2, 3, 32):
        groups = zero_param_groups(parameters, world)
        assert [p for group in groups for p in group["params"]] == parameters
        assert all(sum(p.numel() for p in group["params"]) / world < 2**31 for group in groups)
    assert len(zero_param_groups(parameters, 32)) == 1
    assert len(zero_param_groups(parameters, 2)) == 3
