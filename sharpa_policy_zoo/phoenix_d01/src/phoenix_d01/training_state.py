# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Topology-independent epoch sampling and full optimizer/RNG checkpoint identity."""

import math
import numpy as np
import random
import torch
from functools import lru_cache
from pathlib import Path

from phoenix_d01.contract import CONTRACT
from phoenix_d01.io import atomic_json, json_sha256, publish, verify

RECIPE_SCHEMA = "phoenix.d01.training.v1"
CHECKPOINT_SCHEMA = "phoenix.d01.training_checkpoint.v2"


def validate_recipe(recipe):
    if recipe.get("schema") != RECIPE_SCHEMA or recipe.get("contract") != CONTRACT:
        raise ValueError("Wrong training recipe/contract")
    for key in ("world_size", "micro_batch", "accumulation", "epochs", "train_windows", "save_every"):
        if type(recipe.get(key)) is not int or recipe[key] < 1:
            raise ValueError(f"Invalid positive integer: {key}")
    precision = (recipe.get("parameter_dtype", "float32"), recipe.get("attention_backend"), recipe.get("zero_stage"))
    if precision not in (("float32", "sdpa_math", 2), ("bfloat16", "flex", 1)):
        raise ValueError("Unsupported parameter/attention/ZeRO precision recipe")
    if recipe.get("ema") is not False:
        raise ValueError("Only no-EMA training is supported")
    from phoenix_d01.augment import ROBOTWIN_AUGMENTATION

    visual = recipe.get("visual_features", "cached")
    if visual not in ("cached", "online") or recipe.get("augmentation") not in ("none", ROBOTWIN_AUGMENTATION):
        raise ValueError("Unknown visual feature source or augmentation")
    if visual == "cached" and recipe["augmentation"] != "none":
        raise ValueError("Frozen visual features cannot carry per-step RGB augmentation")
    if visual == "online" and (
        precision[0] != "bfloat16"
        or recipe.get("purpose") == "bounded_gpu_acceptance"
        or type(recipe.get("loader_workers")) is not int
        or recipe["loader_workers"] < 0
    ):
        raise ValueError("Online visual training uses the BF16 recipe and an explicit loader worker count")
    if "deterministic_algorithms" in recipe and type(recipe["deterministic_algorithms"]) is not bool:
        raise ValueError("Invalid deterministic-algorithms setting")
    if recipe.get("sampler") != "epoch_permutation_pad_to_global_batch":
        raise ValueError("Unknown sampler semantics")
    if "keep_periodic_checkpoints" in recipe and (
        type(recipe["keep_periodic_checkpoints"]) is not int or recipe["keep_periodic_checkpoints"] < 1
    ):
        raise ValueError("Invalid periodic checkpoint retention")
    if "run_storage_cap_gib" in recipe and (
        type(recipe["run_storage_cap_gib"]) not in (int, float)
        or not math.isfinite(recipe["run_storage_cap_gib"])
        or recipe["run_storage_cap_gib"] <= 0
    ):
        raise ValueError("Invalid training-output storage cap")
    betas = recipe.get("adam_betas")
    if (
        not isinstance(betas, list)
        or len(betas) != 2
        or not all(type(b) is float and 0 <= b < 1 for b in betas)
        or type(recipe.get("adam_eps")) is not float
        or not 0 < recipe["adam_eps"] < 1e-3
        or type(recipe.get("activation_checkpointing")) is not bool
    ):
        raise ValueError("Recipe must state AdamW betas/eps and activation checkpointing")
    if not 0 < recipe.get("lr", 0) <= 1e-3 or not 0 <= recipe.get("warmup_fraction", -1) <= 1:
        raise ValueError("Invalid optimizer/scheduler settings")
    if (
        type(recipe.get("seed")) is not int
        or not 0 <= recipe.get("min_lr_ratio", -1) <= 1
        or not 0 <= recipe.get("weight_decay", -1) <= 1
    ):
        raise ValueError("Invalid seed, minimum LR or weight decay")
    if recipe.get("purpose") == "bounded_gpu_acceptance":
        updates = (
            math.ceil(recipe["train_windows"] / (recipe["world_size"] * recipe["micro_batch"] * recipe["accumulation"]))
            * recipe["epochs"]
        )
        if recipe["train_windows"] > 64 or recipe["world_size"] > 32 or updates > 8:
            raise ValueError("Acceptance is limited to 64 windows, 32 ranks and 8 optimizer updates")
        minimum = recipe.get("checkpoint_min_step", 1)
        if type(minimum) is not int or not 1 <= minimum <= updates:
            raise ValueError("Invalid acceptance checkpoint start")
    elif recipe.get("checkpoint_min_step", 1) != 1:
        raise ValueError("Formal training keeps all epoch checkpoints")
    return recipe


def geometry(recipe):
    validate_recipe(recipe)
    batch = recipe["world_size"] * recipe["micro_batch"] * recipe["accumulation"]
    per_epoch = math.ceil(recipe["train_windows"] / batch)
    return dict(
        global_batch=batch,
        updates_per_epoch=per_epoch,
        total_updates=per_epoch * recipe["epochs"],
        repeated_windows_per_epoch=per_epoch * batch - recipe["train_windows"],
    )


@lru_cache(maxsize=1)
def epoch_order(size, seed, epoch):
    return np.random.default_rng(seed + epoch).permutation(size)


def sample_indices(recipe, step, micro, rank):
    spec = geometry(recipe)
    if not (
        0 <= step < spec["total_updates"] and 0 <= micro < recipe["accumulation"] and 0 <= rank < recipe["world_size"]
    ):
        raise ValueError("Sampler cursor outside recipe")
    epoch, within = divmod(step, spec["updates_per_epoch"])
    offset = ((within * recipe["accumulation"] + micro) * recipe["world_size"] + rank) * recipe["micro_batch"]
    order = epoch_order(recipe["train_windows"], recipe["seed"], epoch)
    return order[(offset + np.arange(recipe["micro_batch"])) % len(order)].tolist()


def lr_multiplier(step, recipe):
    total = geometry(recipe)["total_updates"]
    warmup = max(1, int(total * recipe["warmup_fraction"]))
    if step < warmup:
        return (step + 1) / warmup
    progress = min(1, (step - warmup) / max(1, total - warmup))
    return recipe["min_lr_ratio"] + (1 - recipe["min_lr_ratio"]) * 0.5 * (1 + math.cos(math.pi * progress))


def deep_speed_config(recipe):
    validate_recipe(recipe)
    if recipe.get("parameter_dtype", "float32") == "bfloat16":
        # Exact optimizer precision and bucket settings used in the32-rank
        # global1024 performance run; Adam master parameters/moments stay FP32.
        return dict(
            train_micro_batch_size_per_gpu=recipe["micro_batch"],
            gradient_accumulation_steps=recipe["accumulation"],
            train_batch_size=geometry(recipe)["global_batch"],
            bf16={"enabled": True},
            fp16={"enabled": False},
            gradient_clipping=1,
            zero_optimization=dict(
                stage=1,
                overlap_comm=False,
                contiguous_gradients=False,
                reduce_bucket_size=200_000_000,
                allgather_bucket_size=200_000_000,
            ),
            zero_allow_untested_optimizer=True,
        )
    return dict(
        train_micro_batch_size_per_gpu=recipe["micro_batch"],
        gradient_accumulation_steps=recipe["accumulation"],
        train_batch_size=geometry(recipe)["global_batch"],
        bf16={"enabled": False},
        fp16={"enabled": False},
        torch_autocast={"enabled": True, "dtype": "bfloat16", "lower_precision_safe_modules": []},
        data_types={"grad_accum_dtype": "fp32"},
        communication_data_type="fp32",
        gradient_clipping=1,
        zero_optimization=dict(
            stage=2,
            overlap_comm=False,
            contiguous_gradients=True,
            reduce_scatter=True,
            reduce_bucket_size=16_000_000,
            allgather_bucket_size=16_000_000,
        ),
        zero_allow_untested_optimizer=True,
    )


def capture_rng(*, cuda=False):
    value = dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state())
    if cuda:
        value["cuda"] = torch.cuda.get_rng_state()
    return value


def restore_rng(value):
    random.setstate(value["python"])
    np.random.set_state(value["numpy"])
    torch.set_rng_state(value["torch"])
    if "cuda" in value:
        torch.cuda.set_rng_state(value["cuda"])


def checkpoint_metadata(recipe, step):
    spec = geometry(recipe)
    if type(step) is not int or not 0 < step <= spec["total_updates"]:
        raise ValueError("Invalid checkpoint step")
    return dict(
        step=step,
        recipe_sha256=json_sha256(recipe),
        world_size=recipe["world_size"],
        global_samples=step * spec["global_batch"],
        micro_steps=step * recipe["accumulation"],
        scheduler_total_updates=spec["total_updates"],
        ema=False,
    )


def publish_checkpoint(partial, recipe, step):
    partial = Path(partial)
    atomic_json(partial / "recipe.json", recipe)
    metadata = checkpoint_metadata(recipe, step)
    atomic_json(partial / "checkpoint_metadata.json", metadata)
    names = [p.name for p in partial.iterdir() if p.is_file()]
    if (
        sum(n.endswith("model_states.pt") for n in names) != 1
        or sum(n.endswith("optim_states.pt") for n in names) != recipe["world_size"]
        or not all(f"rank_{r}.pt" in names for r in range(recipe["world_size"]))
    ):
        raise ValueError("Incomplete model/optimizer/RNG rank files")
    final = partial.with_name(f"step_{step:08d}")
    publish(partial, final, dict(schema=CHECKPOINT_SCHEMA, **metadata))
    return final


def verify_checkpoint(path, recipe, *, deep=True):
    import json

    marker = verify(path, CHECKPOINT_SCHEMA, deep=deep)
    expected = checkpoint_metadata(recipe, marker["step"])
    if any(marker.get(k) != v for k, v in expected.items()):
        raise ValueError("Checkpoint topology, sampler or recipe mismatch")
    if json.loads((Path(path) / "recipe.json").read_text()) != recipe:
        raise ValueError("Checkpoint recipe bytes changed")
    if json.loads((Path(path) / "checkpoint_metadata.json").read_text()) != expected:
        raise ValueError("Checkpoint sampler metadata changed")
    names = set(marker["files"])
    if (
        sum(n.endswith("model_states.pt") for n in names) != 1
        or sum(n.endswith("optim_states.pt") for n in names) != recipe["world_size"]
        or not all(f"rank_{r}.pt" in names for r in range(recipe["world_size"]))
    ):
        raise ValueError("Checkpoint misses model/optimizer/RNG files")
    return marker
