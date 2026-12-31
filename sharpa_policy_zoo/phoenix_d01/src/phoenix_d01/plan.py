# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Prepare a CPU-inspectable recipe; execution still requires assigned GPUs and pilot acceptance."""

import argparse
import json
from pathlib import Path

from phoenix_d01.augment import ROBOTWIN_AUGMENTATION
from phoenix_d01.contract import CONTRACT
from phoenix_d01.io import atomic_json, file_sha256, verify
from phoenix_d01.prepare import PREPARED_SCHEMA
from phoenix_d01.training_state import RECIPE_SCHEMA, geometry


def make_recipe(prepared, *, world_size=32, micro_batch=8, accumulation=2, epochs=5, visual_features="online"):
    """Return the official Phoenix RoboTwin post-training recipe adapted to D01.

    Global batch 512, AdamW 5e-5 (betas 0.9/0.95 as upstream ``wam.trainer``) cosine to 5e-7 with 5% warmup,
    weight decay 0.01, seed 42, no activation checkpointing (official robotwin_posttrain).
    Online visual features enable the official train-only RGB augmentation; cached ones cannot.
    """
    prepared = Path(prepared)
    marker = verify(prepared, PREPARED_SCHEMA)
    return dict(
        schema=RECIPE_SCHEMA,
        contract=CONTRACT,
        world_size=world_size,
        micro_batch=micro_batch,
        accumulation=accumulation,
        epochs=epochs,
        train_windows=marker["windows"]["train"],
        val_windows=marker["windows"]["val"],
        zero_stage=2,
        ema=False,
        attention_backend="sdpa_math",
        visual_features=visual_features,
        augmentation=ROBOTWIN_AUGMENTATION if visual_features == "online" else "none",
        loader_workers=8 if visual_features == "online" else 0,
        lr=5e-5,
        adam_betas=[0.9, 0.95],
        adam_eps=1e-8,
        activation_checkpointing=False,
        warmup_fraction=0.05,
        min_lr_ratio=0.01,
        weight_decay=0.01,
        seed=42,
        save_every=5000 if visual_features == "online" else 1000,
        sampler="epoch_permutation_pad_to_global_batch",
        prepared_sha256=file_sha256(prepared / "COMPLETE.json"),
        cache_complete_sha256=None,
        text_features_complete_sha256=None,
        initialization_complete_sha256=None,
        code_sha256={p.name: file_sha256(p) for p in Path(__file__).parent.glob("*.py")},
        recipe_status="candidate_GPU_profile_pending",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--visual-features", choices=["online", "cached"], default="online")
    parser.add_argument("--cache", type=Path, help="Frozen visual cache (cached visual features only)")
    parser.add_argument("--text-features", type=Path, help="Prompt features (online visual features only)")
    parser.add_argument("--initialization", type=Path)
    parser.add_argument("--world-size", type=int, default=32)
    parser.add_argument("--micro-batch", type=int, default=8)
    parser.add_argument("--accumulation", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--loader-workers", type=int, help="Online RGB loader processes per rank (default 8)")
    parser.add_argument(
        "--activation-checkpointing",
        action="store_true",
        help="Recompute expert blocks and mixed attention (memory fallback; official recipe keeps it off)",
    )
    parser.add_argument("--precision", choices=["fp32-sdpa", "bf16-flex"], default="bf16-flex")
    parser.add_argument("--precision-report", type=Path)
    parser.add_argument("--acceptance-pilot-cache", action="store_true")
    args = parser.parse_args()
    recipe = make_recipe(
        args.prepared,
        world_size=args.world_size,
        micro_batch=args.micro_batch,
        accumulation=args.accumulation,
        epochs=args.epochs,
        visual_features=args.visual_features,
    )
    recipe["activation_checkpointing"] = args.activation_checkpointing
    online = args.visual_features == "online"
    if online and (args.cache or args.acceptance_pilot_cache or args.precision != "bf16-flex"):
        raise ValueError("Online visual training takes --text-features and the BF16 recipe, not a visual cache")
    if not online and args.text_features:
        raise ValueError("Cached visual training reads prompt features from its cache")
    if args.loader_workers is not None:
        if not online:
            raise ValueError("Loader workers apply to online visual training")
        recipe["loader_workers"] = args.loader_workers
    if args.precision == "bf16-flex":
        if not args.precision_report:
            raise ValueError("BF16/Flex training requires the real-GPU numerical probe report")
        probe = json.loads(args.precision_report.read_text())
        if (
            probe.get("passed") is not True
            or probe.get("real_gpu") is not True
            or probe.get("parameter_dtype") != "bfloat16"
            or not probe.get("independent_attention_checks")
        ):
            raise ValueError("BF16/Flex numerical probe did not pass")
        recipe.update(
            parameter_dtype="bfloat16",
            attention_backend="flex",
            zero_stage=1,
            deterministic_algorithms=False,
            recipe_status="measured_bf16_flex_formal_candidate",
            precision_probe_sha256=file_sha256(args.precision_report),
        )
    for field, path in [
        ("cache_complete_sha256", args.cache),
        ("text_features_complete_sha256", args.text_features),
        ("initialization_complete_sha256", args.initialization),
    ]:
        if path:
            recipe[field] = file_sha256(path / "COMPLETE.json")
    if args.text_features:
        from phoenix_d01.text_features import TextFeatures

        features = TextFeatures(args.text_features, args.prepared)
        recipe["runtime"] = {**features.contract["runtime"], "deepspeed": "0.18.9"}
    if args.cache:
        contract = json.loads((args.cache / "contract.json").read_text())
        recipe["runtime"] = {**contract["runtime"], "deepspeed": "0.18.9"}
        if args.acceptance_pilot_cache:
            if contract["scope"] != "pilot":
                raise ValueError("Acceptance requires an explicitly bounded pilot cache")
            recipe.update(
                purpose="bounded_gpu_acceptance",
                train_windows=contract["counts"]["train"],
                val_windows=contract["counts"]["val"],
                recipe_status="bounded_acceptance_only",
                checkpoint_min_step=2,
            )
    elif args.acceptance_pilot_cache:
        raise ValueError("Acceptance requires the completed pilot cache")
    if args.output.exists():
        raise FileExistsError(args.output)
    atomic_json(args.output, recipe)
    print(json.dumps(dict(recipe=str(args.output), **geometry(recipe), gpu_started=False)))


if __name__ == "__main__":
    main()
