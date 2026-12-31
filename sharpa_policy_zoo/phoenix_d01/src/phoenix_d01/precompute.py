# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Assigned-GPU, restartable frozen-feature encoding; no optimizer is constructed.

``--text-only`` publishes just the T5 prompt features that online-visual training needs.
"""

import argparse
import json
import os
from pathlib import Path


def encode_prompts_only(args):
    """Publish the T5 prompt features of ``args.prepared`` at ``args.output``."""
    import torch

    from phoenix_d01.d01_policy import build_d01_model
    from phoenix_d01.prepare import validate_sources
    from phoenix_d01.text_features import encode_text_features, text_contract, write_text_features

    validate_sources(args.prepared)
    contract = text_contract(args.prepared)
    model = build_d01_model(args.prepared / "core.json", args.upstream_root, load_text_encoder=True)
    with torch.no_grad():
        path = write_text_features(
            args.prepared, args.output, contract, lambda instruction: encode_text_features(model, instruction)
        )
    print(json.dumps(dict(text_features=str(path), prompts=len(contract["instructions"]))), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--upstream-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shard-size", type=int, default=128)
    parser.add_argument("--pilot-windows", type=int, help="Bounded pilot, 1..64 selected windows per split")
    parser.add_argument("--pilot-report", type=Path)
    parser.add_argument("--initialization", type=Path)
    parser.add_argument("--allow-full-cache", action="store_true")
    parser.add_argument("--storage-cap-gib", type=float)
    parser.add_argument("--text-only", action="store_true", help="Encode only the prompt features")
    args = parser.parse_args()
    from phoenix_d01.gpu import require_gpu

    require_gpu()
    import torch

    if args.text_only:
        encode_prompts_only(args)
        return
    import torch.distributed as dist
    from torch.utils.data import default_collate

    from phoenix_d01.cache import begin_cache, cache_contract, encoder_attention, finish_cache, plan_shards, write_shard
    from phoenix_d01.d01_policy import build_d01_model
    from phoenix_d01.indexed_data import IndexedPhoenixDataset
    from phoenix_d01.io import json_sha256
    from phoenix_d01.prepare import validate_sources
    from phoenix_d01.text_features import encode_text_features
    from wam.model.modules.codecs.video_latent_codec import encode_video_latents

    rank, world, local = (
        int(os.environ.get(k, d)) for k, d in [("RANK", "0"), ("WORLD_SIZE", "1"), ("LOCAL_RANK", "0")]
    )
    torch.cuda.set_device(local)
    if world > 1:
        dist.init_process_group("nccl")
    contract = cache_contract(args.prepared, shard_size=args.shard_size, pilot_windows=args.pilot_windows)
    validate_sources(args.prepared)
    if contract["scope"] == "full":
        if not args.allow_full_cache or not args.initialization or not args.pilot_report or not args.storage_cap_gib:
            raise ValueError("Full encoding requires explicit scope, storage cap and matching real-GPU pilot")
        from phoenix_d01.pilot import verify_pilot_contract

        verify_pilot_contract(contract, args.initialization, args.pilot_report)
        import shutil

        expected = (sum(contract["counts"].values()) + args.shard_size) * 96 * 3 * 16 * 48 * 2
        # Keep room for metadata and temporary writes. This is an estimate, not a reservation.
        required = int(expected * 1.05)
        ancestor = args.output.parent
        while not ancestor.exists():
            ancestor = ancestor.parent
        if required > args.storage_cap_gib * 1024**3 or required > shutil.disk_usage(ancestor).free:
            raise ValueError("Full visual cache exceeds the supplied storage cap or current free space")
    if rank == 0:
        begin_cache(args.prepared, args.output, contract)
    if world > 1:
        dist.barrier()
    stage = args.output.with_name(args.output.name + ".partial")
    datasets = {s: IndexedPhoenixDataset(args.prepared, s) for s in ("train", "val")}
    manifest = datasets["train"].manifest
    model = build_d01_model(
        args.prepared / "core.json", args.upstream_root, device=f"cuda:{local}", load_text_encoder=True
    )
    try:
        with torch.no_grad():
            if rank == 0:
                (stage / "text").mkdir(exist_ok=True)
                for instruction in sorted({manifest.instruction_for(s) for s in manifest.train + manifest.val}):
                    path = stage / "text" / (json_sha256(instruction) + ".pt")
                    # Pinned Phoenix consumes zero-padded T5 features with an all-ones context mask.
                    value = encode_text_features(model, instruction)
                    if path.exists():
                        old = torch.load(path, map_location="cpu", weights_only=True)
                        if any(not torch.equal(value[k], old[k]) for k in value):
                            raise ValueError("Text features changed while resuming cache")
                    else:
                        temporary = path.with_suffix(".partial")
                        torch.save(value, temporary)
                        temporary.rename(path)
            for number, shard in enumerate(plan_shards(contract)):
                if number % world != rank:
                    continue

                def values():
                    for i in range(shard["start"], shard["start"] + shard["count"]):
                        source_index = contract["selections"][shard["split"]][i] if contract["selections"] else i
                        batch = default_collate([datasets[shard["split"]][source_index]])
                        with encoder_attention(contract["encoder_sdpa"]), torch.autocast("cuda", dtype=torch.bfloat16):
                            encoded = encode_video_latents(
                                model,
                                batch["video"],
                                tiled=False,
                                video_layout=batch["video_layout"],
                                video_view_names=batch["video_view_names"],
                                camera_is_pad=batch["camera_is_pad"],
                            )
                        yield encoded[0].detach().cpu().to(torch.bfloat16)

                write_shard(stage, contract, shard, values())
                print(json.dumps(dict(rank=rank, completed=shard)), flush=True)
        if world > 1:
            dist.barrier()
        if rank == 0:
            validate_sources(args.prepared)
            from phoenix_d01.io import file_sha256

            finish_cache(
                stage,
                args.output,
                contract,
                producer_scope="assigned_gpu",
                pilot_report_sha256=file_sha256(args.pilot_report) if args.pilot_report else None,
            )
    finally:
        for dataset in datasets.values():
            dataset.close()
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
