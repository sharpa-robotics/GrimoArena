# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Prepare an authoritative full manifest and generate an explicit training recipe."""

import argparse
import fcntl
import hashlib
import json
from pathlib import Path

from omegaconf import OmegaConf

from .config import ROOT, compose_config, source_audit
from .data import NumericDataset, compute_stats
from .manifest import import_shared_manifest, load_manifest
from .spec import DEFAULT_PROMPT, TRACKS


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".pending")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def prepare(manifest_path, data_root, out, track):
    """Strict full-data preparation: missing sessions fail, never silently subset."""
    checks = source_audit()
    if not all(c["ok"] for c in checks):
        raise ValueError(f"Pinned source audit failed: {checks}")
    out.mkdir(parents=True, exist_ok=True)
    original = json.loads(manifest_path.read_text())
    manifest = (
        import_shared_manifest(manifest_path, data_root=data_root)
        if original.get("version") == 1
        else load_manifest(manifest_path, data_root)
    )
    path = out / "manifest.json"
    # Existing preparation may be reused only for the identical manifest/track.
    if path.exists() and json.loads(path.read_text())["content_sha256"] != manifest["content_sha256"]:
        raise ValueError("Preparation directory belongs to another manifest; use a new directory")
    write_json(path, manifest)
    splits = ("train",) if manifest.get("validation_mode") == "none" else ("train", "val")
    stats_path = out / "norm_stats.json"
    if stats_path.exists():
        for split in splits:
            dataset = NumericDataset(path, split, stats_path, data_root=data_root, track=track)
            dataset.close()
    else:
        write_json(stats_path, compute_stats(path, data_root=data_root, track=track))
        # Validate all held-out H5 schemas as well as the training inputs.
        if "val" in splits:
            dataset = NumericDataset(path, "val", stats_path, data_root=data_root, track=track)
            dataset.close()
    prompts = sorted(
        {DEFAULT_PROMPT.format(task=r["instruction"]) for split in ("train", "val") for r in manifest[split]}
    )
    write_json(out / "prompts.json", prompts)
    write_json(
        out / "data-ready.json",
        {
            "track": track,
            "manifest_sha256": manifest["content_sha256"],
            "source_file_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
            "train_recordings": len(manifest["train"]),
            "val_recordings": len(manifest["val"]),
            "prompts": len(prompts),
            "data_root": str(data_root.resolve()),
        },
    )


def configure(
    *,
    data_dir,
    derived,
    weights_root,
    output_dir,
    track="mobile",
    steps=None,
    epochs=5,
    batch_size=1,
    grad_accum=1,
    workers=0,
    save_every=1000,
    eval_every=1000,
    eval_steps=20,
    seed=42,
    vae_cache=None,
):
    if (steps is not None and steps < 1) or min(epochs, batch_size, grad_accum, eval_steps) < 1:
        raise ValueError("Training duration, batch sizes and inference steps must be positive")
    if min(workers, save_every, eval_every) < 0:
        raise ValueError("Workers/checkpoint/evaluation intervals cannot be negative")
    cfg = compose_config(overlay=ROOT / f"configs/d01_{track}.yaml")
    manifest = json.loads((data_dir / "manifest.json").read_text())
    for key, value in {
        "manifest": data_dir / "manifest.json",
        "data_root": Path(manifest["root"]),
        "norm_stats": data_dir / "norm_stats.json",
        "text_cache": derived / "text_cache",
        "action_backbone": derived / "ActionDiT_linear_interp_Wan22_alphascale_1024hdim.pt",
        "weights_root": weights_root,
    }.items():
        cfg.paths[key] = str(value.resolve())
    if manifest.get("validation_mode") == "none":
        cfg.validation_mode = "none"
        cfg.data.val = None
        eval_every = 0
    for split in ("train", "val"):
        if cfg.data[split] is None:
            continue
        cfg.data[split].manifest_path = cfg.paths.manifest
        cfg.data[split].data_root = cfg.paths.data_root
        cfg.data[split].pretrained_norm_stats = cfg.paths.norm_stats
        cfg.data[split].text_embedding_cache_dir = cfg.paths.text_cache
    cfg.model.action_dit_pretrained_path = cfg.paths.action_backbone
    cfg.model.mot_checkpoint_mixed_attn = False
    cfg.model.video_dit_config.use_gradient_checkpointing = False
    cfg.model.action_dit_config.use_gradient_checkpointing = False
    cfg.output_dir = str(output_dir.resolve())
    cfg.max_steps, cfg.num_epochs = steps, epochs
    cfg.batch_size, cfg.gradient_accumulation_steps = batch_size, grad_accum
    cfg.num_workers, cfg.save_every, cfg.eval_every = workers, save_every, eval_every
    cfg.eval_num_inference_steps, cfg.seed = eval_steps, seed
    if vae_cache is not None:
        from .vae_cache import VAE_RELATIVE_PATH, VAECache, file_hash

        dataset = NumericDataset(cfg.paths.manifest, "train", cfg.paths.norm_stats, track=track)
        try:
            cache = VAECache(vae_cache, dataset, cfg.paths.norm_stats)
            if cache.contract["vae_sha256"] != file_hash(weights_root / VAE_RELATIVE_PATH):
                raise ValueError("VAE cache weights differ from the training VAE")
            cfg.data.train.latent_cache_dir = str(Path(vae_cache).resolve())
            cfg.data.train.latent_cache_sha256 = cache.binding
        finally:
            dataset.close()
    return cfg


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    p = parser.add_subparsers(dest="command", required=True)
    prep = p.add_parser("prepare")
    prep.add_argument("--manifest", type=Path, required=True)
    prep.add_argument("--data-root", type=Path, required=True)
    prep.add_argument("--out", type=Path, required=True)
    prep.add_argument("--track", choices=TRACKS, default="mobile")
    prep.add_argument("--weights-root", type=Path, required=True)
    prep.add_argument("--derived", type=Path, required=True)
    recipe = p.add_parser("configure")
    recipe.add_argument("--data-dir", type=Path, required=True)
    recipe.add_argument("--derived", type=Path, required=True)
    recipe.add_argument("--weights-root", type=Path, required=True)
    recipe.add_argument("--output-dir", type=Path, required=True)
    recipe.add_argument("--track", choices=TRACKS, default="mobile")
    recipe.add_argument("--out", type=Path, required=True)
    recipe.add_argument("--vae-cache", type=Path)
    duration = recipe.add_mutually_exclusive_group(required=True)
    duration.add_argument("--steps", type=int)
    duration.add_argument("--epochs", type=int, default=5)
    for option, default in (
        ("batch-size", 1),
        ("grad-accum", 1),
        ("workers", 0),
        ("save-every", 1000),
        ("eval-every", 1000),
        ("eval-steps", 20),
        ("seed", 42),
    ):
        recipe.add_argument("--" + option, type=int, default=default)
    args = parser.parse_args(argv)
    if args.command == "prepare":
        args.out.mkdir(parents=True, exist_ok=True)
        with (args.out / ".prepare.lock").open("w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            prepare(args.manifest, args.data_root, args.out, args.track)
            from .prepare_assets import main as assets_main

            assets_main([
                "--weights-root",
                str(args.weights_root),
                "--out",
                str(args.derived),
                "--prompts",
                str(args.out / "prompts.json"),
                "--track",
                args.track,
            ])
    else:
        values = vars(args).copy()
        out = values.pop("out")
        values.pop("command")
        cfg = configure(**values)
        out.parent.mkdir(parents=True, exist_ok=True)
        OmegaConf.save(cfg, out)
        print(out)


if __name__ == "__main__":
    main()
