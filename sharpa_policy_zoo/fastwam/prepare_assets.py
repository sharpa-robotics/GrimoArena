# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Prepare pinned ActionDiT initialization and native T5 caches on an assigned GPU."""

import argparse
import hashlib
import json
import runpy
import sys
from pathlib import Path

from omegaconf import OmegaConf

from .config import ROOT, compose_config, upstream_root
from .runtime_io import mmap_checkpoints


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--track", choices=("core", "mobile"), default="mobile")
    args = parser.parse_args(argv)
    import os

    os.environ.update(
        DIFFSYNTH_MODEL_BASE_PATH=str(args.weights_root),
        DIFFSYNTH_SKIP_DOWNLOAD="true",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
    )
    import torch

    torch.set_num_threads(2)
    cfg = compose_config(overlay=ROOT / f"configs/d01_{args.track}.yaml")
    args.out.mkdir(parents=True, exist_ok=True)
    config_path = args.out / "model.resolved.yaml"
    OmegaConf.save(cfg.model, config_path)
    backbone = args.out / "ActionDiT_linear_interp_Wan22_alphascale_1024hdim.pt"
    cache = args.out / "text_cache"
    cache.mkdir(exist_ok=True)
    with mmap_checkpoints():
        if not backbone.exists():
            # Execute the fixed official algorithm; configuration is already fully resolved.
            old = sys.argv
            sys.argv = [
                "preprocess_action_dit_backbone.py",
                "--model-config",
                str(config_path),
                "--output",
                str(backbone) + ".pending",
                "--device",
                args.device,
                "--dtype",
                "bfloat16",
            ]
            try:
                runpy.run_path(
                    str(upstream_root() / "scripts/preprocess_action_dit_backbone.py"),
                    run_name="__main__",
                )
                Path(str(backbone) + ".pending").replace(backbone)
            finally:
                sys.argv = old
        # Official preprocessing models go out of scope before loading the text encoder.
        from .runtime_io import release_cpu_temporaries

        release_cpu_temporaries()
        torch.cuda.empty_cache()
        prompts = json.loads(args.prompts.read_text())
        missing = [
            p
            for p in prompts
            if not (cache / (hashlib.sha256(p.encode()).hexdigest() + ".t5_len128.wan22ti2v5b.pt")).is_file()
        ]
        if missing:
            from fastwam.models.wan22.helpers.loader import _load_registered_model, _resolve_configs
            from fastwam.models.wan22.wan_video_text_encoder import HuggingfaceTokenizer

            _, text_cfg, _, tok_cfg = _resolve_configs(
                "Wan-AI/Wan2.2-TI2V-5B",
                "Wan-AI/Wan2.1-T2V-1.3B",
                redirect_common_files=False,
            )
            text_cfg.download_if_necessary()
            tok_cfg.download_if_necessary()
            encoder = _load_registered_model(
                text_cfg.path,
                "wan_video_text_encoder",
                torch_dtype=torch.bfloat16,
                device=args.device,
            ).eval()
            tokenizer = HuggingfaceTokenizer(name=tok_cfg.path, seq_len=128, clean="whitespace")
            with torch.no_grad():
                for prompt in missing:
                    ids, mask = tokenizer([prompt], return_mask=True, add_special_tokens=True)
                    mask = mask.to(device=args.device, dtype=torch.bool)
                    context = encoder(ids.to(args.device), mask)[0].to(device="cpu", dtype=torch.bfloat16).contiguous()
                    if context.shape != (128, 4096) or not torch.isfinite(context).all():
                        raise ValueError("Invalid real T5 embedding")
                    path = cache / (hashlib.sha256(prompt.encode()).hexdigest() + ".t5_len128.wan22ti2v5b.pt")
                    temporary = path.with_suffix(".pending")
                    torch.save(
                        {"context": context, "mask": mask[0].cpu().contiguous()},
                        temporary,
                    )
                    temporary.replace(path)
        payload = torch.load(backbone, map_location="cpu", weights_only=True)
        state = payload["backbone_state_dict"]
        if any(k.startswith(("head.", "action_encoder.")) for k in state):
            raise ValueError("Backbone contains dimension-specific boundary layers")
        if not all(torch.isfinite(v).all() for v in state.values()):
            raise ValueError("Nonfinite backbone values")
        report = {
            "track": args.track,
            "action_dim": cfg.model.action_dit_config.action_dim,
            "backbone": str(backbone),
            "backbone_tensors": len(state),
            "backbone_bytes": backbone.stat().st_size,
            "text_cache": str(cache),
            "prompts": len(prompts),
            "pretrained_source_commit": "7faa71108368fbb3b6885649f112af607427a2d4",
            "device": args.device,
            "peak_gpu_bytes": torch.cuda.max_memory_allocated(),
        }
        (args.out / "assets-ready.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
