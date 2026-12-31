# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Make the served checkpoint directory ``<run_dir>/checkpoints/<step>/`` of a TouchWAM D01 training run.

    python -m sharpa_policy_zoo.touchwam.export_checkpoint --run_dir <run dir>/train --step <step> \
        [--pretrained /path/to/TouchWAM-Pretrain] [--device cuda:0]

The directory links the trainer's ``checkpoint_step_<step>.safetensors``, ``config.yaml``,
``normalization_stats.json`` and ``training_data_contract.json`` (from the latest ``<run_dir>/<timestamp>/`` that
holds the step) and the frozen tactile encoder of TouchWAM-Pretrain (``tactile_encoder``), and holds
``prompt_embeds.safetensors``: the UMT5 encodings of the training prompts in TouchWAM's own format, made on one GPU
with the checkpoint's UMT5 in bf16 as the server would encode online, then checked bit for bit against that online
encoding. ``policy_model`` serves from this cache without moving UMT5 (10.6 GiB) to the GPU, which a 48 GB RTX 4090
running the Arena simulation on the same card needs.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from sharpa_policy_zoo.touchwam.upstream import set_runtime_env

LINKED = ("config.yaml", "normalization_stats.json", "training_data_contract.json", "tokenizer")
"""Files of the trainer's run directory linked next to the weights (``tokenizer`` only when the trainer wrote one)."""


def trainer_dir(run_dir: Path, step: int) -> Path:
    """Return the latest ``<run_dir>/<timestamp>/`` holding ``checkpoint_step_<step>.safetensors``."""
    found = sorted(path.parent for path in Path(run_dir).glob(f"*/checkpoint_step_{step}.safetensors"))
    found = [path for path in found if path.name != "checkpoints"]
    assert found, f"no checkpoint_step_{step}.safetensors under {run_dir}/<timestamp>/"
    return found[-1]


def pretrained_of(run_dir: Path) -> Path | None:
    """Return the TouchWAM-Pretrain directory recorded by sharpa_bench.launch in ``<run>/run.json``, if any."""
    run_json = Path(run_dir).parent / "run.json"
    if run_json.is_file():
        pretrained = json.loads(run_json.read_text()).get("pretrained")
        if pretrained:
            return Path(pretrained)
    return None


def link(target: Path, name: Path) -> None:
    """Point the symlink ``name`` at ``target`` with a relative path, replacing an existing link."""
    if name.is_symlink():
        name.unlink()
    name.symlink_to(os.path.relpath(target, name.parent))


def write_prompt_embeds(ckpt_dir: Path, step: int, prompts: list[str], device: str) -> Path:
    """Encode ``prompts`` (plus the empty prompt) with the checkpoint's UMT5 and save TouchWAM's prompt cache.

    Returns:
        Path of the written ``prompt_embeds.safetensors``.
    """
    import torch

    from touchwam.serving.prompt_embeds import DEFAULT_NAME, encode_prompts, load_prompt_embeds, save_prompt_embeds
    from touchwam.third_party.wan.encode import encode_text
    from touchwam.training.utils.ckpt_model_loader import build_architecture_from_ckpt_dir

    prompts = ["", *prompts]
    _, model, _ = build_architecture_from_ckpt_dir(
        str(ckpt_dir / f"checkpoint_step_{step}.safetensors"), weights_required=True
    )
    model.eval()  # UMT5 dropout off, as in the server
    backbone = model.video_backbone
    backbone.text_encoder.to(device=device, dtype=torch.bfloat16)
    rows = encode_prompts(backbone, prompts, device=device)
    out = ckpt_dir / DEFAULT_NAME
    save_prompt_embeds(out, rows, backbone=backbone, ckpt_dir=ckpt_dir, device=device)
    # The cache the server preloads must equal the online encoding bit for bit.
    cache = load_prompt_embeds(out).prompt_cache(device=torch.device(device), dtype=torch.bfloat16)
    with torch.inference_mode():
        for prompt in prompts:
            context, lengths = encode_text(
                [prompt], tokenizer=backbone._tokenizer, text_encoder=backbone.text_encoder, device=device
            )
            cached_context, cached_lengths = cache[prompt]
            assert torch.equal(lengths.cpu(), cached_lengths.cpu()) and torch.equal(
                context, cached_context
            ), f"cache differs from online encoding: {prompt!r}"
    return out


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run_dir", type=Path, required=True, help="Trainer output directory (<run>/train)")
    parser.add_argument("--step", type=int, required=True)
    parser.add_argument(
        "--pretrained", type=Path, default=None, help="TouchWAM-Pretrain directory (default: the run's run.json)"
    )
    parser.add_argument(
        "--prompts",
        type=Path,
        default=None,
        help="JSON list of prompts (default: prompts.json of the training text cache)",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--no_prompt_embeds", action="store_true", help="only link the files (no GPU)")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    run_dir = args.run_dir.resolve()
    source = trainer_dir(run_dir, args.step)
    pretrained = args.pretrained or pretrained_of(run_dir) or os.environ.get("TOUCHWAM_PRETRAIN_CKPT")
    assert pretrained, "--pretrained is required when the run has no run.json"
    encoder = Path(pretrained).resolve() / "tactile_encoder"
    assert encoder.is_dir(), f"{encoder} not found"
    ckpt_dir = run_dir / "checkpoints" / str(args.step)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    link(source / f"checkpoint_step_{args.step}.safetensors", ckpt_dir / f"checkpoint_step_{args.step}.safetensors")
    for name in LINKED:
        if (source / name).exists():
            link(source / name, ckpt_dir / name)
    link(encoder, ckpt_dir / "tactile_encoder")
    print(f"{ckpt_dir}: linked from {source}", flush=True)
    if args.no_prompt_embeds:
        return 0
    set_runtime_env(Path(pretrained))
    os.environ["TOUCHWAM_TACTILE_ENCODER_ROOT"] = str(ckpt_dir / "tactile_encoder")
    prompts_file = args.prompts
    if prompts_file is None:
        from omegaconf import OmegaConf

        text_cache = OmegaConf.load(source / "config.yaml").dataloader.text_cache_dir
        prompts_file = Path(text_cache) / "prompts.json"
    prompts = json.loads(Path(prompts_file).read_text())
    out = write_prompt_embeds(ckpt_dir, args.step, prompts, args.device)
    print(f"{out}: {len(prompts) + 1} prompts", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
