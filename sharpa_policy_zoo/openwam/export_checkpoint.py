# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Export a completed D01 OpenWAM ZeRO-2 checkpoint as a standalone policy directory."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
import torch
from pathlib import Path

from omegaconf import OmegaConf
from openwam.train.utils.ckpt_model_loader import merge_ckpt_model_cfg
from safetensors.torch import save_file

from sharpa_policy_protocol.spec import D01
from sharpa_policy_zoo.openwam.contract import policy_interface, vector_units
from sharpa_policy_zoo.openwam.d01_policy import joint_bounds, joint_names


def export_final(output_dir, model_cfg, state_dict, weights_dir, cache_dir, step, tactile=None):
    """Atomically publish a complete native model, tokenizer and D01 inference metadata.

    ``tactile`` (from ``tactile_spec``) records the deform3 encoder whose ``tactile_context.*`` tensors are exported.
    """
    output = Path(output_dir)
    if output.exists():
        raise FileExistsError(output)
    cache = Path(cache_dir)
    contract = json.loads((cache / "contract.json").read_text())
    data = contract["data_config"]
    action_mode = data.get("action_mode", "absolute")
    track = data["track"]
    complete = json.loads((cache / "COMPLETE.json").read_text())
    _check_asset(cache / "contract.json", complete["contract_sha256"])
    if track == "mobile":
        _check_asset(cache / "normalization.json", complete["normalization_sha256"])
    interface = policy_interface(track)
    ranges = joint_bounds(json.loads((cache / "normalization.json").read_text()), track)
    if ranges["action_mode"] != action_mode:
        raise ValueError("Export action mode differs from normalization")
    architecture = model_cfg.model.architecture
    if int(architecture.action_dim) != interface.dim(D01) or int(architecture.state_dim) != interface.dim(D01):
        raise ValueError(f"Export model dimensions differ from {track}")
    spec = {
        "version": 3 if action_mode != "absolute" else (1 if track == "core" else 2),
        "embodiment": D01.name,
        "track": track,
        "control_hz": D01.control_hz,
        "joint_names": joint_names(track),
        "action_mode": action_mode,
        "units": vector_units(track),
        "cameras": list(interface.camera_keys),
        "image_height": data["image_height"],
        "image_width": data["image_width"],
        "action_horizon": data["action_horizon"],
        "video_stride": data["video_stride"],
        "denoise_steps": 10,
    }
    if tactile is not None:
        spec["tactile"] = tactile
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".final-") as staging:
        dest = Path(staging) / "final"
        dest.mkdir()
        OmegaConf.save(model_cfg, dest / "config.yaml")
        source = Path(weights_dir)
        shutil.copytree((source if source.is_dir() else source.parent) / "tokenizer", dest / "tokenizer")
        shutil.copyfile(cache / "normalization.json", dest / "normalization.json")
        (dest / "d01_config.json").write_text(json.dumps(spec, ensure_ascii=False, indent=2) + "\n")
        tensors = {name: tensor.detach().cpu().contiguous() for name, tensor in state_dict.items()}
        save_file(tensors, str(dest / f"checkpoint_step_{int(step)}.safetensors"))
        (dest / "EXPORT_COMPLETE").write_text(f"{int(step)}\n")
        dest.rename(output)
    return output


def _check_asset(path: Path, expected_sha256: str) -> None:
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected_sha256:
        raise ValueError(f"Changed run asset: {path}")


def _checkpoint_weights(checkpoint: Path, marker: dict) -> dict:
    # ZeRO-2 replicates all model weights. The optimizer shards are for training resume only.
    model_path = checkpoint / "engine" / "mp_rank_00_model_states.pt"
    state = torch.load(model_path, map_location="cpu", mmap=True, weights_only=False)
    if state["ds_config"]["zero_optimization"]["stage"] != 2 or state["mp_world_size"] != 1:
        raise ValueError(f"Expected unpartitioned ZeRO-2 model weights in {model_path}")
    if any(state.get(k) != marker[k] for k in ("epoch", "step", "cache_contract_sha256")):
        raise ValueError(f"Checkpoint metadata differs from its completion marker: {checkpoint}")

    shapes = dict(state.get("frozen_param_shapes") or {})
    for group in state["param_shapes"]:
        shapes.update(group)
    for alias, target in (state.get("shared_params") or {}).items():
        shapes[alias] = shapes[target]
    module = state["module"]
    if set(module) != set(shapes).union(state["buffer_names"]):
        raise ValueError(f"Incomplete or unexpected model keys in {model_path}")
    native = {}
    for key, tensor in module.items():
        if not key.startswith("architecture.") or (key in shapes and tensor.shape != shapes[key]):
            raise ValueError(f"Unexpected checkpoint tensor {key} in {model_path}")
        native[key.removeprefix("architecture.")] = tensor
    return native


def export_checkpoint(run_dir: Path, step: int, out: Path) -> Path:
    """Read the retained complete checkpoint on CPU and emit the same format as train.py."""
    if out.exists():
        raise FileExistsError(out)
    cfg = json.loads((run_dir / "train_config.json").read_text())
    checkpoint = run_dir / "checkpoints" / f"step_{step}"
    marker = json.loads((checkpoint / "COMPLETE.json").read_text())
    if marker["step"] != step or marker["cache_contract_sha256"] != cfg["cache_contract_sha256"]:
        raise ValueError(f"Checkpoint does not match run settings: {checkpoint}")
    cache = Path(cfg["cache_dir"])
    weights = Path(cfg["weights_dir"])
    _check_asset(cache / "contract.json", cfg["cache_contract_sha256"])
    _check_asset(cache / "normalization.json", cfg["normalization_sha256"])
    _check_asset(cache / "contract.json", cfg["cache_contract_sha256"])
    _check_asset(cache / "normalization.json", cfg["normalization_sha256"])
    contract = json.loads((cache / "contract.json").read_text())
    assets = contract["weights"]
    expected_tokenizer = {name for name in assets if name.startswith("tokenizer/")}
    actual_tokenizer = {str(p.relative_to(weights)) for p in (weights / "tokenizer").rglob("*") if p.is_file()}
    if not expected_tokenizer or expected_tokenizer != actual_tokenizer:
        raise ValueError(f"Tokenizer files differ from the training inputs: {weights}")
    for name in sorted(expected_tokenizer | {"config.yaml"}):
        _check_asset(weights / name, assets[name])

    data = json.loads((cache / "contract.json").read_text())["data_config"]
    dim = policy_interface(data["track"]).dim(D01)
    model_cfg = OmegaConf.create({"model": {"architecture": {"action_dim": dim, "state_dim": dim}}})
    merge_ckpt_model_cfg(OmegaConf.load(weights / "config.yaml"), model_cfg, str(weights))
    native = _checkpoint_weights(checkpoint, marker)
    return export_final(out, model_cfg, native, weights, cache, step)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run_dir", "--run-dir", type=Path, required=True)
    parser.add_argument("--step", type=int, required=True, help="A retained completed optimizer step")
    parser.add_argument("--out", type=Path, required=True, help="New standalone inference directory")
    args = parser.parse_args(argv)
    print(export_checkpoint(args.run_dir, args.step, args.out), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
