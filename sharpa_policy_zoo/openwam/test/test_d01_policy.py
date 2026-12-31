# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Exercise a 66-joint OpenWAM on real cache windows and check its Foundation initialization."""

import argparse
import gc
import shutil
import tempfile
import torch
from pathlib import Path
from torch.utils.data import default_collate

from omegaconf import OmegaConf
from safetensors import safe_open
from safetensors.torch import save_file

from sharpa_policy_protocol.spec import D01
from sharpa_policy_zoo.openwam.cache.cached_dataset import CachedOpenWAMDataset
from sharpa_policy_zoo.openwam.cache.cached_inputs import prepare_cached_inputs
from sharpa_policy_zoo.openwam.d01_policy import build_d01_policy


def d01_shapes(dim):
    return {
        "action_backbone.action_encoder.weight": (1024, dim),
        "action_backbone.action_decoder.weight": (dim, 1024),
        "action_backbone.action_decoder.bias": (dim,),
        "proprio_encoder.weight": (4096, dim),
    }


def check_initialization(model, cfg, report, weights_dir):
    arch_cfg = cfg.model.architecture
    dim = int(arch_cfg.action_dim)
    assert arch_cfg.state_dim == dim and dim in (66, 69)
    shapes = d01_shapes(dim)
    assert cfg.model.action_backbone.dim == 1024
    tensors = model.state_dict()
    assert set(report["reinitialized"]) == set(shapes), report
    checkpoints = list(weights_dir.glob("checkpoint_step_*.safetensors"))
    assert len(checkpoints) == 1, checkpoints
    with safe_open(str(checkpoints[0]), framework="pt", device="cpu") as source:
        assert set(tensors) == set(source.keys()), "Foundation and D01 tensor names differ"
        for name, target in tensors.items():
            old_shape = source.get_slice(name).get_shape()
            if name in shapes:
                assert list(target.shape) != old_shape and tuple(target.shape) == shapes[name]
                record = report["reinitialized"][name]
                assert list(record["source_shape"]) == old_shape
                assert list(record["target_shape"]) == list(target.shape)
                assert torch.isfinite(target).all()
            else:
                original = source.get_tensor(name).to(device=target.device, dtype=target.dtype)
                assert torch.equal(target, original), f"Foundation value changed: {name}"
        reused = len(tensors) - len(shapes)
        assert report["reused_count"] == reused, report
    print(f"PASS Foundation initialization: {reused} tensors match, four D01 tensors adapted", flush=True)


def forward(model, batch, seed, track):
    inputs = prepare_cached_inputs(model, batch, track)
    dim = batch["action"].shape[-1]
    horizon = batch["action"].shape[1]
    assert batch["proprio"].shape == (1, 1, dim)
    assert inputs["proprio"].shape == (1, dim)
    assert inputs["actions"].shape == (1, horizon, dim)
    valid = batch["action_mask"]
    assert torch.equal(inputs["action_is_pad"].cpu(), ~valid)
    assert int((~inputs["video_is_pad"]).sum()) == (0 if batch["video_mask"].sum() == 1 else 2)
    torch.manual_seed(seed)
    output = []

    def capture_prediction(module, args, result):
        output.append(result[1].detach().cpu())

    handle = model.register_forward_hook(capture_prediction)
    try:
        losses = model.compute_loss(**inputs)
    finally:
        handle.remove()
    (prediction,) = output
    assert prediction.shape == (1, horizon, dim) and torch.isfinite(prediction).all()
    assert all(torch.isfinite(v).all() for v in losses.values()), losses
    assert losses["loss_action"] > 0
    return losses, prediction


def exercise(args, snapshot=None):
    train = CachedOpenWAMDataset(args.cache_dir, "train")
    track = train.config.track
    dim = train.config.interface.dim(D01)
    shapes = d01_shapes(dim)
    model, cfg, report = build_d01_policy(args.weights_dir, device="cuda", dtype=torch.bfloat16, seed=42, track=track)
    check_initialization(model, cfg, report, args.weights_dir)
    val = CachedOpenWAMDataset(args.cache_dir, "val")
    full = default_collate([train[0]])
    diagnostics = val if len(val) else train
    tail = default_collate([diagnostics[len(diagnostics) - 1]])
    assert full["action_mask"].all() and full["video_mask"].all()
    assert tail["action_mask"][0, 0].all() and not tail["action_mask"][0, 1:].any()
    assert tail["video_mask"][0, 0] and not tail["video_mask"][0, 1:].any()
    params = dict(model.named_parameters())
    for name in shapes:
        assert params[name].requires_grad, name
    for component in (model.video_backbone.vae, model.video_backbone.text_encoder):
        assert all(not p.requires_grad for p in component.parameters())
    model.train()
    optimizer = torch.optim.SGD((p for p in model.parameters() if p.requires_grad), lr=0.01, foreach=False)
    losses, _ = forward(model, full, seed=73, track=track)
    losses["loss"].backward()
    before = {}
    for name in shapes:
        grad = params[name].grad
        assert grad is not None and torch.isfinite(grad).all() and grad.abs().max() > 0, name
        before[name] = params[name].detach().clone()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    for name, old in before.items():
        assert not torch.equal(old, params[name]), f"optimizer did not update {name}"
    print(
        f"PASS full training window: action prediction (1,32,{dim}), total_loss={losses['loss'].item():.8f}; "
        "all four adapted tensors received gradients and changed",
        flush=True,
    )

    model.eval()
    with torch.no_grad():
        tail_losses, expected = forward(model, tail, seed=74, track=track)
    assert tail_losses["loss_video"] == 0, tail_losses
    print(
        "PASS tail diagnostic window: one real action, no future video target; "
        f"total_loss={tail_losses['loss'].item():.8f}",
        flush=True,
    )
    if snapshot is not None:
        OmegaConf.save(cfg, snapshot / "config.yaml")
        shutil.copytree(args.weights_dir / "tokenizer", snapshot / "tokenizer")
        save_file(
            {k: t.detach().cpu().contiguous() for k, t in model.state_dict().items()},
            str(snapshot / "checkpoint_step_1.safetensors"),
        )
    return expected, tail


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument(
        "--roundtrip",
        action="store_true",
        help="Write and strictly reload a temporary full D01 checkpoint (about 25 GB)",
    )
    parser.add_argument("--work-dir", type=Path, help="Owned scratch directory for the large temporary checkpoint")
    args = parser.parse_args()
    if not args.roundtrip:
        exercise(args)
        return
    with tempfile.TemporaryDirectory(prefix="openwam_d01_policy_", dir=args.work_dir) as temp:
        snapshot = Path(temp)
        expected, tail = exercise(args, snapshot)
        gc.collect()
        torch.cuda.empty_cache()
        track = CachedOpenWAMDataset(args.cache_dir, "train").config.track
        dim = tail["action"].shape[-1]
        restored, cfg, report = build_d01_policy(snapshot, device="cuda", dtype=torch.bfloat16, seed=123, track=track)
        assert cfg.model.architecture.action_dim == dim and not report["reinitialized"], report
        assert report["reused_count"] == len(restored.state_dict())
        restored.eval()
        with torch.no_grad():
            _, actual = forward(restored, tail, seed=74, track=track)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        print("PASS strict post-step checkpoint reload: identical prediction", flush=True)


if __name__ == "__main__":
    main()
