# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Load a D01 checkpoint strictly and expose the team's PolicyModel interface."""

import argparse
import hashlib
import json
import os
from pathlib import Path

from omegaconf import OmegaConf

from .data import Normalization
from .policy import PolicyAdapter, as_benchmark_policy
from .runtime_io import mmap_checkpoints, release_cpu_temporaries


def load_policy(
    config_path,
    checkpoint,
    *,
    device="cuda:0",
    inference_steps=10,
    seed=None,
    execute_steps=32,
    batch_size=None,
    compile_action=False,
    metrics_file=None,
    vae_batch_size=None,
    weights_root=None,
):
    cfg = OmegaConf.load(config_path)
    if weights_root is not None:
        cfg.paths.weights_root = str(Path(weights_root).resolve())
    if str(cfg.paths.weights_root).startswith("/REQUIRED/"):
        raise ValueError("The config names no pretrained FastWAM weights directory; pass --weights-root")
    # The trained checkpoint is restored strictly over every action-expert tensor, so the ActionDiT backbone that
    # initialized training (absent from released exports) is not read.
    cfg.model.action_dit_pretrained_path = None
    # Relative paths, as in a released inference package, are relative to the config file.
    for key in ("norm_stats", "text_cache"):
        cfg.paths[key] = str(Path(config_path).parent / cfg.paths[key])
    norm_path = Path(cfg.paths.norm_stats)
    norm = Normalization(json.loads(norm_path.read_text()))
    binding = cfg.get("eval_binding") or {}
    digest = hashlib.sha256(norm_path.read_bytes()).hexdigest()
    if binding.get("norm_stats_sha256") and digest != binding["norm_stats_sha256"]:
        raise ValueError("Evaluation normalization SHA256 differs from the training run")
    if norm.track != cfg.track or norm.dim != cfg.model.proprio_dim:
        raise ValueError("Normalization track/dimension differs from the model")
    if binding.get("manifest_sha256") and norm.payload.get("manifest_sha256") != binding["manifest_sha256"]:
        raise ValueError("Normalization belongs to a different training manifest")
    if not 0 < execute_steps <= 32 or inference_steps < 1:
        raise ValueError("Invalid action execution horizon or inference step count")
    import torch

    from hydra.utils import instantiate

    os.environ.update(
        DIFFSYNTH_MODEL_BASE_PATH=str(cfg.paths.weights_root),
        DIFFSYNTH_SKIP_DOWNLOAD="true",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
    )
    torch.set_num_threads(2)
    if seed is not None:
        torch.manual_seed(seed)
    with mmap_checkpoints():
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        step = payload.get("step")
        if binding.get("checkpoint_step") is not None and step != binding["checkpoint_step"]:
            raise ValueError("Checkpoint step differs from the evaluation binding")
        if "mot" not in payload or "proprio_encoder" not in payload:  # codespell:ignore mot
            raise ValueError("A complete D01 transformer and proprio checkpoint is required")
        if binding.get("action_head_sha256"):
            head = payload["mot"]["mixtures.action.head.weight"]  # codespell:ignore mot
            head_digest = hashlib.sha256(head.float().numpy().tobytes()).hexdigest()
            if head_digest != binding["action_head_sha256"]:
                raise ValueError("Action-head fingerprint differs from the selected training run")
        model = instantiate(cfg.model, model_dtype=torch.bfloat16, device=device)
        # A complete trained D01 checkpoint must match every tensor, including
        # 69D/66D boundaries. Never accept a partial or legacy RoboTwin policy.
        model.mot.load_state_dict(payload["mot"], strict=True)  # codespell:ignore mot
        model.proprio_encoder.load_state_dict(payload["proprio_encoder"], strict=True)
        del payload
        release_cpu_temporaries()
    model.eval()
    from .torch_data import FastWAMBackend

    backend = FastWAMBackend(
        model,
        text_cache=cfg.paths.text_cache,
        inference_steps=inference_steps,
        seed=seed,
    )
    if batch_size is not None:
        from .batch_inference import BatchedFastWAMBackend

        backend = BatchedFastWAMBackend(
            model,
            text_cache=cfg.paths.text_cache,
            inference_steps=inference_steps,
            seed=seed,
            batch_size=batch_size,
            compile_action=compile_action,
            metrics_file=metrics_file,
            vae_batch_size=vae_batch_size,
        )
    policy = as_benchmark_policy(
        PolicyAdapter(
            norm,
            backend,
            track=cfg.track,
            version=f"d01-{cfg.track}" if step is None else f"d01-{cfg.track}-step{step}",
            execute_steps=execute_steps,
        )
    )
    return policy


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--inference-steps", type=int, default=10)
    parser.add_argument("--execute-steps", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--compile-action", action="store_true")
    parser.add_argument("--metrics-file", type=Path)
    parser.add_argument("--vae-batch-size", type=int)
    parser.add_argument("--session-isolated", action="store_true")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)
    from sharpa_policy_protocol.server import PolicyServer

    policy = load_policy(
        args.config,
        args.checkpoint,
        device=args.device,
        inference_steps=args.inference_steps,
        seed=args.seed,
        execute_steps=args.execute_steps,
        batch_size=args.batch_size,
        compile_action=args.compile_action,
        metrics_file=args.metrics_file,
        vae_batch_size=args.vae_batch_size,
    )
    if args.session_isolated:
        from .session_server import SessionPolicyServer

        server_type = SessionPolicyServer
    else:
        server_type = PolicyServer
    server_type(policy, host=args.host, port=args.port).serve_forever()


if __name__ == "__main__":
    main()
