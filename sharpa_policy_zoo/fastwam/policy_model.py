# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Load FastWAM and expose the standard benchmark PolicyModel and PolicyServer."""

import argparse
from pathlib import Path

from .inference import load_policy
from .session_server import SessionPolicyServer


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", "--run_dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--inference-steps", type=int, default=10)
    parser.add_argument("--execute-steps", type=int, default=32, help="Actions returned from each 32-step chunk")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument(
        "--weights-root",
        type=Path,
        default=None,
        help="Pretrained FastWAM weights (fastwam_wan22_d01); required for released exports, defaults to the run's",
    )
    args = parser.parse_args(argv)
    root = args.run_dir
    checkpoint = args.checkpoint
    if checkpoint is None:
        checkpoint = root / "weights.pt"
        if not checkpoint.exists():
            candidates = sorted((root / "checkpoints/weights").glob("step_*.pt"))
            if not candidates:
                raise FileNotFoundError("Supply a complete trained run or an exported inference package")
            checkpoint = candidates[-1]
    config = root / "config.yaml"
    model = load_policy(
        config,
        checkpoint,
        device=args.device,
        inference_steps=args.inference_steps,
        seed=args.seed,
        execute_steps=args.execute_steps,
        batch_size=args.batch_size,
        vae_batch_size=1,
        weights_root=args.weights_root,
    )
    SessionPolicyServer(model, host=args.host, port=args.port).serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
