# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Serve a fine-tuned DM0.5 checkpoint as a benchmark PolicyModel."""

from __future__ import annotations

import argparse
import dataclasses
import logging
import numpy as np
import time
from pathlib import Path

from sharpa_policy_protocol.frames import action_frames_from_matrix, obs_tactile_vector
from sharpa_policy_protocol.model import PolicyModel
from sharpa_policy_protocol.spec import D01
from sharpa_policy_zoo.dm05.d01_policy import D01Dm05Policy, Dm05RunConfig, raw_sample
from sharpa_policy_zoo.dm05.train import latest_checkpoint

RELEASE_CHECKPOINT = "checkpoint-release"
"""Checkpoint directory name of released weights, served when a run has no numbered checkpoint."""


class Dm05PolicyModel(PolicyModel):
    """Run DM0.5 per environment and execute the first ``exec_horizon`` actions of each predicted chunk."""

    obs_history = False

    name = "dm05"

    def __init__(
        self,
        run_dir: str | Path,
        step: int | None = None,
        device: str = "cuda:0",
        exec_horizon: int = 25,
        diffusion_steps: int = 10,
        liger_kernel: bool | None = None,
        bf16: bool = False,
        cuda_graph: bool = False,
    ):
        super().__init__()
        run_dir = Path(run_dir).resolve()
        run = Dm05RunConfig.load(run_dir)
        if liger_kernel is not None:
            # Serving does not need the fused training kernels.
            run = dataclasses.replace(run, liger_kernel=liger_kernel)
        if bf16:
            # Holds the weights in bfloat16 (12 GB instead of 23 GB); the forward pass computes in bfloat16
            # either way, and the simulator needs the remaining memory on the evaluation GPU.
            run = dataclasses.replace(run, precision_policy="bf16_mixed")
        self.supported_tracks = (run.track,)
        self.raw_state_dim = run.raw_state_dim
        if step is None:
            checkpoint = latest_checkpoint(run_dir) or run_dir / RELEASE_CHECKPOINT
        else:
            checkpoint = run_dir / f"checkpoint-{step}"
        assert checkpoint is not None and checkpoint.is_dir(), f"{run_dir} has no checkpoint {step}"
        assert 0 < exec_horizon <= run.action_horizon, "exec_horizon must fit in one chunk"
        self.policy = D01Dm05Policy(checkpoint, run, device, diffusion_steps, cuda_graph)
        self.version = f"{run_dir.name}/{checkpoint.name}"
        self.exec_horizon = exec_horizon
        self._latest: dict[int, dict] = {}
        self._warm_up()

    def _warm_up(self) -> None:
        """Run one inference before serving so CUDA setup does not delay the first request."""
        images = {camera.key: np.zeros((camera.height, camera.width, 3), np.uint8) for camera in D01.cameras}
        started = time.monotonic()
        self.policy.infer(raw_sample(images, np.zeros(self.raw_state_dim, np.float32), "warm up"))
        logging.getLogger(__name__).info("Warm-up inference took %.1f s", time.monotonic() - started)

    @property
    def action_horizon(self) -> int:
        return self.exec_horizon

    def configure(self) -> None:
        self._latest = {}

    def reset(self, env_ids: list[int]) -> None:
        for env_id in env_ids:
            self._latest.pop(env_id, None)

    def update_obs(self, frames: list[dict]) -> None:
        for frame in frames:
            images = {key: camera["color"] for key, camera in frame["vision"].items()}
            state = self.interface.concat(frame["state"], self.embodiment)
            if self.interface.tactile_keys:
                state = np.concatenate([state, obs_tactile_vector(frame, self.interface, self.embodiment)])
            self._latest[frame["env_idx"]] = raw_sample(images, state, frame["instruction"])

    def get_action(self, env_ids: list[int]) -> list[list[dict]]:
        chunks = []
        for env_id in env_ids:
            actions = self.policy.infer(self._latest[env_id])
            chunks.append(action_frames_from_matrix(actions[: self.exec_horizon], self.interface, self.embodiment))
        return chunks


def main(argv: list[str] | None = None) -> int:
    from sharpa_policy_protocol.server import PolicyServer

    parser = argparse.ArgumentParser(description="Serve a DM0.5 run directory as a benchmark policy.")
    parser.add_argument("--run_dir", type=Path, required=True)
    parser.add_argument(
        "--step", type=int, default=None, help="Checkpoint step; the latest, or the released checkpoint, by default"
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--exec_horizon", type=int, default=25)
    parser.add_argument("--diffusion_steps", type=int, default=10, help="Flow-matching integration steps")
    parser.add_argument(
        "--liger_kernel",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Apply the fused Gemma3 kernels; off by default when serving",
    )
    parser.add_argument("--bf16", action="store_true", help="Hold the weights in bfloat16 to halve GPU memory")
    parser.add_argument(
        "--cuda_graph",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Replay the action expert through OpenDM's suffix CUDA Graphs; off by default when serving",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, force=True)
    model = Dm05PolicyModel(
        args.run_dir,
        args.step,
        args.device,
        args.exec_horizon,
        args.diffusion_steps,
        liger_kernel=args.liger_kernel,
        bf16=args.bf16,
        cuda_graph=args.cuda_graph,
    )
    PolicyServer(model, args.host, args.port).serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
