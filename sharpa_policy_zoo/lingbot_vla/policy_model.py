# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Serve a post-trained LingBot-VLA checkpoint as a benchmark PolicyModel."""

from __future__ import annotations

import argparse
import dataclasses
import logging
import numpy as np
import re
import time
from pathlib import Path

from sharpa_policy_protocol.frames import action_frames_from_matrix
from sharpa_policy_protocol.model import PolicyModel
from sharpa_policy_protocol.spec import D01
from sharpa_policy_zoo.lingbot_vla.d01_policy import D01LingbotPolicy, LingbotRunConfig, RunPaths, raw_sample

RELEASE_CHECKPOINT = "release"
"""Checkpoint directory name of released weights, served when a run has no numbered checkpoint."""


def checkpoint_steps(run_dir: Path) -> list[int]:
    """Return the steps of the run's checkpoints that hold served weights, in increasing order."""
    steps = []
    for path in (run_dir / "checkpoints").glob("global_step_*"):
        match = re.fullmatch(r"global_step_(\d+)", path.name)
        if match and (path / "hf_ckpt" / "lingbotvla_cli.yaml").is_file():
            steps.append(int(match.group(1)))
    return sorted(steps)


class LingbotPolicyModel(PolicyModel):
    """Run LingBot-VLA per environment and execute the first ``exec_horizon`` actions of each predicted chunk."""

    obs_history = False

    name = "lingbot_vla"

    def __init__(
        self,
        run_dir: str | Path,
        step: int | None = None,
        device: str = "cuda:0",
        exec_horizon: int = 25,
        num_denoising_steps: int = 10,
        tokenizer: Path | None = None,
        use_bf16: bool = True,
        use_compile: bool = False,
    ):
        super().__init__()
        run_dir = Path(run_dir).resolve()
        run = LingbotRunConfig.load(run_dir)
        paths = RunPaths.load(run_dir)
        if tokenizer is not None:
            paths = dataclasses.replace(paths, tokenizer_path=Path(tokenizer).resolve())
        self.supported_tracks = (run.track,)
        if step is None:
            steps = checkpoint_steps(run_dir)
            step = steps[-1] if steps else RELEASE_CHECKPOINT
        name = step if step == RELEASE_CHECKPOINT else f"global_step_{step}"
        checkpoint = run_dir / "checkpoints" / name / "hf_ckpt"
        assert checkpoint.is_dir(), f"{checkpoint} does not exist"
        assert 0 < exec_horizon <= run.chunk_size, "exec_horizon must fit in one chunk"
        self.chunk_size = run.chunk_size
        self.action_dim = run.action_dim
        self.policy = D01LingbotPolicy(
            checkpoint, paths, run.action_dim, device, num_denoising_steps, use_bf16, use_compile
        )
        self.version = f"{run_dir.name}/{step}"
        self.exec_horizon = exec_horizon
        self._latest: dict[int, dict] = {}
        self._warm_up()

    def _warm_up(self) -> None:
        """Run one inference before serving so compilation and CUDA setup do not delay the first request."""
        images = {camera.key: np.zeros((camera.height, camera.width, 3), np.uint8) for camera in D01.cameras}
        sample = raw_sample(images, np.zeros(self.action_dim, np.float32), "warm up", self.chunk_size)
        started = time.monotonic()
        self.policy.infer(sample)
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
            self._latest[frame["env_idx"]] = raw_sample(images, state, frame["instruction"], self.chunk_size)

    def get_action(self, env_ids: list[int]) -> list[list[dict]]:
        chunks = []
        for env_id in env_ids:
            actions = self.policy.infer(self._latest[env_id])
            chunks.append(action_frames_from_matrix(actions[: self.exec_horizon], self.interface, self.embodiment))
        return chunks


def main(argv: list[str] | None = None) -> int:
    from sharpa_policy_protocol.server import PolicyServer

    parser = argparse.ArgumentParser(description="Serve a LingBot-VLA run directory as a benchmark policy.")
    parser.add_argument("--run_dir", type=Path, required=True)
    parser.add_argument(
        "--step", type=int, default=None, help="Checkpoint step; the latest, or the released checkpoint, by default"
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--exec_horizon", type=int, default=25, help="LingBot-VLA's real-robot setting is 25")
    parser.add_argument("--num_denoising_steps", type=int, default=10)
    parser.add_argument("--tokenizer", type=Path, default=None, help="Qwen2.5-VL-3B-Instruct; the run's by default")
    parser.add_argument("--fp32", action="store_true", help="Serve float32 weights instead of LingBot-VLA's bfloat16")
    parser.add_argument("--compile", action="store_true", help="torch.compile the model, as --use_compile does")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, force=True)
    model = LingbotPolicyModel(
        args.run_dir,
        args.step,
        args.device,
        args.exec_horizon,
        args.num_denoising_steps,
        args.tokenizer,
        use_bf16=not args.fp32,
        use_compile=args.compile,
    )
    PolicyServer(model, args.host, args.port).serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
