# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Serve an exported MolmoAct2 checkpoint (see ``export_checkpoint``) as a benchmark PolicyModel."""

from __future__ import annotations

import argparse
import logging
import numpy as np
import time
from pathlib import Path

from sharpa_policy_protocol.frames import action_frames_from_matrix
from sharpa_policy_protocol.model import PolicyModel
from sharpa_policy_protocol.spec import D01
from sharpa_policy_zoo.molmoact2.d01_policy import D01MolmoPolicy, MolmoRunConfig


class MolmoPolicyModel(PolicyModel):
    """Run MolmoAct2 per environment and execute the first ``exec_horizon`` actions of each predicted chunk."""

    obs_history = False

    name = "molmoact2"

    def __init__(
        self,
        run_dir: str | Path,
        device: str = "cuda:0",
        exec_horizon: int = 25,
        num_steps: int = 10,
        bf16: bool = False,
        enable_cuda_graph: bool = False,
    ):
        super().__init__()
        run_dir = Path(run_dir).resolve()
        run = MolmoRunConfig.load(run_dir)
        checkpoint = run_dir / "hf_model"
        assert (checkpoint / "norm_stats.json").is_file(), f"{checkpoint} is not an exported MolmoAct2 checkpoint"
        assert 0 < exec_horizon <= run.action_horizon, "exec_horizon must fit in one chunk"
        self.supported_tracks = (run.track,)
        self.action_chunk = run.action_horizon
        self.action_dim = run.action_dim
        self.policy = D01MolmoPolicy(checkpoint, run.track, run.delta_mask, device, num_steps, bf16, enable_cuda_graph)
        self.version = run_dir.name
        self.exec_horizon = exec_horizon
        self._latest: dict[int, tuple[dict, np.ndarray, str]] = {}
        self._warm_up()

    def _warm_up(self) -> None:
        """Run one inference before serving so CUDA setup does not delay the first request."""
        images = {camera.key: np.zeros((camera.height, camera.width, 3), np.uint8) for camera in D01.cameras}
        started = time.monotonic()
        actions = self.policy.infer(images, np.zeros(self.action_dim, np.float32), "warm up")
        assert actions.shape == (self.action_chunk, self.action_dim), f"Predicted actions have shape {actions.shape}"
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
            self._latest[frame["env_idx"]] = (images, state, frame["instruction"])

    def get_action(self, env_ids: list[int]) -> list[list[dict]]:
        chunks = []
        for env_id in env_ids:
            actions = self.policy.infer(*self._latest[env_id])
            chunks.append(action_frames_from_matrix(actions[: self.exec_horizon], self.interface, self.embodiment))
        return chunks


def main(argv: list[str] | None = None) -> int:
    from sharpa_policy_protocol.server import PolicyServer

    parser = argparse.ArgumentParser(description="Serve an exported MolmoAct2 checkpoint as a benchmark policy.")
    parser.add_argument("--run_dir", type=Path, required=True, help="Directory written by export_checkpoint")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--exec_horizon", type=int, default=25)
    parser.add_argument("--num_steps", type=int, default=10, help="Flow-matching integration steps")
    parser.add_argument("--bf16", action="store_true", help="bfloat16 weights and autocast instead of float32")
    parser.add_argument("--cuda_graph", action="store_true", help="CUDA-graph capture of the action expert")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, force=True)
    model = MolmoPolicyModel(
        args.run_dir, args.device, args.exec_horizon, args.num_steps, args.bf16, enable_cuda_graph=args.cuda_graph
    )
    PolicyServer(model, args.host, args.port).serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
