# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Serve a trained ACT checkpoint as a benchmark PolicyModel."""

from __future__ import annotations

import argparse
import json
import logging
import numpy as np
import torch
from pathlib import Path

from sharpa_policy_protocol.frames import action_frames_from_matrix, obs_tactile_vector
from sharpa_policy_protocol.model import PolicyModel
from sharpa_policy_zoo.act.data import NormStats, preprocess_image, target_offset
from sharpa_policy_zoo.act.detr.act_model import ACTConfig, ACTModel


class ACTPolicyModel(PolicyModel):
    """Batched ACT inference of absolute joint targets and base commands.

    By default, as in the original, the policy is queried every step and the targets of all chunks that cover the
    current step are averaged with weights ``exp(-k * i)``, ``i = 0`` for the oldest chunk. Without temporal
    aggregation the first ``exec_horizon`` targets of each chunk are executed open loop. Checkpoints trained on
    joint deltas get the observed joint state added back.
    """

    obs_history = False

    name = "act"

    def __init__(
        self,
        run_dir: str | Path,
        device: str = "cuda:0",
        temporal_agg: bool = True,
        exec_horizon: int = 25,
        agg_k: float = 0.01,
        checkpoint: str = "policy_last.pt",
    ):
        super().__init__()
        run_dir = Path(run_dir)
        self.config = ACTConfig.from_dict(json.loads((run_dir / "config.json").read_text()))
        self.stats = NormStats.load(run_dir / "stats.json")
        self.supported_tracks = (self.config.track,)
        self.device = torch.device(device)
        self.model = ACTModel(self.config).to(self.device).eval()
        self.model.load_state_dict(torch.load(run_dir / checkpoint, map_location=self.device))
        self.version = f"{run_dir.name}/{checkpoint}"
        self.temporal_agg = temporal_agg
        self.exec_horizon = exec_horizon
        assert temporal_agg or 0 < exec_horizon <= self.config.chunk_size, "exec_horizon must fit in one chunk"
        self.agg_k = agg_k
        self._latest: dict[int, tuple[np.ndarray, torch.Tensor, np.ndarray]] = {}
        self._position = np.ones(self.config.action_dim, dtype=bool)
        self._steps: list[int] = []
        self._chunks: list[list[tuple[int, np.ndarray]]] = []

    @property
    def action_horizon(self) -> int:
        return 1 if self.temporal_agg else self.exec_horizon

    def configure(self) -> None:
        state_dim = self.interface.dim(self.embodiment) + self.interface.tactile_dim(self.embodiment)
        assert state_dim == self.config.state_dim, "Checkpoint was trained on another track"
        assert self.interface.dim(self.embodiment) == self.config.action_dim, "Checkpoint was trained on another track"
        assert tuple(self.interface.camera_keys) == self.config.camera_names, "Checkpoint uses other cameras"
        self._position = self.interface.position_mask(self.embodiment)
        self._latest = {}
        self._steps = [0] * self.num_envs
        self._chunks = [[] for _ in range(self.num_envs)]

    def reset(self, env_ids: list[int]) -> None:
        for env_id in env_ids:
            self._latest.pop(env_id, None)
            self._steps[env_id] = 0
            self._chunks[env_id] = []

    def update_obs(self, frames: list[dict]) -> None:
        for frame in frames:
            joints = self.interface.concat(frame["state"], self.embodiment)
            state = joints
            if self.interface.tactile_keys:
                state = np.concatenate([joints, obs_tactile_vector(frame, self.interface, self.embodiment)])
            qpos = self.stats.normalize_state(state, self.config)
            images = torch.stack([
                preprocess_image(frame["vision"][camera]["color"], self.config.image_height, self.config.image_width)
                for camera in self.config.camera_names
            ])
            self._latest[frame["env_idx"]] = (qpos, images, joints)

    @torch.no_grad()
    def get_action(self, env_ids: list[int]) -> list[list[dict]]:
        qpos = torch.from_numpy(np.stack([self._latest[env_id][0] for env_id in env_ids])).to(self.device)
        images = torch.stack([self._latest[env_id][1] for env_id in env_ids]).to(self.device)
        predicted = self.model(qpos, images).float().cpu().numpy()
        predicted = predicted * self.stats.action_std + self.stats.action_mean
        joints = np.stack([self._latest[env_id][2] for env_id in env_ids])
        if self.config.delta_actions:
            predicted = predicted + target_offset(joints, self._position)[:, None, :]
        chunks = []
        for env_id, chunk in zip(env_ids, predicted):
            step = self._steps[env_id]
            if self.temporal_agg:
                history = [(start, past) for start, past in self._chunks[env_id] if step - start < len(past)]
                history.append((step, chunk))
                self._chunks[env_id] = history
                candidates = np.stack([past[step - start] for start, past in history])
                weights = np.exp(-self.agg_k * np.arange(len(candidates)))
                actions = (weights[:, None] * candidates).sum(0, keepdims=True) / weights.sum()
            else:
                actions = chunk[: self.exec_horizon]
            self._steps[env_id] = step + len(actions)
            chunks.append(action_frames_from_matrix(actions, self.interface, self.embodiment))
        return chunks


def main(argv: list[str] | None = None) -> int:
    from sharpa_policy_protocol.server import PolicyServer

    parser = argparse.ArgumentParser(description="Serve an ACT run directory as a benchmark policy.")
    parser.add_argument("--run_dir", type=Path, required=True)
    parser.add_argument("--checkpoint", default="policy_last.pt")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--temporal_agg", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--exec_horizon", type=int, default=25)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    model = ACTPolicyModel(args.run_dir, args.device, args.temporal_agg, args.exec_horizon, checkpoint=args.checkpoint)
    PolicyServer(model, args.host, args.port).serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
