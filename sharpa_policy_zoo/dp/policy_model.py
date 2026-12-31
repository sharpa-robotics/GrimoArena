# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Serve a trained Diffusion Policy checkpoint as a benchmark PolicyModel."""

from __future__ import annotations

import argparse
import collections
import json
import logging
import numpy as np
import torch
from pathlib import Path

from sharpa_policy_protocol.frames import action_frames_from_matrix, obs_tactile_vector
from sharpa_policy_protocol.model import PolicyModel
from sharpa_policy_zoo.dp.data import NormStats, resize_image, target_offset
from sharpa_policy_zoo.dp.model import DiffusionPolicy, DPConfig


class DPPolicyModel(PolicyModel):
    """Batched Diffusion Policy inference; delta-mode joint predictions are added to the current joint state.

    Every control step's observation is kept for the last ``n_obs_steps`` steps; at the start of an episode the
    first observation fills the missing history. The first ``exec_horizon`` targets after the current step are
    executed open loop.
    """

    name = "diffusion_policy"

    def __init__(
        self,
        run_dir: str | Path,
        device: str = "cuda:0",
        exec_horizon: int | None = None,
        checkpoint: str = "policy_last.pt",
    ):
        super().__init__()
        run_dir = Path(run_dir)
        self.config = DPConfig.from_dict(json.loads((run_dir / "config.json").read_text()))
        self.stats = NormStats.load(run_dir / "stats.json")
        self.supported_tracks = (self.config.track,)
        self.device = torch.device(device)
        self.model = DiffusionPolicy(self.config).to(self.device).eval()
        self.model.load_state_dict(torch.load(run_dir / checkpoint, map_location=self.device))
        self.version = f"{run_dir.name}/{checkpoint}"
        self.exec_horizon = exec_horizon or self.config.n_action_steps
        assert 0 < self.exec_horizon <= self.config.horizon - self.config.n_obs_steps + 1, "exec_horizon too long"
        self._history: dict[int, collections.deque] = {}
        self._position = np.ones(self.config.action_dim, dtype=bool)

    @property
    def action_horizon(self) -> int:
        return self.exec_horizon

    def configure(self) -> None:
        state_dim = self.interface.dim(self.embodiment) + self.interface.tactile_dim(self.embodiment)
        assert state_dim == self.config.state_dim, "Checkpoint was trained on another track"
        assert self.interface.dim(self.embodiment) == self.config.action_dim, "Checkpoint was trained on another track"
        assert tuple(self.interface.camera_keys) == self.config.camera_names, "Checkpoint uses other cameras"
        self._position = self.interface.position_mask(self.embodiment)
        self._history = {}

    def reset(self, env_ids: list[int]) -> None:
        for env_id in env_ids:
            self._history.pop(env_id, None)

    def update_obs(self, frames: list[dict]) -> None:
        for frame in frames:
            joints = self.interface.concat(frame["state"], self.embodiment)
            state = joints
            if self.interface.tactile_keys:
                state = np.concatenate([joints, obs_tactile_vector(frame, self.interface, self.embodiment)])
            images = torch.stack([
                resize_image(frame["vision"][camera]["color"], self.config.image_height, self.config.image_width)
                for camera in self.config.camera_names
            ])
            history = self._history.setdefault(frame["env_idx"], collections.deque(maxlen=self.config.n_obs_steps))
            history.append((self.stats.normalize_state(state, self.config), images, joints))

    def _stacked_history(self, env_id: int) -> tuple[np.ndarray, torch.Tensor, np.ndarray]:
        history = list(self._history[env_id])
        history = [history[0]] * (self.config.n_obs_steps - len(history)) + history
        state = np.stack([entry[0] for entry in history])
        images = torch.stack([entry[1] for entry in history])
        return state, images, history[-1][2]

    @torch.no_grad()
    def get_action(self, env_ids: list[int]) -> list[list[dict]]:
        stacked = [self._stacked_history(env_id) for env_id in env_ids]
        state = torch.from_numpy(np.stack([entry[0] for entry in stacked])).to(self.device)
        images = torch.stack([entry[1] for entry in stacked]).to(self.device).float().div_(255.0)
        predicted = self.model.sample(images, state).cpu().numpy()
        start = self.config.n_obs_steps - 1
        targets = self.stats.unnormalize_actions(predicted[:, start : start + self.exec_horizon])
        if self.config.action_mode == "delta":
            joints = np.stack([entry[2] for entry in stacked])
            targets = targets + target_offset(joints, self._position)[:, None, :]
        return [action_frames_from_matrix(actions, self.interface, self.embodiment) for actions in targets]


def main(argv: list[str] | None = None) -> int:
    from sharpa_policy_protocol.server import PolicyServer

    parser = argparse.ArgumentParser(description="Serve a Diffusion Policy run directory as a benchmark policy.")
    parser.add_argument("--run_dir", type=Path, required=True)
    parser.add_argument("--checkpoint", default="policy_last.pt")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--exec_horizon", type=int, default=None, help="Defaults to the trained n_action_steps")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    model = DPPolicyModel(args.run_dir, args.device, args.exec_horizon, args.checkpoint)
    PolicyServer(model, args.host, args.port).serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
