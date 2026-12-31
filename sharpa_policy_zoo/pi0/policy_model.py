# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Serve a fine-tuned PyTorch pi0 or pi0.5 checkpoint as a benchmark PolicyModel."""

from __future__ import annotations

import argparse
import dataclasses
import logging
import numpy as np
import time
from pathlib import Path

import safetensors.torch
from openpi import transforms as _transforms
from openpi.policies import policy as _policy
from openpi.shared import normalize as _normalize

from sharpa_policy_protocol.frames import action_frames_from_matrix, obs_tactile_vector
from sharpa_policy_protocol.model import PolicyModel
from sharpa_policy_protocol.spec import D01
from sharpa_policy_zoo.pi0.d01_policy import Pi0RunConfig, build_model, make_train_config, raw_sample

RELEASE_CHECKPOINT = "release"
"""Checkpoint directory name of released weights, served when a run has no numbered checkpoint."""


def load_trained_policy(
    run_dir: Path, step: int | str, device: str, num_denoising_steps: int, compile_mode: str | None
) -> _policy.Policy:
    """Build an openpi Policy for a checkpoint with the transforms of ``create_trained_policy``.

    Unlike openpi's helper, the model is created and loaded directly on ``device``, so no float32 host copy
    of the 3B-parameter model is made. ``model.safetensors`` holds the EMA weights when the run used them.
    ``compile_mode`` None runs eagerly; otherwise it is passed to ``torch.compile`` for ``sample_actions``.
    """
    run = Pi0RunConfig.load(run_dir)
    config = make_train_config(run_dir, run)
    checkpoint_dir = run_dir / "checkpoints" / str(step)
    model = build_model(dataclasses.replace(config.model, pytorch_compile_mode=compile_mode), run, device)
    safetensors.torch.load_model(model, str(checkpoint_dir / "model.safetensors"), device=device)
    model.paligemma_with_expert.to_bfloat16_for_selected_params("bfloat16")
    data_config = config.data.create(config.assets_dirs, config.model)
    # Use the statistics saved with the checkpoint, as create_trained_policy does.
    norm_stats = _normalize.load(checkpoint_dir / "assets" / run.asset_id)
    use_quantiles = data_config.use_quantile_norm
    return _policy.Policy(
        model,
        transforms=[
            *data_config.data_transforms.inputs,
            _transforms.Normalize(norm_stats, use_quantiles=use_quantiles),
            *data_config.model_transforms.inputs,
        ],
        output_transforms=[
            *data_config.model_transforms.outputs,
            _transforms.Unnormalize(norm_stats, use_quantiles=use_quantiles),
            *data_config.data_transforms.outputs,
        ],
        sample_kwargs={"num_steps": num_denoising_steps},
        is_pytorch=True,
        pytorch_device=device,
    )


class Pi0PolicyModel(PolicyModel):
    """Run pi0 or pi0.5 per environment and execute the first ``exec_horizon`` actions of each predicted chunk."""

    obs_history = False

    name = "pi0"

    def __init__(
        self,
        run_dir: str | Path,
        step: int | None = None,
        device: str = "cuda:0",
        exec_horizon: int = 25,
        num_denoising_steps: int = 10,
        compile_mode: str | None = None,
    ):
        super().__init__()
        run_dir = Path(run_dir).resolve()
        run = Pi0RunConfig.load(run_dir)
        self.name = "pi05" if run.pi05 else "pi0"
        self.supported_tracks = (run.track,)
        self.raw_state_dim = run.raw_state_dim
        checkpoints = run_dir / "checkpoints"
        if step is None:
            steps = [int(path.name) for path in checkpoints.iterdir() if path.name.isdigit()]
            step = max(steps) if steps else RELEASE_CHECKPOINT
        assert (checkpoints / str(step)).is_dir(), f"{run_dir} has no checkpoint {step}"
        assert 0 < exec_horizon <= run.action_horizon, "exec_horizon must fit in one chunk"
        self.policy = load_trained_policy(run_dir, step, device, num_denoising_steps, compile_mode)
        self.version = f"{run_dir.name}/{step}"
        self.exec_horizon = exec_horizon
        self._latest: dict[int, dict] = {}
        self._warm_up()

    def _warm_up(self) -> None:
        """Run one inference before serving so compilation and CUDA setup do not delay the first request."""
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
            actions = np.asarray(self.policy.infer(self._latest[env_id])["actions"])
            chunks.append(action_frames_from_matrix(actions[: self.exec_horizon], self.interface, self.embodiment))
        return chunks


def main(argv: list[str] | None = None) -> int:
    from sharpa_policy_protocol.server import PolicyServer

    parser = argparse.ArgumentParser(description="Serve a pi0 run directory as a benchmark policy.")
    parser.add_argument("--run_dir", type=Path, required=True)
    parser.add_argument(
        "--step", type=int, default=None, help="Checkpoint step; the latest, or the released checkpoint, by default"
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--exec_horizon", type=int, default=25)
    parser.add_argument("--compile_mode", default=None, help="torch.compile mode, e.g. max-autotune; eager if unset")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, force=True)
    model = Pi0PolicyModel(args.run_dir, args.step, args.device, args.exec_horizon, compile_mode=args.compile_mode)
    PolicyServer(model, args.host, args.port).serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
