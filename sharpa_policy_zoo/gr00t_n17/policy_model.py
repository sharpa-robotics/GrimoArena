# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Serve a fine-tuned GR00T N1.7 checkpoint as a benchmark PolicyModel."""

from __future__ import annotations

import argparse
import json
import logging
import numpy as np
import time
from pathlib import Path

from sharpa_policy_protocol.frames import action_frames_from_matrix, obs_tactile_vector
from sharpa_policy_protocol.model import PolicyModel
from sharpa_policy_protocol.spec import D01, TRACKS, interface_for_track
from sharpa_policy_zoo.gr00t_n17.hub_offline import skip_offline_mistral_check
from sharpa_policy_zoo.gr00t_n17.modality import (
    ACTION_HORIZON,
    EXEC_HORIZON,
    LANGUAGE_KEY,
    TACTILE_KEY,
    TACTILE_NORM_FILE,
    action_layout,
    camera_image,
    clip_tactile,
)


class Gr00tN17PolicyModel(PolicyModel):
    """Run GR00T N1.7 on all requesting environments in one batch and execute the first ``exec_horizon`` actions.

    Args:
        checkpoint_dir: Saved training checkpoint, holding the model and its ``processor`` directory. On tactile
            tracks its parent directory holds the raw training tactile statistics.
        track: Benchmark track the checkpoint was trained on.
        device: Torch device for inference.
        exec_horizon: Actions executed per predicted chunk.
    """

    obs_history = False

    name = "gr00t_n1_7"

    def __init__(
        self, checkpoint_dir: str | Path, track: str, device: str = "cuda:0", exec_horizon: int = EXEC_HORIZON
    ):
        super().__init__()
        from gr00t.data.embodiment_tags import EmbodimentTag
        from gr00t.policy.gr00t_policy import Gr00tPolicy

        skip_offline_mistral_check()
        checkpoint_dir = Path(checkpoint_dir).resolve()
        assert 0 < exec_horizon <= ACTION_HORIZON, "exec_horizon must fit in one chunk"
        self.supported_tracks = (track,)
        self.policy = Gr00tPolicy(EmbodimentTag.NEW_EMBODIMENT, str(checkpoint_dir), device=device)
        self.version = f"{checkpoint_dir.parent.name}/{checkpoint_dir.name}"
        self.exec_horizon = exec_horizon
        self._latest: dict[int, dict] = {}
        self.tactile_norm = None
        if interface_for_track(track).tactile_keys:
            self.tactile_norm = json.loads((checkpoint_dir.parent / TACTILE_NORM_FILE).read_text())
        # The handshake sets the same values again; warm-up needs them earlier.
        self.interface = interface_for_track(track)
        self.embodiment = D01
        self._warm_up()

    def _warm_up(self) -> None:
        """Run one inference before serving so CUDA setup does not delay the first request."""
        state = {key: np.zeros(D01.part(key).dim, np.float32) for key in self.interface.part_keys}
        if self.interface.tactile_keys:
            state[TACTILE_KEY] = np.zeros(self.interface.tactile_dim(D01), np.float32)
        images = {
            camera.key: camera_image(np.zeros((camera.height, camera.width, 3), np.uint8)) for camera in D01.cameras
        }
        started = time.monotonic()
        self._infer([{"images": images, "state": state, "instruction": "warm up"}])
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
            state = {key: np.asarray(frame["state"][key], np.float32) for key in self.interface.part_keys}
            if self.interface.tactile_keys:
                tactile = obs_tactile_vector(frame, self.interface, self.embodiment).astype(np.float32)
                state[TACTILE_KEY] = clip_tactile(tactile, self.tactile_norm)
            images = {key: camera_image(frame["vision"][key]["color"]) for key in self.interface.camera_keys}
            self._latest[frame["env_idx"]] = {"images": images, "state": state, "instruction": frame["instruction"]}

    def _infer(self, observations: list[dict]) -> np.ndarray:
        """Return the absolute action chunks ``(B, ACTION_HORIZON, dim)`` predicted for each observation.

        Each row holds the joint targets, followed by the base velocity command on mobile tracks.
        """
        batch = {
            "video": {
                key: np.stack([obs["images"][key] for obs in observations])[:, None]
                for key in self.interface.camera_keys
            },
            "state": {
                key: np.stack([obs["state"][key] for obs in observations])[:, None] for key in observations[0]["state"]
            },
            "language": {LANGUAGE_KEY: [[obs["instruction"]] for obs in observations]},
        }
        action, _ = self.policy.get_action(batch)
        return np.concatenate([action[key] for key in action_layout(self.interface)], axis=-1)

    def get_action(self, env_ids: list[int]) -> list[list[dict]]:
        actions = self._infer([self._latest[env_id] for env_id in env_ids])
        return [
            action_frames_from_matrix(chunk[: self.exec_horizon], self.interface, self.embodiment) for chunk in actions
        ]


def main(argv: list[str] | None = None) -> int:
    from sharpa_policy_protocol.server import PolicyServer

    parser = argparse.ArgumentParser(description="Serve a GR00T N1.7 checkpoint as a benchmark policy.")
    parser.add_argument("--checkpoint_dir", type=Path, required=True)
    parser.add_argument("--track", choices=tuple(TRACKS), required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--exec_horizon", type=int, default=EXEC_HORIZON)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, force=True)
    model = Gr00tN17PolicyModel(args.checkpoint_dir, args.track, args.device, args.exec_horizon)
    PolicyServer(model, args.host, args.port).serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
