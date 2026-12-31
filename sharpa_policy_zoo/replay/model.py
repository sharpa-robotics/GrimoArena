# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Open-loop replay of one recorded episode's targets, for checking the benchmark pipeline end to end."""

from __future__ import annotations

import argparse
import logging
import numpy as np
from pathlib import Path

from sharpa_policy_protocol.dataset import EpisodeReader, session_meta
from sharpa_policy_protocol.frames import action_frames_from_matrix
from sharpa_policy_protocol.model import PolicyModel
from sharpa_policy_protocol.spec import TRACKS

logger = logging.getLogger(__name__)


class ReplayPolicyModel(PolicyModel):
    """Return the recorded targets of an episode in order; the last target repeats.

    Observations do not affect the actions. Each observed joint state is compared with the recorded state
    of the same row, which measures how closely the evaluation environment reproduces the recording. On the
    mobile tracks the base velocity error is logged separately, and on the tactile tracks the largest observed
    and recorded tactile magnitudes.
    """

    name = "replay"
    supported_tracks = tuple(TRACKS)

    def __init__(self, episode: str | Path, horizon: int = 10):
        super().__init__()
        self.episode = Path(episode)
        self.reader: EpisodeReader | None = None
        self._horizon = horizon
        self.version = self.episode.stem
        if self.episode.name == "recording.hdf5":
            self.version = session_meta(self.episode.parent).get("recording_id") or self.episode.parent.name
        self.rows: list[int] = []
        self.observed_rows: list[int] = []
        self.tracking_errors: list[list[float]] = []
        """Per environment, the max absolute joint error (rad) between observed and recorded state, per row."""

    @property
    def action_horizon(self) -> int:
        return self._horizon

    def configure(self) -> None:
        # The episode is read with the client's track, which selects the parts and the tactile vector.
        self.reader = EpisodeReader(self.episode, embodiment=self.embodiment, interface=self.interface)
        self._position = self.interface.position_mask(self.embodiment)
        self.rows = [0] * self.num_envs
        self.observed_rows = [0] * self.num_envs
        self.tracking_errors = [[] for _ in range(self.num_envs)]

    def reset(self, env_ids: list[int]) -> None:
        for env_id in env_ids:
            if self.tracking_errors[env_id]:
                errors = np.array(self.tracking_errors[env_id])
                logger.info(
                    "env %d tracking error over %d rows: mean %.4f, max %.4f rad",
                    env_id,
                    len(errors),
                    errors.mean(),
                    errors.max(),
                )
            self.rows[env_id] = 0
            self.observed_rows[env_id] = 0
            self.tracking_errors[env_id] = []

    def update_obs(self, frames: list[dict]) -> None:
        for frame in frames:
            env_id = frame["env_idx"]
            row = self.observed_rows[env_id]
            if row < self.reader.num_rows:
                error = np.abs(self.interface.concat(frame["state"], self.embodiment) - self.reader.states[row])
                self.tracking_errors[env_id].append(float(error[self._position].max()))
                if row % 30 == 0:
                    message = f"env {env_id} row {row} tracking error {self.tracking_errors[env_id][-1]:.4f} rad"
                    if not self._position.all():
                        message += f", base velocity error {error[~self._position].max():.4f}"
                    if self.interface.tactile_keys:
                        observed_force = np.abs(self.interface.concat_tactile(frame["tactile"], self.embodiment)).max()
                        message += f", max |tactile| observed {observed_force:.2f} recorded"
                        message += f" {np.abs(self.reader.tactile[row]).max():.2f}"
                    logger.info(message)
            self.observed_rows[env_id] += 1

    def get_action(self, env_ids: list[int]) -> list[list[dict]]:
        chunks = []
        for env_id in env_ids:
            row = min(self.rows[env_id], self.reader.num_samples - 1)
            actions, _ = self.reader.action_chunk(row, self._horizon)
            chunks.append(action_frames_from_matrix(actions, self.interface, self.embodiment))
            self.rows[env_id] += self._horizon
        return chunks


def main(argv: list[str] | None = None) -> int:
    from sharpa_policy_protocol.server import PolicyServer

    parser = argparse.ArgumentParser(description="Serve one recorded episode as an open-loop policy.")
    parser.add_argument("--episode", type=Path, required=True, help="Platform H5 file")
    parser.add_argument("--horizon", type=int, default=10)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    PolicyServer(ReplayPolicyModel(args.episode, args.horizon), args.host, args.port).serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
