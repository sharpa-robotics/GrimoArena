# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Serve an InternW0-delta D01 export through the benchmark policy protocol.

The model predicts 32 steps and the server returns the first 10 (upstream RoboDojo's replan cadence), so the client
asks again every 10 control steps. Every environment keeps its own upstream session: episode-start anchor frame,
the frame 32 steps back and the pending-action bookkeeping. Actions leave the server as absolute joint targets.
"""

from __future__ import annotations

import argparse
import logging
import numpy as np
from pathlib import Path

from sharpa_policy_protocol.frames import action_frames_from_matrix, obs_state_vector, validate_obs_frame
from sharpa_policy_protocol.model import PolicyModel
from sharpa_policy_protocol.spec import D01
from sharpa_policy_zoo.internw0_delta.contract import (
    ACTION_MODES,
    ClipGeometry,
    decode_actions,
    policy_interface,
    vector_names,
    vector_units,
)


def check_export_spec(spec: dict) -> None:
    """Reject exports whose vector layout, cameras, rate or geometry differ from this adapter."""
    track = spec["track"]
    interface = policy_interface(track)
    assert spec["embodiment"] == D01.name, "Export is for another embodiment"
    assert spec["joint_names"] == vector_names(track), "Export joint order differs"
    assert spec["units"] == vector_units(track), "Export units differ"
    assert spec["cameras"] == list(interface.camera_keys), "Export cameras differ"
    assert spec["control_hz"] == D01.control_hz, "Export control rate differs"
    assert spec["action_mode"] in ACTION_MODES, "Unknown action representation"
    assert type(spec["num_inference_steps"]) is int and spec["num_inference_steps"] > 0
    ClipGeometry(**spec["geometry"])


class InternW0PolicyModel(PolicyModel):
    """Per-environment upstream sessions over one shared model backend."""

    name = "internw0_delta"
    supported_tracks = ("core", "mobile")

    def __init__(self, spec: dict, backend, version: str = "0"):
        super().__init__()
        check_export_spec(spec)
        self.spec = spec
        self.backend = backend
        self.geometry = ClipGeometry(**spec["geometry"])
        self.supported_tracks = (spec["track"],)
        self.version = version
        self._sessions: dict[int, object] = {}
        self._latest: dict[int, tuple[dict, np.ndarray, str]] = {}

    @property
    def action_horizon(self) -> int:
        return self.geometry.execute_steps

    def new_connection(self) -> InternW0PolicyModel:
        """A model for another client connection: same backend, no environment state."""
        return InternW0PolicyModel(self.spec, self.backend, self.version)

    def configure(self) -> None:
        self._sessions = {env_id: self.backend.new_session() for env_id in range(self.num_envs)}
        self._latest.clear()

    def _check_ids(self, env_ids) -> None:
        assert len(env_ids) == len(set(env_ids)), f"Duplicate environment ids: {env_ids}"
        for env_id in env_ids:
            assert type(env_id) is int and 0 <= env_id < self.num_envs, f"Invalid environment id {env_id}"

    def reset(self, env_ids: list[int]) -> None:
        self._check_ids(env_ids)
        for env_id in env_ids:
            self._sessions[env_id].reset_model()
            self._latest.pop(env_id, None)

    def update_obs(self, frames: list[dict]) -> None:
        self._check_ids([frame["env_idx"] for frame in frames])
        prepared = []
        # Validate and convert the whole batch before any environment's state changes.
        for frame in frames:
            validate_obs_frame(frame, self.interface, self.embodiment)
            instruction = frame.get("instruction")
            assert isinstance(instruction, str) and instruction.strip(), "A nonempty task instruction is required"
            state = obs_state_vector(frame, self.interface, self.embodiment).astype(np.float32)
            assert np.isfinite(state).all(), "Non-finite state"
            prepared.append((frame["env_idx"], self.backend.adapt(frame, state), state, instruction))
        for env_id, observation, state, instruction in prepared:
            session = self._sessions[env_id]
            if session.pending_model_actions:
                # The observation that follows an executed action of the current chunk.
                session.update_obs(observation)
            self._latest[env_id] = (observation, state, instruction)

    def get_action(self, env_ids: list[int]) -> list[list[dict]]:
        self._check_ids(env_ids)
        for env_id in env_ids:
            assert env_id in self._latest, f"No observation for environment {env_id}"
        chunks = []
        for env_id in env_ids:
            observation, state, instruction = self._latest[env_id]
            encoded = np.asarray(
                self._sessions[env_id].get_action({"observation": observation, "instruction": instruction}),
                dtype=np.float32,
            )
            expected = (self.geometry.execute_steps, self.interface.dim(self.embodiment))
            assert encoded.shape == expected and np.isfinite(encoded).all(), f"Invalid chunk {encoded.shape}"
            absolute = decode_actions(encoded, state, self.spec["track"], self.spec["action_mode"])
            chunks.append(action_frames_from_matrix(absolute, self.interface, self.embodiment))
        return chunks


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", "--run_dir", type=Path, required=True, help="Training output or export dir")
    parser.add_argument("--weights-root", type=Path, required=True, help="VAE, T5 and RynnBrain backbones")
    parser.add_argument("--upstream", type=Path, default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)

    from sharpa_policy_zoo.internw0_delta.inference import RELEASE_MARKER, InternW0Backend
    from sharpa_policy_zoo.internw0_delta.prepare import upstream_root
    from sharpa_policy_zoo.internw0_delta.server import SessionPolicyServer

    root = args.run_dir.resolve()
    export = root if (root / "EXPORT_COMPLETE").is_file() else root / "final"
    backend = InternW0Backend.load(
        export,
        weights_root=args.weights_root,
        upstream=upstream_root(args.upstream),
        device=args.device,
        seed=args.seed,
    )
    step = backend.spec.get("step", RELEASE_MARKER)
    version = f"{export.parent.name if export.name == 'final' else export.name}/{step}"
    model = InternW0PolicyModel(backend.spec, backend, version)
    SessionPolicyServer(model, args.host, args.port).serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
