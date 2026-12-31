# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""D01 protocol adapter with per-environment observations and action reconstruction."""

import copy
import numpy as np

from .spec import CAMERAS, CONTROL_HZ, SCHEMA_VERSION, action_frames, decode_actions, state_vector


class PolicyAdapter:
    name = "fastwam_d01"

    def __init__(
        self,
        normalization,
        backend=None,
        *,
        horizon=32,
        execute_steps=32,
        track=None,
        version="offline-draft",
    ):
        if not 0 < execute_steps <= horizon:
            raise ValueError("Execution horizon must fit prediction horizon")
        self.normalization = normalization
        self.track = track or normalization.track
        if self.track != normalization.track:
            raise ValueError("Normalization track differs from policy track")
        self.dim = normalization.dim
        self.backend = backend
        self.horizon = horizon
        self.execute_steps = execute_steps
        self.version = version
        self.latest = {}
        self.num_envs = 0

    @property
    def action_horizon(self):
        return self.execute_steps

    def hello(self, request):
        if request.get("schema_version") != SCHEMA_VERSION or request.get("embodiment") != "sharpa_d01":
            raise ValueError("Unsupported protocol or embodiment")
        if request.get("track") != self.track:
            raise ValueError(f"This policy requires track={self.track}")
        if abs(float(request.get("control_hz", 0)) - CONTROL_HZ) > 1e-6:
            raise ValueError("D01 requires 30 Hz")
        count = request.get("num_envs")
        if type(count) is not int or count <= 0:
            raise ValueError("num_envs must be a positive integer")
        self.num_envs = count
        self.latest.clear()
        return {
            "schema_version": SCHEMA_VERSION,
            "policy_name": self.name,
            "policy_version": self.version,
            "track": self.track,
            "action_horizon": self.action_horizon,
            "cameras": [c["key"] for c in CAMERAS],
        }

    def _ids(self, ids):
        if not self.num_envs or any(type(i) is not int or not 0 <= i < self.num_envs for i in ids):
            raise ValueError("Handshake required and environment IDs must be in range")
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate environment IDs")

    def reset(self, env_ids):
        self._ids(env_ids)
        for env in env_ids:
            self.latest.pop(env, None)

    def update_obs(self, frames):
        self._ids([f["env_idx"] for f in frames])
        pending = {}
        for frame in frames:
            if (
                frame.get("schema_version") != SCHEMA_VERSION
                or not isinstance(frame.get("instruction"), str)
                or not frame["instruction"].strip()
            ):
                raise ValueError("Invalid observation protocol or instruction")
            state_vector(frame["state"], self.track)
            for camera in CAMERAS:
                image = frame["vision"][camera["key"]]["color"]
                if image.shape != (camera["height"], camera["width"], 3) or image.dtype != np.uint8:
                    raise ValueError(f"Invalid RGB for {camera['key']}")
            pending[frame["env_idx"]] = copy.deepcopy(frame)
        self.latest.update(pending)

    def get_action(self, env_ids):
        self._ids(env_ids)
        if self.backend is None:
            raise RuntimeError("No model backend loaded; offline adapter cannot produce robot commands")
        frames, anchors, states = [], [], []
        for env in env_ids:
            if env not in self.latest:
                raise RuntimeError(f"Environment {env} requires a new observation after reset")
            frame = self.latest[env]
            anchor = state_vector(frame["state"], self.track)
            state = self.normalization.forward("state", anchor)
            if not np.isfinite(state).all():
                raise ValueError("Non-finite normalized state")
            frames.append(frame)
            anchors.append(anchor)
            states.append(state)
        if not frames:
            return []
        if hasattr(self.backend, "predict_batch"):
            predictions = self.backend.predict_batch(frames, np.stack(states))
            if len(predictions) != len(frames):
                raise ValueError("Backend returned a different environment count")
        else:
            predictions = [self.backend.predict(f, s) for f, s in zip(frames, states)]
        chunks = []
        for prediction, anchor in zip(predictions, anchors):
            prediction = np.asarray(prediction, dtype=np.float32)
            if prediction.shape != (self.horizon, self.dim) or not np.isfinite(prediction).all():
                raise ValueError(f"Backend output must be finite horizon x {self.dim}")
            encoded = self.normalization.backward("action", prediction)
            absolute = decode_actions(encoded, anchor, self.track)
            if not np.isfinite(absolute).all():
                raise ValueError("Non-finite reconstructed action targets")
            chunks.append(action_frames(absolute[: self.execute_steps], self.track))
        return chunks


from sharpa_policy_protocol.model import PolicyModel


class FastWAMPolicyModel(PolicyModel):
    """Wrap the current-frame model in Arena's per-environment policy contract."""

    name = "fastwam_d01"

    def __init__(self, adapter):
        super().__init__()
        self.adapter = adapter
        self.version = adapter.version
        self.supported_tracks = (adapter.track,)

    @property
    def action_horizon(self):
        return self.adapter.action_horizon

    def hello(self, request):
        self.adapter.hello(request)
        return super().hello(request)

    def reset(self, env_ids):
        return self.adapter.reset(env_ids)

    def update_obs(self, frames):
        return self.adapter.update_obs(frames)

    def get_action(self, env_ids):
        return self.adapter.get_action(env_ids)


def as_benchmark_policy(adapter):
    return FastWAMPolicyModel(adapter)
