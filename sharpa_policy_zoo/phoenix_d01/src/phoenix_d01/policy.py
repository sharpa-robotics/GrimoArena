# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Public benchmark PolicyModel with absolute wire actions and per-environment observations."""

import copy
import numpy as np

from phoenix_d01.contract import CAMERA_LAYOUT, HORIZON, MODEL_DIM, NATIVE_DIM, decode_actions

from sharpa_policy_protocol.frames import action_frames_from_matrix, obs_state_vector, validate_obs_frame
from sharpa_policy_protocol.model import PolicyModel
from sharpa_policy_protocol.spec import D01, MOBILE


class PolicyAdapter:
    def __init__(self, normalization, backend):
        self.normalization, self.backend = normalization, backend

    def predict(self, frame):
        from phoenix_d01.data import pad_native, preprocess_images

        state = obs_state_vector(frame, MOBILE, D01)
        images = preprocess_images({key: frame["vision"][key]["color"] for key in CAMERA_LAYOUT})
        proprio = pad_native(self.normalization.state.encode(state[None]))
        result = np.asarray(
            self.backend.predict(images.squeeze(2).unsqueeze(0), proprio, frame["instruction"]), np.float32
        )
        if result.shape != (HORIZON, MODEL_DIM) or not np.isfinite(result).all() or result[:, NATIVE_DIM:].any():
            raise ValueError("Backend must return finite 32x80 predictions with zero padding")
        encoded = self.normalization.action.decode(result[:, :NATIVE_DIM])
        return decode_actions(encoded, state)


class PhoenixPolicyModel(PolicyModel):
    name = "phoenix"
    supported_tracks = ("mobile",)

    def __init__(self, adapter, *, version="cpu-unvalidated"):
        super().__init__()
        self.adapter, self.version = adapter, version
        self._latest = {}

    @property
    def action_horizon(self):
        return HORIZON

    def hello(self, request):
        info = super().hello(request)
        info["obs_history"] = True
        return info

    def configure(self):
        self._latest.clear()

    def _ids(self, ids):
        if (
            self.interface is None
            or len(ids) != len(set(ids))
            or any(type(i) is not int or not 0 <= i < self.num_envs for i in ids)
        ):
            raise ValueError("Invalid environment ids or missing handshake")

    def reset(self, env_ids):
        self._ids(env_ids)
        for i in env_ids:
            self._latest.pop(i, None)

    def update_obs(self, frames):
        self._ids([f["env_idx"] for f in frames])
        for frame in frames:
            validate_obs_frame(frame, self.interface, self.embodiment)
            if not isinstance(frame.get("instruction"), str) or not frame["instruction"].strip():
                raise ValueError("Nonempty instruction required")
        # Validate the entire update before replacing any previous observation.
        self._latest.update({f["env_idx"]: copy.deepcopy(f) for f in frames})

    def get_action(self, env_ids):
        self._ids(env_ids)
        if any(i not in self._latest for i in env_ids):
            raise ValueError("Current observation missing after configure/reset")
        return [
            action_frames_from_matrix(self.adapter.predict(self._latest[i]), self.interface, self.embodiment)
            for i in env_ids
        ]
