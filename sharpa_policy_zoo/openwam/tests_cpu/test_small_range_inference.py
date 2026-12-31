# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Verify inverse normalization on near-constant action channels without loading weights."""

import numpy as np
from types import SimpleNamespace

from sharpa_policy_protocol.frames import make_obs_frame
from sharpa_policy_protocol.spec import D01, MOBILE
from sharpa_policy_zoo.openwam import policy_model as module
from sharpa_policy_zoo.openwam.contract import MIXED_ACTION_MODE
from sharpa_policy_zoo.openwam.data import joint_tensor


def test_v3_small_range_uses_the_training_epsilon_for_inverse(monkeypatch):
    low, high = np.zeros(69, np.float32), np.full(69, 2e-7, np.float32)
    target = np.full(69, 1e-7, np.float32)
    normalized = joint_tensor(target, (low, high), "mobile", 3).numpy()
    policy = module.D01InferencePolicy.__new__(module.D01InferencePolicy)
    policy.interface = MOBILE
    policy.tactile_inputs = ("force",)
    policy.ranges = {"state": (low, high), "action": (low, high), "version": 3, "action_mode": MIXED_ACTION_MODE}
    policy.spec = {
        "track": "mobile",
        "cameras": list(MOBILE.camera_keys),
        "image_height": 384,
        "image_width": 320,
        "denoise_steps": 10,
        "action_horizon": 32,
        "video_stride": 4,
        "action_mode": MIXED_ACTION_MODE,
    }
    policy._prompt_cache = {}
    policy.model = SimpleNamespace(
        action_backbone=SimpleNamespace(shift_action=1),
        video_backbone=SimpleNamespace(shift_video=1),
        video_scheduler=object(),
        action_scheduler=object(),
        generate=lambda **kwargs: {"actions": np.tile(normalized, (32, 1))},
    )
    monkeypatch.setattr(module, "make_schedule", lambda *args, **kwargs: object())
    images = {c.key: np.zeros((c.height, c.width, 3), np.uint8) for c in D01.cameras}
    frame = make_obs_frame(0, "push chair", images, MOBILE.split(np.zeros(69, np.float32), D01))
    result = policy.predict(frame)
    np.testing.assert_allclose(result, np.tile(target, (32, 1)), atol=1e-9, rtol=0)
