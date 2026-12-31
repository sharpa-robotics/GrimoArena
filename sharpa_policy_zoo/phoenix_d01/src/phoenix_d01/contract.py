# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Versioned mobile69 semantics shared by preparation, training and serving."""

import numpy as np

from sharpa_policy_protocol.spec import CAM_HEAD, CAM_LEFT_WRIST, CAM_RIGHT_WRIST, D01, MOBILE, TORSO

CONTRACT = "phoenix-d01-mobile69-mixed-q01q99x5-padded80-v3mix"
"""v3mix: arm/hand targets relative to the current state, torso/base absolute; train q01/q99 of those labels
mapped to [-5, 5]; official Joint96 RGB resize/crop; inherited action IO.
"""
UPSTREAM_COMMIT = "ceaa5712419f5ff5d6f5baadac7192b24cc88fdd"
NATIVE_DIM = 69
MODEL_DIM = 80
HORIZON = 32
VIDEO_STRIDE = 4
CAMERA_LAYOUT = (CAM_HEAD, CAM_LEFT_WRIST, CAM_RIGHT_WRIST)
VIEW_NAMES = ("main", "left", "right")
PROMPT_TEMPLATE = "A video recorded from a robot's point of view executing the following instruction: {task}"
RGB_CONTRACT = "phoenix-d01-rgb-head480x360-robotwin240x320-short256-bicubic-center256-clamp-v1"
"""Head 640x480 -> 480x360 (PIL bilinear), every view -> 240x320 (official robotwin.yaml Resize), then the
official Joint96 resize of the smallest side to 256 (bicubic, antialias) and a 256x256 center crop."""
ACTION_MODE = "arm_hand_delta_torso_base_absolute"
WINDOW_POLICY = "real_frame_at_t4_tail_padded32"
"""One window per row ``t < rows - 4``: the first future video frame t+4 is a real frame.

Future actions and video frames past the episode end repeat the last row and are masked by
``action_is_pad`` / ``image_is_pad``. Rows are counted after the manifest ``end_rows`` cut.
"""


def window_count(rows):
    """Number of windows of an episode with ``rows`` rows (after its ``end_rows`` cut)."""
    return max(0, int(rows) - VIDEO_STRIDE)


def joint_names():
    return [name for key in MOBILE.part_keys for name in D01.part(key).joint_names]


def native_vector(values):
    values = np.asarray(values, dtype=np.float32)
    if values.ndim < 1 or values.shape[-1] != NATIVE_DIM or not np.isfinite(values).all():
        raise ValueError("Expected finite native mobile69 values")
    return values


def delta_mask():
    """Axes trained relative to the current state: arm and hand joint positions (58). Torso and base stay absolute."""
    return np.array(
        [key != TORSO and not D01.part(key).velocity for key in MOBILE.part_keys for _ in D01.part(key).joint_names],
        dtype=bool,
    )


def encode_actions(targets, anchor):
    """Return training labels: ``targets - anchor`` on arm/hand axes, absolute targets elsewhere."""
    result, anchor = native_vector(targets).copy(), native_vector(anchor)
    if anchor.shape != result.shape and anchor.shape != result.shape[:-2] + (NATIVE_DIM,):
        raise ValueError("Action anchor must be the current state or one state per window")
    if anchor.ndim == result.ndim - 1:
        anchor = np.expand_dims(anchor, -2)
    result[..., delta_mask()] -= anchor[..., delta_mask()]
    return result


def decode_actions(targets, anchor):
    """Return absolute native targets of one Hx69 label chunk and the current 69D state it was predicted from."""
    result = native_vector(targets).copy()
    anchor = native_vector(anchor)
    if anchor.shape != (NATIVE_DIM,) or result.ndim != 2:
        raise ValueError("Decode expects one Hx69 chunk and its current 69D state")
    result[:, delta_mask()] += anchor[delta_mask()]
    return result


def semantics():
    return dict(
        contract=CONTRACT,
        track="mobile",
        native_dim=NATIVE_DIM,
        model_dim=MODEL_DIM,
        action_mode=ACTION_MODE,
        wire_actions="absolute",
        action_anchor="same_current_state",
        joint_names=joint_names(),
        units=["rad"] * 66 + ["m/s", "m/s", "rad/s"],
        control_hz=30,
        prediction_horizon=HORIZON,
        window_policy=WINDOW_POLICY,
        action_offsets=list(range(1, 33)),
        video_offsets=list(range(0, 33, 4)),
        cameras=list(CAMERA_LAYOUT),
        view_names=list(VIEW_NAMES),
        rgb_contract=RGB_CONTRACT,
        normalization="per_axis_q01_q99_to_pm5_clamp5_unique_train_trajectories_valid_window_labels",
        augmentation="none",
        action_io="inherited_from_pretrain",
        upstream_commit=UPSTREAM_COMMIT,
    )
