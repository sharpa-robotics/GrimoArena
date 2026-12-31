# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Pinned D01 contract, exported from the benchmark's EmbodimentSpec."""

import numpy as np

from sharpa_policy_protocol.spec import BASE, CORE, D01
from sharpa_policy_protocol.spec import SCHEMA_VERSION as PUBLIC_SCHEMA_VERSION

# Derive every joint/camera dimension from the public protocol loaded by Arena.
PARTS = tuple({"key": key, "joint_names": list(D01.part(key).joint_names)} for key in CORE.part_keys)
# The three track cameras in their trained order (head, left wrist, right wrist); D01.cameras also lists the right
# head eye of the stereo tracks.
CAMERAS = tuple(
    {"key": key, "height": D01.camera(key).height, "width": D01.camera(key).width} for key in CORE.camera_keys
)
SCHEMA = {
    "parts": PARTS,
    "cameras": CAMERAS,
    "base": {"key": BASE, "joint_names": list(D01.part(BASE).joint_names), "velocity": True},
    "control_hz": D01.control_hz,
    "schema_version": PUBLIC_SCHEMA_VERSION,
}
DIM = sum(len(part["joint_names"]) for part in PARTS)
TRACKS = ("core", "mobile")
CONTROL_HZ = float(SCHEMA["control_hz"])
SCHEMA_VERSION = SCHEMA["schema_version"]
DEFAULT_PROMPT = "A video recorded from a robot's point of view executing the following instruction: {task}"


def parts_for_track(track="core"):
    if track not in TRACKS:
        raise ValueError(f"Unsupported track {track!r}; tactile is not implemented")
    return PARTS + ((SCHEMA["base"],) if track == "mobile" else ())


def dim_for_track(track="core"):
    return sum(len(part["joint_names"]) for part in parts_for_track(track))


def action_mode(track="core"):
    parts_for_track(track)
    return "arm_hand_delta_torso_base_absolute" if track == "mobile" else "arm_hand_delta_torso_absolute"


def state_vector(parts, track="core"):
    values = []
    for part in parts_for_track(track):
        if part["key"] not in parts:
            raise ValueError(f"Missing state part {part['key']} for track={track}")
        value = np.asarray(parts[part["key"]], dtype=np.float32)
        if value.shape != (len(part["joint_names"]),) or not np.isfinite(value).all():
            raise ValueError(f"Invalid {part['key']} joint vector: {value.shape}")
        values.append(value)
    return np.concatenate(values)


def action_frames(matrix, track="core"):
    dim = dim_for_track(track)
    matrix = np.asarray(matrix, dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[1] != dim or not np.isfinite(matrix).all():
        raise ValueError(f"Expected finite H x {dim} actions, got {matrix.shape}")
    result = [{} for _ in matrix]
    offset = 0
    for part in parts_for_track(track):
        end = offset + len(part["joint_names"])
        for row, frame in zip(matrix, result):
            frame[part["key"]] = row[offset:end].copy()
        offset = end
    return result


def delta_mask(track="core"):
    # Arm and finger targets are relative to the same current measured state.
    return np.array([
        p["key"] != "torso_joint_state" and not p.get("velocity", False)
        for p in parts_for_track(track)
        for _ in p["joint_names"]
    ])


def encode_actions(absolute, anchor, track="core"):
    dim = dim_for_track(track)
    result = np.asarray(absolute, dtype=np.float32).copy()
    anchor = np.asarray(anchor, dtype=np.float32)
    if result.ndim != 2 or result.shape[1] != dim or anchor.shape != (dim,):
        raise ValueError("Invalid action or anchor dimensions")
    if not np.isfinite(result).all() or not np.isfinite(anchor).all():
        raise ValueError("Non-finite action or anchor")
    result[:, delta_mask(track)] -= anchor[delta_mask(track)]
    return result


def decode_actions(encoded, anchor, track="core"):
    dim = dim_for_track(track)
    result = np.asarray(encoded, dtype=np.float32).copy()
    if result.ndim != 2 or result.shape[1] != dim:
        raise ValueError("Invalid encoded action dimensions")
    anchor = np.asarray(anchor, dtype=np.float32)
    if anchor.shape != (dim,) or not np.isfinite(anchor).all() or not np.isfinite(result).all():
        raise ValueError("Non-finite actions or invalid anchor")
    result[:, delta_mask(track)] += anchor[delta_mask(track)]
    return result
