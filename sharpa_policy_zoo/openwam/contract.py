# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""D01 core/mobile vector semantics shared by data, export and inference."""

import numpy as np

from sharpa_policy_protocol.spec import CORE, D01, MOBILE, TORSO

UPSTREAM_COMMIT = "1dcaeea76501f2431286b511284a671778645996"


def policy_interface(track):
    if track not in ("core", "mobile"):
        raise ValueError(f"OpenWAM supports core/mobile, got {track!r}")
    return CORE if track == "core" else MOBILE


def vector_names(track="core"):
    return [name for part in policy_interface(track).part_keys for name in D01.part(part).joint_names]


def vector_units(track="core"):
    policy_interface(track)
    return "rad" if track == "core" else ["rad"] * CORE.dim(D01) + ["m/s", "m/s", "rad/s"]


def normalization_contract(track, version=3, action_mode=None):
    if version not in (1, 2, 3):
        raise ValueError(f"Unsupported normalization version: {version}")
    interface = policy_interface(track)
    action_mode = action_mode or (MIXED_ACTION_MODE if version == 3 else "absolute")
    if (version == 3) != (action_mode == MIXED_ACTION_MODE):
        raise ValueError("Normalization version and action representation differ")
    return dict(
        contract=f"sharpa-d01-{'joint66' if track == 'core' else 'mobile69'}-v{version}",
        track=track,
        units=vector_units(track),
        action_mode=action_mode,
        method="minmax",
        range=[-1, 1],
        clip_inputs=True,
        constant_encoding=0 if version == 1 else -1,
        **({"epsilon_floor": 1e-6} if version >= 2 else {}),
        joint_names=vector_names(track),
        action_dim=interface.dim(D01),
    )


def validate_bounds(stats, track="core"):
    version = int(stats.get("contract", "").rsplit("-v", 1)[-1])
    expected = normalization_contract(track, version)
    # Core statistics may omit action_dim; their 66 named axes define it.
    for key, value in expected.items():
        if key == "action_dim" and key not in stats and track == "core":
            continue
        if stats.get(key) != value:
            raise ValueError(f"Incompatible {track} normalization field {key!r}")
    bounds = {"version": version, "action_mode": expected["action_mode"]}
    for key in ("state", "action"):
        lo = np.asarray(stats[key]["minimum"], dtype=np.float32)
        hi = np.asarray(stats[key]["maximum"], dtype=np.float32)
        if (
            lo.shape != (expected["action_dim"],)
            or hi.shape != lo.shape
            or not np.isfinite([lo, hi]).all()
            or np.any(lo > hi)
        ):
            raise ValueError(f"Invalid {track} {key} bounds")
        bounds[key] = lo, hi
    return bounds


MIXED_ACTION_MODE = "arm_hand_delta_torso_base_absolute"
ACTION_MODES = ("absolute", MIXED_ACTION_MODE)


def action_delta_mask(track):
    interface = policy_interface(track)
    return np.array(
        [key != TORSO and not D01.part(key).velocity for key in interface.part_keys for _ in D01.part(key).joint_names]
    )


def encode_actions(targets, anchor, track, action_mode):
    """Encode a whole chunk relative to the same measured state; torso/base stay absolute."""
    assert action_mode in ACTION_MODES, f"Unsupported action representation {action_mode}"
    result = np.asarray(targets, np.float32).copy()
    assert result.shape[-1] == policy_interface(track).dim(D01)
    if action_mode != "absolute":
        result[..., action_delta_mask(track)] -= np.asarray(anchor)[..., action_delta_mask(track)]
    return result


def decode_actions(targets, anchor, track, action_mode):
    """Return absolute protocol commands for either action representation."""
    assert action_mode in ACTION_MODES, f"Unsupported action representation {action_mode}"
    result = np.asarray(targets, np.float32).copy()
    if action_mode != "absolute":
        result[..., action_delta_mask(track)] += np.asarray(anchor)[..., action_delta_mask(track)]
    return result
