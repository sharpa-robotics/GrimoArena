# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""D01 vector semantics for InternW0-delta: 80-wide slot layout, action representation and clip geometry.

Everything that data preparation, training, export and serving must agree on is defined here once.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass

from sharpa_policy_protocol.spec import (
    BASE,
    CORE,
    D01,
    LEFT_ARM,
    LEFT_HAND,
    MOBILE,
    RIGHT_ARM,
    RIGHT_HAND,
    TORSO,
    InterfaceSpec,
)

UPSTREAM_REPO = "https://github.com/Sage-PhysicalAI/InternW0-Delta.git"
UPSTREAM_COMMIT = "813b1d2"
"""Pinned upstream revision."""

CANONICAL_DIM = 80
"""Width of the upstream canonical action/state slots (configs/pretrain/projections/robot.yaml)."""

# Upstream canonical slots, half-open [start, end), copied from configs/pretrain/projections/robot.yaml.
CANONICAL_SLOTS = {
    "left.joint": (0, 7),
    "left.ee": (7, 16),
    "left.gripper": (16, 17),
    "left.hand": (17, 29),
    "body.torso": (29, 34),
    "reserved.left": (34, 39),
    "body.lift": (39, 40),
    "right.joint": (40, 47),
    "right.ee": (47, 56),
    "right.gripper": (56, 57),
    "right.hand": (57, 69),
    "reserved.right": (69, 74),
    "body.head": (74, 77),
    "body.base": (77, 80),
}

# D01 part -> (offset inside the part, width, canonical target start). Each hand's 22 joints fill the contiguous
# ee + gripper + hand slots (9 + 1 + 12), because the native hand slot holds only 12 channels; the 5 lower-body
# joints use the torso slot, the 3 neck joints the head slot and the base velocity the base slot.
_SLOT_PLAN = (
    (LEFT_ARM, 0, 7, 0),
    (LEFT_HAND, 0, 22, 7),
    (RIGHT_ARM, 0, 7, 40),
    (RIGHT_HAND, 0, 22, 47),
    (TORSO, 0, 5, 29),  # lower_body_joint_1..5
    (TORSO, 5, 3, 74),  # neck_joint_1..3
    (BASE, 0, 3, 77),  # base vx, vy, wz
)

MIXED_ACTION_MODE = "arm_hand_delta_torso_base_absolute"
"""Arm/hand targets relative to the measured state at the observation row; torso, neck and base absolute."""

ACTION_MODES = ("absolute", MIXED_ACTION_MODE)

CONTRACT_VERSION = 1


def policy_interface(track: str) -> InterfaceSpec:
    if track not in ("core", "mobile"):
        raise ValueError(f"InternW0-delta supports core/mobile, got {track!r}")
    return CORE if track == "core" else MOBILE


def vector_names(track: str) -> list[str]:
    interface = policy_interface(track)
    return [name for key in interface.part_keys for name in D01.part(key).joint_names]


def vector_units(track: str) -> list[str]:
    interface = policy_interface(track)
    units = []
    for key in interface.part_keys:
        part = D01.part(key)
        if part.velocity:
            units += ["m/s", "m/s", "rad/s"]
        else:
            units += ["rad"] * part.dim
    return units


def slot_slices(track: str) -> list[dict[str, list[int]]]:
    """Return upstream ConcatLeftAlign ``source_slice``/``target_slice`` entries for the track's vector."""
    interface = policy_interface(track)
    offsets = {}
    start = 0
    for key in interface.part_keys:
        offsets[key] = start
        start += D01.part(key).dim
    entries = []
    for key, inner, width, target in _SLOT_PLAN:
        if key not in offsets:
            continue
        source = offsets[key] + inner
        entries.append({"source_slice": [source, source + width], "target_slice": [target, target + width]})
    assert sum(e["source_slice"][1] - e["source_slice"][0] for e in entries) == interface.dim(D01)
    return entries


def slot_index(track: str) -> np.ndarray:
    """Canonical slot of every D01 vector element, in protocol order."""
    index = np.full(policy_interface(track).dim(D01), -1, dtype=np.int64)
    for entry in slot_slices(track):
        s0, s1 = entry["source_slice"]
        t0, _ = entry["target_slice"]
        index[s0:s1] = np.arange(t0, t0 + s1 - s0)
    assert (index >= 0).all() and len(set(index.tolist())) == len(index)
    return index


def to_canonical(vector: np.ndarray, track: str) -> tuple[np.ndarray, np.ndarray]:
    """Scatter D01 vectors ``(..., dim)`` into 80 slots; returns values and the per-slot padding mask."""
    vector = np.asarray(vector, dtype=np.float32)
    index = slot_index(track)
    assert vector.shape[-1] == len(index), f"Expected {len(index)} D01 values, got {vector.shape}"
    out = np.zeros(vector.shape[:-1] + (CANONICAL_DIM,), dtype=np.float32)
    out[..., index] = vector
    is_pad = np.ones(CANONICAL_DIM, dtype=bool)
    is_pad[index] = False
    return out, is_pad


def from_canonical(slots: np.ndarray, track: str) -> np.ndarray:
    """Gather D01 vectors from 80-slot arrays; the inverse of ``to_canonical``."""
    slots = np.asarray(slots, dtype=np.float32)
    assert slots.shape[-1] == CANONICAL_DIM
    return slots[..., slot_index(track)].copy()


def action_delta_mask(track: str) -> np.ndarray:
    """True on arm and hand joints (58 values); torso/neck and base velocity stay absolute."""
    interface = policy_interface(track)
    return np.array([
        key in (LEFT_ARM, LEFT_HAND, RIGHT_ARM, RIGHT_HAND)
        for key in interface.part_keys
        for _ in D01.part(key).joint_names
    ])


def encode_actions(targets: np.ndarray, anchor: np.ndarray, track: str, action_mode: str) -> np.ndarray:
    """Express a whole chunk relative to ONE measured state (the observation row); never cumulative."""
    assert action_mode in ACTION_MODES, f"Unsupported action representation {action_mode}"
    result = np.asarray(targets, dtype=np.float32).copy()
    assert result.shape[-1] == policy_interface(track).dim(D01)
    if action_mode == MIXED_ACTION_MODE:
        mask = action_delta_mask(track)
        result[..., mask] -= np.asarray(anchor, dtype=np.float32)[..., mask]
    return result


def decode_actions(targets: np.ndarray, anchor: np.ndarray, track: str, action_mode: str) -> np.ndarray:
    """Restore absolute protocol commands; the inverse of ``encode_actions``."""
    assert action_mode in ACTION_MODES, f"Unsupported action representation {action_mode}"
    result = np.asarray(targets, dtype=np.float32).copy()
    if action_mode == MIXED_ACTION_MODE:
        mask = action_delta_mask(track)
        result[..., mask] += np.asarray(anchor, dtype=np.float32)[..., mask]
    return result


@dataclass(frozen=True)
class ClipGeometry:
    """Temporal window and canvas, in D01 control steps (30 Hz) and pixels.

    The step counts are upstream RoboDojo's (configs/data/robodojo.yaml): 33 state rows, 32 actions, one video
    frame every 4 actions (9 frames), episode-start anchor plus the frame 32 steps earlier as memory, and a
    32-step chunk of which 10 are executed. Upstream runs these counts at 25 Hz; at D01's 30 Hz the same counts
    span 32/30 = 1.067 s of action, a video frame rate of 7.5 Hz and a memory look-back of 1.067 s.
    """

    num_frames: int = 33
    action_video_freq_ratio: int = 4
    memory_video_anchor_size: int = 1
    memory_recent_frame_offset: int = 32
    execute_steps: int = 10
    canvas_height: int = 384
    canvas_width: int = 256
    processor_height: int = 240
    processor_width: int = 320
    control_hz: float = 30.0

    def __post_init__(self):
        assert (self.num_frames - 1) % self.action_video_freq_ratio == 0
        assert ((self.num_frames - 1) // self.action_video_freq_ratio) % 4 == 0, "Wan needs 4n+1 video frames"
        assert 1 <= self.execute_steps <= self.action_horizon
        assert self.canvas_height % 32 == 0 and self.canvas_width % 32 == 0
        assert self.control_hz == D01.control_hz

    @property
    def action_horizon(self) -> int:
        return self.num_frames - 1

    @property
    def video_frames(self) -> int:
        return (self.num_frames - 1) // self.action_video_freq_ratio + 1

    @property
    def head_tile(self) -> tuple[int, int]:
        """Height and width of the head view on the canvas (upstream 'robotwin' packing: top two thirds)."""
        return (self.canvas_height * 2) // 3, self.canvas_width

    @property
    def wrist_tile(self) -> tuple[int, int]:
        top, _ = self.head_tile
        return self.canvas_height - top, self.canvas_width // 2


GEOMETRY = ClipGeometry()
