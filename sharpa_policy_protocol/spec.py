# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Embodiment and interface specifications shared by the benchmark environment and policy servers.

Joint names and their order are defined here once. Training data readers, environment adapters and
policy models all derive vector layouts from these specifications.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass

SCHEMA_VERSION = "sharpa.v1"

LEFT_ARM = "left_arm_joint_state"
RIGHT_ARM = "right_arm_joint_state"
LEFT_HAND = "left_ee_joint_state"
RIGHT_HAND = "right_ee_joint_state"
TORSO = "torso_joint_state"
BASE = "base_velocity"

CAM_HEAD = "cam_head"
CAM_HEAD_RIGHT = "cam_head_right"
CAM_LEFT_WRIST = "cam_left_wrist"
CAM_RIGHT_WRIST = "cam_right_wrist"

TACTILE_FINGERS = ("thumb", "index", "middle", "ring", "little")
TACTILE_CHANNELS = ("force_x", "force_y", "force_z", "torque_x", "torque_y", "torque_z")


@dataclass(frozen=True)
class PartSpec:
    """One group of joints, or the base velocity, exchanged under a single frame key."""

    key: str
    """Frame key used for both the state and the action of this part."""

    joint_names: tuple[str, ...]
    """Simulator joint names, or component names for the base, in the order they appear in the vector."""

    velocity: bool = False
    """True when state and action are velocities (measured and commanded) rather than positions. Velocity
    actions have no state to be relative to, so policies that predict actions relative to the state keep
    these dimensions absolute."""

    @property
    def dim(self) -> int:
        return len(self.joint_names)


@dataclass(frozen=True)
class CameraSpec:
    """One RGB camera stream exchanged under a frame vision key."""

    key: str
    height: int
    width: int


@dataclass(frozen=True)
class TactileSpec:
    """One fingertip force/torque sensor exchanged under a frame tactile key."""

    key: str
    channels: tuple[str, ...] = TACTILE_CHANNELS
    """Force (N) and torque (N·m) in the sensor frame, in vector order."""

    @property
    def dim(self) -> int:
        return len(self.channels)


@dataclass(frozen=True)
class EmbodimentSpec:
    """Robot parts, cameras, tactile sensors and control rate exposed to policies."""

    name: str
    parts: tuple[PartSpec, ...]
    cameras: tuple[CameraSpec, ...]
    control_hz: float
    tactile: tuple[TactileSpec, ...] = ()

    def tactile_sensor(self, key: str) -> TactileSpec:
        """Return the tactile sensor exchanged under ``key``."""
        for sensor in self.tactile:
            if sensor.key == key:
                return sensor
        raise KeyError(f"{self.name} has no tactile sensor {key!r}")

    def part(self, key: str) -> PartSpec:
        """Return the part exchanged under ``key``."""
        for part in self.parts:
            if part.key == key:
                return part
        raise KeyError(f"{self.name} has no part {key!r}")

    def camera(self, key: str) -> CameraSpec:
        """Return the camera exchanged under ``key``."""
        for camera in self.cameras:
            if camera.key == key:
                return camera
        raise KeyError(f"{self.name} has no camera {key!r}")


@dataclass(frozen=True)
class InterfaceSpec:
    """Keys exchanged for one benchmark track, in vector order."""

    track: str
    part_keys: tuple[str, ...]
    """Joint groups used for both state and action, concatenated in this order."""

    camera_keys: tuple[str, ...]

    tactile_keys: tuple[str, ...] = ()
    """Tactile sensors observed by this track, concatenated in this order after the joint state."""

    def dim(self, embodiment: EmbodimentSpec) -> int:
        """Return the length of the concatenated state or action vector."""
        return sum(embodiment.part(key).dim for key in self.part_keys)

    def position_mask(self, embodiment: EmbodimentSpec) -> np.ndarray:
        """Return a boolean mask over the state/action vector that is True for position dimensions.

        Policies that predict actions relative to the current state apply it to these dimensions only.
        """
        masks = [np.full(embodiment.part(key).dim, not embodiment.part(key).velocity) for key in self.part_keys]
        return np.concatenate(masks)

    def tactile_dim(self, embodiment: EmbodimentSpec) -> int:
        """Return the length of the concatenated tactile vector; zero when the track has no tactile input."""
        return sum(embodiment.tactile_sensor(key).dim for key in self.tactile_keys)

    def concat_tactile(self, sensors: dict[str, np.ndarray], embodiment: EmbodimentSpec) -> np.ndarray:
        """Concatenate per-sensor arrays along their last axis in track order."""
        arrays = []
        for key in self.tactile_keys:
            value = np.asarray(sensors[key], dtype=np.float32)
            assert value.shape[-1] == embodiment.tactile_sensor(key).dim, f"{key} has shape {value.shape}"
            arrays.append(value)
        return np.concatenate(arrays, axis=-1)

    def split_tactile(self, vector: np.ndarray, embodiment: EmbodimentSpec) -> dict[str, np.ndarray]:
        """Split a concatenated tactile vector into per-sensor arrays; the inverse of ``concat_tactile``."""
        vector = np.asarray(vector, dtype=np.float32)
        assert vector.shape[-1] == self.tactile_dim(embodiment), f"Unexpected tactile shape {vector.shape}"
        sensors = {}
        start = 0
        for key in self.tactile_keys:
            end = start + embodiment.tactile_sensor(key).dim
            sensors[key] = vector[..., start:end]
            start = end
        return sensors

    def concat(self, parts: dict[str, np.ndarray], embodiment: EmbodimentSpec) -> np.ndarray:
        """Concatenate per-part arrays along their last axis in track order.

        Args:
            parts: Arrays keyed by part key; each has the part's dimension as its last axis.
            embodiment: Embodiment that defines each part's dimension.

        Returns:
            Float32 array whose last axis has length ``dim(embodiment)``.
        """
        arrays = []
        for key in self.part_keys:
            value = np.asarray(parts[key], dtype=np.float32)
            assert value.shape[-1] == embodiment.part(key).dim, f"{key} has shape {value.shape}"
            arrays.append(value)
        return np.concatenate(arrays, axis=-1)

    def split(self, vector: np.ndarray, embodiment: EmbodimentSpec) -> dict[str, np.ndarray]:
        """Split a concatenated vector into per-part arrays; the inverse of ``concat``."""
        vector = np.asarray(vector, dtype=np.float32)
        assert vector.shape[-1] == self.dim(
            embodiment
        ), f"Expected last axis {self.dim(embodiment)}, got {vector.shape}"
        parts = {}
        start = 0
        for key in self.part_keys:
            end = start + embodiment.part(key).dim
            parts[key] = vector[..., start:end]
            start = end
        return parts


HAND_JOINT_SUFFIXES = (
    "thumb_CMC_FE",
    "thumb_CMC_AA",
    "thumb_MCP_FE",
    "thumb_MCP_AA",
    "thumb_IP",
    "index_MCP_FE",
    "index_MCP_AA",
    "index_PIP",
    "index_DIP",
    "middle_MCP_FE",
    "middle_MCP_AA",
    "middle_PIP",
    "middle_DIP",
    "ring_MCP_FE",
    "ring_MCP_AA",
    "ring_PIP",
    "ring_DIP",
    "pinky_CMC",
    "pinky_MCP_FE",
    "pinky_MCP_AA",
    "pinky_PIP",
    "pinky_DIP",
)

D01 = EmbodimentSpec(
    name="sharpa_d01",
    parts=(
        PartSpec(LEFT_ARM, tuple(f"left_arm_joint_{i}" for i in range(1, 8))),
        PartSpec(LEFT_HAND, tuple(f"left_{suffix}" for suffix in HAND_JOINT_SUFFIXES)),
        PartSpec(RIGHT_ARM, tuple(f"right_arm_joint_{i}" for i in range(1, 8))),
        PartSpec(RIGHT_HAND, tuple(f"right_{suffix}" for suffix in HAND_JOINT_SUFFIXES)),
        PartSpec(
            TORSO,
            tuple(f"lower_body_joint_{i}" for i in range(1, 6)) + tuple(f"neck_joint_{i}" for i in range(1, 4)),
        ),
        # Base velocity [vx, vy, wz] in the base frame (m/s, m/s, rad/s): measured in the state, commanded in
        # the action.
        PartSpec(BASE, ("base_vx", "base_vy", "base_wz"), velocity=True),
    ),
    # The head camera is the left eye of the stereo pair. Images have the size of the demonstrations.
    cameras=(
        CameraSpec(CAM_HEAD, height=480, width=640),
        CameraSpec(CAM_HEAD_RIGHT, height=480, width=640),
        CameraSpec(CAM_LEFT_WRIST, height=480, width=480),
        CameraSpec(CAM_RIGHT_WRIST, height=480, width=480),
    ),
    control_hz=30.0,
    tactile=tuple(TactileSpec(f"{side}_{finger}") for side in ("left", "right") for finger in TACTILE_FINGERS),
)

TACTILE_INPUTS = ("force", "deform3", "gray")
"""Fingertip inputs on the tactile tracks: 6-D force and torque, the 3-channel deform map and the grayscale depth
image. Each policy declares the inputs it reads in the handshake, and the environment sends exactly those."""

CORE = InterfaceSpec(
    track="core",
    part_keys=(LEFT_ARM, LEFT_HAND, RIGHT_ARM, RIGHT_HAND, TORSO),
    camera_keys=(CAM_HEAD, CAM_LEFT_WRIST, CAM_RIGHT_WRIST),
)

MOBILE = InterfaceSpec(
    track="mobile",
    part_keys=CORE.part_keys + (BASE,),
    camera_keys=CORE.camera_keys,
)

MOBILE_TACTILE = InterfaceSpec(
    track="mobile_tactile",
    part_keys=MOBILE.part_keys,
    camera_keys=CORE.camera_keys,
    tactile_keys=tuple(sensor.key for sensor in D01.tactile),
)

MOBILE_STEREO = InterfaceSpec(
    track="mobile_stereo",
    part_keys=MOBILE.part_keys,
    camera_keys=(*MOBILE.camera_keys, CAM_HEAD_RIGHT),
)

MOBILE_STEREO_TACTILE = InterfaceSpec(
    track="mobile_stereo_tactile",
    part_keys=MOBILE_STEREO.part_keys,
    camera_keys=MOBILE_STEREO.camera_keys,
    tactile_keys=MOBILE_TACTILE.tactile_keys,
)

EMBODIMENTS = {D01.name: D01}
TRACKS = {track.track: track for track in (CORE, MOBILE, MOBILE_TACTILE, MOBILE_STEREO, MOBILE_STEREO_TACTILE)}


def interface_for_track(track: str) -> InterfaceSpec:
    """Return the interface of a benchmark track."""
    assert track in TRACKS, f"Track {track!r} is not implemented; available: {sorted(TRACKS)}"
    return TRACKS[track]
