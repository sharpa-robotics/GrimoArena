# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Observation and action frames exchanged between the benchmark environment and policy servers.

An ObsFrame is a plain dict::

    {"schema_version": "sharpa.v1", "env_idx": 0, "instruction": "...",
     "vision": {"cam_head": {"color": (H, W, 3) uint8 RGB}, ...},
     "state": {"left_arm_joint_state": (7,) float32, ...},
     "tactile": {"right_thumb": (6,) float32, ...}}

``tactile`` is present only on tracks with tactile sensors. On the ``mobile`` track ``state`` also holds
``"base_velocity": (3,)``, the measured base-frame ``[vx, vy, wz]`` in m/s, m/s and rad/s.

An ActionFrame is a plain dict of absolute joint targets keyed by part, for example
``{"left_arm_joint_state": (7,) float32, ...}``; on the ``mobile`` track it also holds the commanded
``"base_velocity"``. A policy returns a list of ActionFrames per environment.
"""

from __future__ import annotations

import numpy as np

from sharpa_policy_protocol.spec import SCHEMA_VERSION, EmbodimentSpec, InterfaceSpec


def make_obs_frame(
    env_idx: int,
    instruction: str,
    images: dict[str, np.ndarray],
    state: dict[str, np.ndarray],
    tactile: dict[str, np.ndarray] | None = None,
) -> dict:
    """Build an ObsFrame from images, joint positions and optional tactile readings keyed by camera, part and sensor."""
    frame = {
        "schema_version": SCHEMA_VERSION,
        "env_idx": int(env_idx),
        "instruction": instruction,
        "vision": {key: {"color": np.asarray(image, dtype=np.uint8)} for key, image in images.items()},
        "state": {key: np.asarray(value, dtype=np.float32) for key, value in state.items()},
    }
    if tactile is not None:
        frame["tactile"] = {key: np.asarray(value, dtype=np.float32) for key, value in tactile.items()}
    return frame


def validate_obs_frame(frame: dict, interface: InterfaceSpec, embodiment: EmbodimentSpec) -> None:
    """Assert that an ObsFrame carries every key of the track with the embodiment's shapes."""
    assert frame.get("schema_version") == SCHEMA_VERSION, f"Unsupported schema {frame.get('schema_version')!r}"
    assert isinstance(frame.get("env_idx"), int), "ObsFrame requires an integer env_idx"
    for key in interface.camera_keys:
        camera = embodiment.camera(key)
        color = frame["vision"][key]["color"]
        assert color.dtype == np.uint8 and color.shape == (
            camera.height,
            camera.width,
            3,
        ), f"{key} must be ({camera.height}, {camera.width}, 3) uint8, got {color.shape} {color.dtype}"
    for key in interface.part_keys:
        value = frame["state"][key]
        assert value.shape == (embodiment.part(key).dim,), f"{key} has shape {value.shape}"
        assert np.isfinite(value).all(), f"{key} contains non-finite values"
    for key in interface.tactile_keys:
        value = frame["tactile"][key]
        assert value.shape == (embodiment.tactile_sensor(key).dim,), f"tactile {key} has shape {value.shape}"
        assert np.isfinite(value).all(), f"tactile {key} contains non-finite values"


def obs_state_vector(frame: dict, interface: InterfaceSpec, embodiment: EmbodimentSpec) -> np.ndarray:
    """Return the frame's joint state concatenated in track order."""
    return interface.concat(frame["state"], embodiment)


def obs_tactile_vector(frame: dict, interface: InterfaceSpec, embodiment: EmbodimentSpec) -> np.ndarray:
    """Return the frame's tactile readings concatenated in track order."""
    return interface.concat_tactile(frame["tactile"], embodiment)


def action_frames_from_matrix(
    actions: np.ndarray, interface: InterfaceSpec, embodiment: EmbodimentSpec
) -> list[dict[str, np.ndarray]]:
    """Convert an (H, dim) chunk of concatenated joint targets into H ActionFrames."""
    actions = np.asarray(actions, dtype=np.float32)
    assert actions.ndim == 2, f"Expected an (H, dim) chunk, got {actions.shape}"
    parts = interface.split(actions, embodiment)
    return [{key: parts[key][step] for key in interface.part_keys} for step in range(actions.shape[0])]


def action_matrix_from_frames(frames: list[dict], interface: InterfaceSpec, embodiment: EmbodimentSpec) -> np.ndarray:
    """Concatenate H ActionFrames into an (H, dim) chunk, asserting shapes and finiteness."""
    assert frames, "An action chunk must contain at least one ActionFrame"
    rows = []
    for frame in frames:
        row = interface.concat(frame, embodiment)
        assert row.shape == (interface.dim(embodiment),), f"ActionFrame has shape {row.shape}"
        assert np.isfinite(row).all(), "ActionFrame contains non-finite values"
        rows.append(row)
    return np.stack(rows)
