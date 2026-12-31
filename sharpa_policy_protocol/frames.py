# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Observation and action frames exchanged between the benchmark environment and policy servers.

An ObsFrame is a plain dict::

    {"schema_version": "sharpa.v1", "env_idx": 0, "instruction": "...",
     "vision": {"cam_head": {"color": (H, W, 3) uint8 RGB}, ...},
     "state": {"left_arm_joint_state": (7,) float32, ...},
     "tactile": {"right_thumb": (6,) float32, ...},
     "tactile_deform3": {"right_thumb": (60, 60, 3) uint8, ...},
     "tactile_image": {"right_thumb": (60, 60) uint8, ...}}

On tactile tracks a frame carries the fingertip inputs the policy declared in the handshake (``TACTILE_INPUTS``):
``tactile`` (``force``), the 6-D force and torque; ``tactile_deform3`` (``deform3``), the losslessly transmitted TacMap
XYZ bytes; and ``tactile_image`` (``gray``), the TacMap grayscale depth image (the recordings'
``physics/tactile/image``). The two maps need fingertip deformation enabled in the environment. On the ``mobile``
tracks ``state`` also holds ``"base_velocity": (3,)``, the measured base-frame ``[vx, vy, wz]`` in m/s, m/s and
rad/s.

An ActionFrame is a plain dict of absolute joint targets keyed by part, for example
``{"left_arm_joint_state": (7,) float32, ...}``; on the ``mobile`` track it also holds the commanded
``"base_velocity"``. A policy returns a list of ActionFrames per environment.
"""

from __future__ import annotations

import numpy as np

from sharpa_policy_protocol.spec import SCHEMA_VERSION, TACTILE_INPUTS, EmbodimentSpec, InterfaceSpec

TACTILE_DEFORM3_SHAPE = (60, 60, 3)
TACTILE_IMAGE_SHAPE = (60, 60)

TACTILE_FRAME_KEYS = {"force": "tactile", "deform3": "tactile_deform3", "gray": "tactile_image"}
"""ObsFrame key of each fingertip input in ``TACTILE_INPUTS``."""


def make_obs_frame(
    env_idx: int,
    instruction: str,
    images: dict[str, np.ndarray],
    state: dict[str, np.ndarray],
    tactile: dict[str, np.ndarray] | None = None,
    tactile_deform3: dict[str, np.ndarray] | None = None,
    tactile_image: dict[str, np.ndarray] | None = None,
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
    if tactile_deform3 is not None:
        frame["tactile_deform3"] = tactile_deform3
    if tactile_image is not None:
        frame["tactile_image"] = tactile_image
    return frame


def validate_obs_frame(
    frame: dict, interface: InterfaceSpec, embodiment: EmbodimentSpec, tactile_inputs: tuple[str, ...] = ("force",)
) -> None:
    """Assert that an ObsFrame carries every key of the track with the embodiment's shapes.

    On tactile tracks the frame must carry each fingertip input in ``tactile_inputs``, the policy's declared inputs.
    """
    assert frame.get("schema_version") == SCHEMA_VERSION, f"Unsupported schema {frame.get('schema_version')!r}"
    assert isinstance(frame.get("env_idx"), int), "ObsFrame requires an integer env_idx"
    assert set(tactile_inputs) <= set(TACTILE_INPUTS), f"Unknown tactile inputs {tactile_inputs}"
    tactile_keys = {TACTILE_FRAME_KEYS[name] for name in tactile_inputs} if interface.tactile_keys else set()
    assert tactile_keys or not interface.tactile_keys, f"Track {interface.track!r} needs at least one tactile input"
    for key in tactile_keys:
        assert key in frame, f"ObsFrame lacks {key}, a declared tactile input"
    for key in interface.camera_keys:
        camera = embodiment.camera(key)
        color = frame["vision"][key]["color"]
        assert color.dtype == np.uint8 and color.shape == (
            camera.height,
            camera.width,
            3,
        ), f"{key} must be ({camera.height}, {camera.width}, 3) uint8, got {color.shape} {color.dtype}"
    if interface.track in ("mobile_stereo", "mobile_stereo_tactile"):
        expected = {"schema_version", "env_idx", "instruction", "vision", "state", "stereo_calibration"}
        assert set(frame) == expected | tactile_keys
        assert set(frame["vision"]) == set(interface.camera_keys) and set(frame["state"]) == set(interface.part_keys)
        assert all(set(camera) == {"color"} for camera in frame["vision"].values())
        shapes = {
            "K_left": (3, 3),
            "D_left": (5,),
            "K_right": (3, 3),
            "D_right": (5,),
            "R_right_left": (3, 3),
            "t_right_left_m": (3,),
        }
        calib = frame["stereo_calibration"]
        assert set(calib) == set(shapes)
        for key, shape in shapes.items():
            assert calib[key].shape == shape and np.isfinite(calib[key]).all(), f"Invalid calibration {key}"
    for key in interface.part_keys:
        value = frame["state"][key]
        assert value.shape == (embodiment.part(key).dim,), f"{key} has shape {value.shape}"
        assert np.isfinite(value).all(), f"{key} contains non-finite values"
    if "tactile" in frame:
        assert set(frame["tactile"]) == set(interface.tactile_keys), "tactile must contain exactly the track's sensors"
    for key in interface.tactile_keys if "tactile" in frame else ():
        value = frame["tactile"][key]
        assert value.shape == (embodiment.tactile_sensor(key).dim,), f"tactile {key} has shape {value.shape}"
        assert np.isfinite(value).all(), f"tactile {key} contains non-finite values"
    if "tactile_deform3" in frame:
        maps = frame["tactile_deform3"]
        sensors = set(interface.tactile_keys)
        assert sensors and maps.keys() == sensors, "tactile_deform3 must contain exactly the track's tactile sensors"
        for key, image in maps.items():
            assert (
                image.dtype == np.uint8 and image.shape == TACTILE_DEFORM3_SHAPE
            ), f"tactile_deform3 {key} must be {TACTILE_DEFORM3_SHAPE} uint8, got {image.shape} {image.dtype}"
    if "tactile_image" in frame:
        maps = frame["tactile_image"]
        sensors = set(interface.tactile_keys)
        assert sensors and maps.keys() == sensors, "tactile_image must contain exactly the track's tactile sensors"
        for key, image in maps.items():
            assert (
                image.dtype == np.uint8 and image.shape == TACTILE_IMAGE_SHAPE
            ), f"tactile_image {key} must be {TACTILE_IMAGE_SHAPE} uint8, got {image.shape} {image.dtype}"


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
