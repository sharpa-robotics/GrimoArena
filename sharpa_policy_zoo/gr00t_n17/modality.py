# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""GR00T N1.7 modality layout of the D01 tracks: dataset keys, vector ranges and the registered ModalityConfig.

State keys are the benchmark part keys, followed by ``tactile`` on tactile tracks; action keys are the part
keys. Arm and hand actions are relative to the state of the same key, so a chunk holds joint deltas as for pi0;
torso actions are absolute joint targets. On mobile tracks the ``base_velocity`` state key holds the measured base
velocity and the action key of the same name the commanded one; the command is absolute, since GR00T looks up the
state of an action key only for relative actions and keeps state and action statistics apart.

Joints and the base velocity use GR00T's quantile normalization. Fingertip contact is rare, so most tactile
channels have equal 1st and 99th percentiles, which GR00T maps to zero. Tactile instead uses GR00T's mean/std
normalization with the statistics of the raw training values, and the values are clipped to ``TACTILE_CLIP_STD``
standard deviations before GR00T sees them, so the normalized tactile input matches pi0's.

GR00T stacks the views of a sample after an aspect-preserving resize, so every camera image is first padded with
centered black bars to the aspect of ``IMAGE_SIZE`` and resized to it; GR00T then resizes the shortest edge and
crops as configured in train.sh.
"""

from __future__ import annotations

import numpy as np

from sharpa_policy_protocol.spec import D01, TORSO, EmbodimentSpec, InterfaceSpec, interface_for_track

ACTION_HORIZON = 16
"""Predicted steps per chunk."""

EXEC_HORIZON = 8
"""Steps of each predicted chunk the server executes by default."""

IMAGE_SIZE = (240, 320)
"""(height, width) of every camera image in the training videos and at inference."""

TACTILE_KEY = "tactile"
LANGUAGE_KEY = "annotation.human.task_description"

TACTILE_CLIP_STD = 5.0
"""Raw tactile values are clipped to the training mean plus or minus this many standard deviations."""

TACTILE_NORM_FILE = "tactile_norm.json"
"""Raw tactile statistics, written to the dataset's ``meta`` directory and next to the run's checkpoints."""


def tactile_norm(tactile: np.ndarray) -> dict:
    """Return the per-channel ``mean`` and ``std`` of the raw training tactile rows ``(N, dim)``."""
    return {
        "clip_std": TACTILE_CLIP_STD,
        "mean": tactile.mean(axis=0, dtype=np.float64).tolist(),
        "std": tactile.std(axis=0, dtype=np.float64).tolist(),
    }


def clip_tactile(tactile: np.ndarray, norm: dict) -> np.ndarray:
    """Clip raw tactile values ``(..., dim)`` to ``norm["clip_std"]`` standard deviations around the mean."""
    mean = np.asarray(norm["mean"])
    half_width = norm["clip_std"] * np.asarray(norm["std"])
    return np.clip(tactile, mean - half_width, mean + half_width).astype(np.float32)


def velocity_keys(interface: InterfaceSpec, embodiment: EmbodimentSpec = D01) -> list[str]:
    """Return the part keys of ``interface`` whose state and action are velocities rather than positions."""
    return [key for key in interface.part_keys if embodiment.part(key).velocity]


def absolute_action_keys(interface: InterfaceSpec, embodiment: EmbodimentSpec = D01) -> list[str]:
    """Return the action keys of ``interface`` predicted as absolute values: the torso and every velocity part."""
    return [key for key in interface.part_keys if key == TORSO or embodiment.part(key).velocity]


def state_layout(interface: InterfaceSpec, embodiment: EmbodimentSpec = D01) -> dict[str, tuple[int, int]]:
    """Return the ``[start, end)`` range of each state key in the dataset's ``observation.state`` vector."""
    layout = {}
    start = 0
    for key in interface.part_keys:
        end = start + embodiment.part(key).dim
        layout[key] = (start, end)
        start = end
    if interface.tactile_keys:
        layout[TACTILE_KEY] = (start, start + interface.tactile_dim(embodiment))
    return layout


def action_layout(interface: InterfaceSpec, embodiment: EmbodimentSpec = D01) -> dict[str, tuple[int, int]]:
    """Return the ``[start, end)`` range of each action key in the dataset's ``action`` vector."""
    return {key: span for key, span in state_layout(interface, embodiment).items() if key != TACTILE_KEY}


def camera_image(image: np.ndarray) -> np.ndarray:
    """Pad an image ``(H, W, C)`` to the aspect of ``IMAGE_SIZE`` with centered black bars, then resize it to that."""
    from PIL import Image

    height, width = IMAGE_SIZE
    source_height, source_width = image.shape[:2]
    padded_height = max(source_height, round(source_width * height / width))
    padded_width = max(source_width, round(source_height * width / height))
    top = (padded_height - source_height) // 2
    left = (padded_width - source_width) // 2
    padded = np.pad(
        image, ((top, padded_height - source_height - top), (left, padded_width - source_width - left), (0, 0))
    )
    return np.asarray(Image.fromarray(padded).resize((width, height), resample=Image.Resampling.BICUBIC))


def video_key(camera_key: str) -> str:
    """Return the dataset feature that stores the video of ``camera_key``."""
    return f"observation.images.{camera_key}"


def modality_json(interface: InterfaceSpec, embodiment: EmbodimentSpec = D01) -> dict:
    """Return the ``meta/modality.json`` content of a dataset written for ``interface``."""
    return {
        "state": {key: {"start": a, "end": b} for key, (a, b) in state_layout(interface, embodiment).items()},
        "action": {key: {"start": a, "end": b} for key, (a, b) in action_layout(interface, embodiment).items()},
        "video": {key: {"original_key": video_key(key)} for key in interface.camera_keys},
        "annotation": {LANGUAGE_KEY.removeprefix("annotation."): {"original_key": "task_index"}},
    }


def register(track: str) -> None:
    """Register the modality config of ``track`` under GR00T's NEW_EMBODIMENT tag in this process.

    Arm and hand actions are relative to the state of the same key; torso and velocity actions are absolute.
    """
    from gr00t.configs.data.embodiment_configs import register_modality_config
    from gr00t.data.embodiment_tags import EmbodimentTag
    from gr00t.data.types import ActionConfig, ActionFormat, ActionRepresentation, ActionType, ModalityConfig

    interface = interface_for_track(track)
    state_keys = list(state_layout(interface))
    action_keys = list(action_layout(interface))
    relative = ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT)
    absolute = ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT)
    absolute_keys = absolute_action_keys(interface)
    config = {
        "video": ModalityConfig(delta_indices=[0], modality_keys=list(interface.camera_keys)),
        "state": ModalityConfig(
            delta_indices=[0],
            modality_keys=state_keys,
            mean_std_embedding_keys=[TACTILE_KEY] if TACTILE_KEY in state_keys else None,
        ),
        "action": ModalityConfig(
            delta_indices=list(range(ACTION_HORIZON)),
            modality_keys=action_keys,
            action_configs=[absolute if key in absolute_keys else relative for key in action_keys],
        ),
        "language": ModalityConfig(delta_indices=[0], modality_keys=[LANGUAGE_KEY]),
    }
    register_modality_config(config, embodiment_tag=EmbodimentTag.NEW_EMBODIMENT)
