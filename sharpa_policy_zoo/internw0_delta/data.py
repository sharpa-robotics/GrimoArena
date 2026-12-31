# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Upstream RobotVideoDataset over D01 sessions, and the data config that mirrors upstream RoboDojo."""

from __future__ import annotations

import copy
import json
import threading
from pathlib import Path

import wam.datasets.lerobot.robot_video_dataset as upstream_dataset

from sharpa_policy_protocol.spec import D01
from sharpa_policy_zoo.internw0_delta.contract import (
    CANONICAL_DIM,
    CONTRACT_VERSION,
    GEOMETRY,
    ClipGeometry,
    policy_interface,
    slot_slices,
)
from sharpa_policy_zoo.internw0_delta.source import RAW_IMAGE_SHAPE, UPSTREAM_CAMERA_KEYS, D01EpisodeSource

_SOURCE_SWAP_LOCK = threading.Lock()

COLOR_JITTER = {
    "enabled": True,
    "brightness": 0.3,
    "contrast": 0.3,
    "saturation": 0.3,
    "gamma": 0.15,
    "apply_to_vlm": True,
}
"""Upstream configs/data/robodojo.yaml ``train.image_color_jitter``: training only, shared by video and VLM views."""


def check_statistics(stats_path: Path, source_info: dict) -> dict:
    """Load D01 statistics and require that they were fitted for this source identity's training split."""
    stats = json.loads(Path(stats_path).read_text())
    provenance = stats.get("d01", {})
    assert provenance.get("version") == CONTRACT_VERSION, "Statistics were not written for this D01 contract"
    for key in ("track", "action_mode", "manifest_signature"):
        assert provenance.get(key) == source_info[key], f"Statistics {key} differs from the source identity"
    assert provenance.get("split") == "train", "Normalization must be fitted on the training split only"
    return stats


class D01RobotVideoDataset(upstream_dataset.RobotVideoDataset):
    """Upstream ``RobotVideoDataset`` whose rows come from D01 H5 sessions instead of a LeRobot export.

    Windowing, memory anchor/recent selection, canvas packing, processor normalization and cache projections are
    the upstream implementation; only the row source is replaced. Training samples carry the upstream color jitter;
    validation samples are not augmented.
    """

    def __init__(self, *args, **kwargs):
        assert kwargs.get("pretrained_norm_stats"), "Pass statistics fitted on the D01 training split"
        for key in ("image_camera_jitter", "image_sensor_noise"):
            assert not kwargs.get(key), f"{key} is not part of the upstream RoboDojo recipe"
        assert not float(kwargs.get("proprio_noise_std") or 0.0), "Proprioceptive noise is disabled"
        with _SOURCE_SWAP_LOCK:
            original = upstream_dataset.BaseLerobotDataset
            upstream_dataset.BaseLerobotDataset = D01EpisodeSource
            try:
                super().__init__(*args, **kwargs)
            finally:
                upstream_dataset.BaseLerobotDataset = original
        assert isinstance(self.lerobot_dataset, D01EpisodeSource)
        check_statistics(Path(kwargs["pretrained_norm_stats"]), self.lerobot_dataset.info)

    def sample_location(self, idx: int) -> tuple[str, int]:
        """Return the session name and observation row of a sample index."""
        episode, row = self.lerobot_dataset.locate(int(idx))
        return self.lerobot_dataset.sessions[episode], row


def build_data_config(
    track: str,
    source_dir: str,
    stats_path: str,
    text_cache_dir: str,
    geometry: ClipGeometry = GEOMETRY,
) -> dict:
    """Return the ``data`` config: upstream configs/data/robodojo.yaml with the D01 source and slot layout.

    Kept from upstream: 33-row windows, video stride 4, one anchor plus the frame 32 rows back as memory,
    384x256 single canvas in 'robotwin' packing (head on the top two thirds, wrists below), resize of every
    view to 240x320 before packing, z-score normalization over 80 canonical slots, VLM current-frame input and the
    training color jitter (``COLOR_JITTER``); the validation set has no jitter, as upstream.
    """
    interface = policy_interface(track)
    dim = interface.dim(D01)
    slices = slot_slices(track)
    processor_size = [geometry.processor_height, geometry.processor_width]
    images = [
        {"key": key, "raw_shape": list(RAW_IMAGE_SHAPE), "shape": [3, *processor_size]} for key in UPSTREAM_CAMERA_KEYS
    ]
    transforms = [
        {"_target_": "wam.datasets.lerobot.transforms.image.ToTensor"},
        {"_target_": "torchvision.transforms.Resize", "size": processor_size},
    ]
    shape_meta = {
        "images": images,
        "action": [{"key": "default", "raw_shape": dim, "shape": dim}],
        "state": [{"key": "default", "raw_shape": dim, "shape": dim}],
    }
    processor = {
        "_target_": "wam.datasets.lerobot.processors.wam_processor.WAMProcessor",
        "shape_meta": shape_meta,
        "num_obs_steps": geometry.num_frames,
        "num_output_cameras": 3,
        "action_output_dim": CANONICAL_DIM,
        "proprio_output_dim": CANONICAL_DIM,
        "action_state_transforms": None,
        "use_stepwise_action_norm": False,
        "norm_default_mode": "z-score",
        "norm_exception_mode": None,
        "action_state_merger": {
            "_target_": "wam.datasets.lerobot.transforms.action_state_merger.ConcatLeftAlign",
            "action_target_dim": CANONICAL_DIM,
            "state_target_dim": CANONICAL_DIM,
            "action_target_slices": copy.deepcopy(slices),
            "state_target_slices": copy.deepcopy(slices),
        },
        "train_transforms": copy.deepcopy(transforms),
        "val_transforms": copy.deepcopy(transforms),
    }
    train = {
        "_target_": "sharpa_policy_zoo.internw0_delta.data.D01RobotVideoDataset",
        "dataset_dirs": [str(source_dir)],
        "shape_meta": shape_meta,
        "num_frames": geometry.num_frames,
        "global_sample_stride": 1,
        "action_hz": geometry.control_hz,
        "memory_video_anchor_size": geometry.memory_video_anchor_size,
        "memory_recent_frame_offset": geometry.memory_recent_frame_offset,
        "action_video_freq_ratio": geometry.action_video_freq_ratio,
        "video_size": [geometry.canvas_height, geometry.canvas_width],
        "camera_key": None,
        "val_set_proportion": 0.0,
        "is_training_set": True,
        "pretrained_norm_stats": str(stats_path),
        "skip_padding_as_possible": False,
        "concat_multi_camera": "robotwin",
        "single_canvas": True,
        "return_vlm_current_images": True,
        "processor": processor,
        "text_embedding_cache_dir": str(text_cache_dir),
        "context_len": 128,
        "image_color_jitter": dict(COLOR_JITTER),
    }
    val = copy.deepcopy(train)
    val["is_training_set"] = False
    del val["image_color_jitter"]
    return {"train": train, "val": val}
