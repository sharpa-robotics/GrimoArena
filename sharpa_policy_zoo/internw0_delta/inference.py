# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Live-observation preprocessing identical to training, and the upstream inference session per environment.

``CanvasBuilder`` runs the same raw-view conversion, processor resize and upstream canvas packing as
``D01RobotVideoDataset``. ``InternW0Backend`` loads an export once and creates one upstream
``RobotWinPolicySession`` (memory anchor, recent frame and replan bookkeeping) per environment.
"""

from __future__ import annotations

import json
import numpy as np
import os
import sys
import torch
from pathlib import Path

from sharpa_policy_zoo.internw0_delta.contract import GEOMETRY, ClipGeometry
from sharpa_policy_zoo.internw0_delta.source import CAMERAS, UPSTREAM_CAMERA_KEYS, raw_view_tensor


def add_upstream_to_path(upstream: Path) -> None:
    for path in (Path(upstream) / "src", Path(upstream)):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))


FLEX_SHARED_MEMORY_BYTES = 112 * 1024
"""Shared memory per block that upstream's default FlexAttention tiles need at head_dim 128."""
SMALL_FLEX_TILES = dict(BLOCK_M=64, BLOCK_N=32, BLOCK_M1=32, BLOCK_N1=64, BLOCK_M2=64, BLOCK_N2=32, num_stages=1)
"""FlexAttention tiles that fit 99 KB of shared memory (RTX 4090, sm_89); they change tiling, not the result."""


def use_small_flex_tiles() -> None:
    """Make upstream MoT attention run FlexAttention with ``SMALL_FLEX_TILES``; affects models built afterwards."""
    import wam.model.modules.mot.mixture_of_transformers as mot

    flex = mot._wam_flex_attention
    if getattr(flex, "small_tiles", False):
        return

    def flex_small_tiles(q, k, v, block_mask, kernel_options, key_mask, empty_key_batch):
        options = {**SMALL_FLEX_TILES, **kernel_options, "num_stages": 1}
        return flex(q, k, v, block_mask, options, key_mask, empty_key_batch)

    flex_small_tiles.small_tiles = True
    mot._wam_flex_attention = flex_small_tiles


def fit_flex_tiles_to_device(device: str | torch.device) -> bool:
    """Switch to ``SMALL_FLEX_TILES`` when a CUDA ``device`` has less shared memory than the default tiles need.

    Returns:
        Whether the small tiles are in use for models built afterwards.
    """
    device = torch.device(device)
    if device.type != "cuda":
        return False
    properties = torch.cuda.get_device_properties(device)
    shared = getattr(properties, "shared_memory_per_block_optin", None)
    if shared is None:
        shared = 99 * 1024 if (properties.major, properties.minor) in ((8, 6), (8, 9)) else FLEX_SHARED_MEMORY_BYTES
    if shared >= FLEX_SHARED_MEMORY_BYTES:
        return False
    use_small_flex_tiles()
    return True


class CanvasBuilder:
    """Pack three live RGB views into the training canvas in [-1, 1], shape ``(3, H, W)``."""

    def __init__(self, data_cfg: dict, geometry: ClipGeometry = GEOMETRY):
        from hydra.utils import instantiate
        from wam.datasets.dataset_utils import CenterCrop, Normalize, ResizeSmallestSideAspectPreserving
        from wam.datasets.lerobot.robot_video_dataset import RobotVideoDataset

        self.transforms = [instantiate(item) for item in data_cfg["processor"]["val_transforms"]]
        height, width = (int(v) for v in data_cfg["video_size"])
        assert (height, width) == (geometry.canvas_height, geometry.canvas_width)
        assert data_cfg["concat_multi_camera"] == "robotwin" and data_cfg["single_canvas"]
        # Borrow the dataset's own packing method on an instance that holds only its image settings.
        packer = object.__new__(RobotVideoDataset)
        packer.concat_multi_camera = "robotwin"
        packer.video_size = [height, width]
        packer.sync_vlm_color_jitter = False
        packer.image_color_jitter = None
        packer.image_camera_jitter = None
        packer.image_sensor_noise = None
        packer.resize_transform = ResizeSmallestSideAspectPreserving(args={"img_w": width, "img_h": height})
        packer.crop_transform = CenterCrop(args={"img_w": width, "img_h": height})
        packer.normalize_transform = Normalize(args={"mean": 0.5, "std": 0.5})
        self.packer = packer

    @staticmethod
    def raw_views(frame: dict) -> torch.Tensor:
        """Return the three protocol views as uint8 ``(3, 3, 480, 640)`` in head, left, right order."""
        return torch.stack([raw_view_tensor(frame["vision"][camera]["color"]) for camera in CAMERAS])

    def canvas(self, raw_views: torch.Tensor) -> torch.Tensor:
        videos = []
        for view in raw_views:
            image = view[None]
            for transform in self.transforms:
                image = transform(image)
            videos.append(image)
        packed = self.packer._format_video_window(torch.stack(videos))
        return packed[:, 0]


RELEASE_MARKER = "release"
"""``EXPORT_COMPLETE`` content of a released export, whose ``d01_config.json`` carries no training step."""


def load_export(export_dir: Path) -> dict:
    """Read and check an export directory written by export_checkpoint, or a released export."""
    root = Path(export_dir)
    marker = (root / "EXPORT_COMPLETE").read_text().strip()
    spec = json.loads((root / "d01_config.json").read_text())
    if marker == RELEASE_MARKER:
        assert "step" not in spec, "A released export carries no step"
    else:
        assert spec["step"] == int(marker), "Export marker and metadata disagree"
    return spec


def build_session_class():
    """Return the upstream session subclass that reads protocol views instead of RoboTwin cameras."""
    from eval.robotwin.policy import RobotWinPolicySession

    class D01Session(RobotWinPolicySession):
        canvas_builder: CanvasBuilder

        def _build_robotwin_image_tensor(self, observation):
            canvas = self.canvas_builder.canvas(observation["observation"]["raw_views"])
            return canvas[None].to(device=self.model.device, dtype=self.model.torch_dtype)

        def _build_robotwin_vlm_images(self, observation):
            return observation["observation"]["raw_views"].to(device=self.model.device)

    return D01Session


def session_config(geometry: ClipGeometry, num_inference_steps: int, seed: int):
    """Upstream session settings: 32-step prediction, 10 executed, single-canvas VAE layout."""
    from eval.robotwin.policy import RobotWinSessionConfig

    return RobotWinSessionConfig(
        action_horizon=geometry.action_horizon,
        action_hz=geometry.control_hz,
        replan_steps=geometry.execute_steps,
        num_inference_steps=int(num_inference_steps),
        sigma_shift=None,
        seed=seed,
        rand_device="cpu",
        tiled=False,
        timing_enabled=False,
        num_video_frames=geometry.video_frames,
        video_size=(geometry.canvas_height, geometry.canvas_width),
        video_layout="single",
        video_view_names="canvas",
    )


class InternW0Backend:
    """Model, processor and statistics loaded once; ``new_session`` gives each environment its own memory."""

    def __init__(self, runtime, data_cfg: dict, spec: dict, seed: int = 42):
        geometry = ClipGeometry(**spec["geometry"])
        self.spec = spec
        self.runtime = runtime
        self.session_config = session_config(geometry, spec["num_inference_steps"], seed)
        session_class = build_session_class()
        self.session_class = type(
            "D01SessionBound", (session_class,), {"canvas_builder": CanvasBuilder(data_cfg, geometry)}
        )
        assert list(UPSTREAM_CAMERA_KEYS) == ["cam_high", "cam_left_wrist", "cam_right_wrist"]

    @classmethod
    def load(cls, export_dir: Path, *, weights_root: Path, upstream: Path, device: str = "cuda:0", seed: int = 42):
        """Instantiate the exported model on ``device`` with backbones from ``weights_root``."""
        from omegaconf import OmegaConf

        from sharpa_policy_zoo.internw0_delta.recipe import weight_environment

        add_upstream_to_path(upstream)
        os.environ.update(weight_environment(weights_root))
        fit_flex_tiles_to_device(device)
        from eval.robotwin.policy import build_robotwin_shared_runtime

        root = Path(export_dir)
        spec = load_export(root)
        cfg = OmegaConf.load(root / "config.yaml")
        model_cfg = cfg.model
        model_cfg.understanding.vlm_model_path = str(Path(weights_root) / "RynnBrain1.1-2B")
        runtime = build_robotwin_shared_runtime(
            model_cfg=model_cfg,
            processor_cfg=cfg.data.train.processor,
            checkpoint_path=str(root / "weights.pt"),
            dataset_stats_path=root / "statistics.json",
            device=device,
            model_dtype=torch.bfloat16,
        )
        return cls(runtime, OmegaConf.to_container(cfg.data.train, resolve=True), spec, seed)

    def new_session(self):
        return self.session_class(self.runtime, self.session_config)

    @staticmethod
    def adapt(frame: dict, state: np.ndarray) -> dict:
        """Upstream session observation built from one protocol frame and its raw D01 state vector."""
        return {"observation": {"raw_views": CanvasBuilder.raw_views(frame)}, "joint_action": {"vector": state}}
