# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""LingBot-VLA feature mapping, run settings and serving for D01 on the core and mobile tracks.

Raw samples, from training data and from ObsFrames alike, are the LeRobot items that LingBot-VLA's
``FeatureTransform`` consumes: ``observation.state`` (the track's vector: 66 joints, followed on the mobile track by
the 3 measured base velocities), ``action`` (H, 66), or (H, 69) with the commanded base velocity last, and
``action_is_pad`` (H,), one float CHW image in [0, 1] per camera stretched to 224x224 with torchvision's
``Resize`` as LingBot-VLA's training dataset does, and ``task``. The generated robot config maps them into
LingBot-VLA's 75-wide unified layout, in the order of ``joint_groups``: arm [0:14] holds both 7-joint arms,
effector [14:16] stays empty and masked as D01 has no grippers, hand [16:60] holds both hands, torso [60:68]
the lower body and neck, and on the mobile track base [68:71] the base velocity [vx, vy, wz]. Arm and hand actions
are deltas from the current joint state, as LingBot-VLA recommends for real-robot joint positions; torso targets and
base velocity commands stay absolute. The policy returns absolute joint targets and base velocity commands.
"""

from __future__ import annotations

import dataclasses
import json
import numpy as np
import os
import torch
import yaml
from pathlib import Path
from torchvision.transforms.v2 import Resize

from sharpa_policy_protocol.spec import (
    BASE,
    CAM_HEAD,
    CAM_LEFT_WRIST,
    CAM_RIGHT_WRIST,
    D01,
    LEFT_ARM,
    LEFT_HAND,
    RIGHT_ARM,
    RIGHT_HAND,
    TORSO,
    interface_for_track,
)

SUPPORTED_TRACKS = ("core", "mobile")
"""Tracks the adapter supports; the tactile vector does not fit LingBot-VLA's unified layout."""

DATA_NAME = "d01"
"""Robot config name, ``<run_dir>/robot_configs/d01.yaml``."""

UPSTREAM_DIR = Path(os.environ.get("SHARPA_POLICY_UPSTREAM") or Path(__file__).resolve().parent / ".upstream")
"""LingBot-VLA checkout at the pinned commit, made by setup_env.sh, for its training script and recipe.
``SHARPA_POLICY_UPSTREAM`` selects the checkout built into a shared environment instead."""

RECIPE = "configs/vla/real_load20000h.yaml"
"""LingBot-VLA's real-robot post-training recipe without depth, relative to ``UPSTREAM_DIR``."""

IMAGE_SIZE = (224, 224)
"""Training image size: LingBot-VLA's dataset stretches every camera to this size with torchvision's Resize."""

CAMERAS = {CAM_HEAD: "camera_top", CAM_LEFT_WRIST: "camera_wrist_left", CAM_RIGHT_WRIST: "camera_wrist_right"}
"""LingBot-VLA camera name of each D01 camera, in the order of the recipe's camera list."""


@dataclasses.dataclass(frozen=True)
class JointGroup:
    """One joint type of LingBot-VLA's unified state and action layout."""

    name: str
    width: int
    """Padded width of the group in the unified layout."""

    parts: tuple[str, ...]
    """D01 parts concatenated into the group; empty groups are zero-filled and masked out of the loss."""

    delta: bool
    """Train the group's actions as deltas from the current joint state (``subtract_state``)."""

    @property
    def velocity(self) -> bool:
        """True when the group holds velocities, measured in the state and commanded in the action."""
        return bool(self.parts) and all(D01.part(key).velocity for key in self.parts)


JOINT_GROUPS = (
    JointGroup("arm.position", 14, (LEFT_ARM, RIGHT_ARM), True),
    # Kept empty so that the arms and the LingBot-VLA gripper slots hold the same positions as in pre-training.
    JointGroup("effector.position", 2, (), False),
    JointGroup("hand.position", 44, (LEFT_HAND, RIGHT_HAND), True),
    JointGroup("torso.position", 8, (TORSO,), False),
)
"""Groups of the core track."""

BASE_GROUP = JointGroup("base.velocity", 3, (BASE,), False)
"""Base velocity group of the mobile track, in the free slots [68:71] after the torso. LingBot-VLA's recipes and
robot configs define no base slot, and its pre-training data comes from tabletop robots with a fixed chassis, so no
pre-trained slot carries base semantics. Velocity commands have no state to be relative to and stay absolute."""


def joint_groups(track: str) -> tuple[JointGroup, ...]:
    """Return the unified-layout groups of a track, in layout order."""
    assert track in SUPPORTED_TRACKS, f"LingBot-VLA is adapted for the {SUPPORTED_TRACKS} tracks, not {track!r}"
    groups = JOINT_GROUPS + ((BASE_GROUP,) if BASE in interface_for_track(track).part_keys else ())
    grouped = [key for group in groups for key in group.parts]
    assert sorted(grouped) == sorted(interface_for_track(track).part_keys), f"Groups do not cover the {track} parts"
    assert not any(group.velocity and group.delta for group in groups), "Velocity groups must stay absolute"
    return groups


def part_slices(track: str) -> dict[str, tuple[int, int]]:
    """Return the ``[start, end)`` columns of each D01 part in the track's state and action vectors."""
    slices = {}
    start = 0
    for key in interface_for_track(track).part_keys:
        end = start + D01.part(key).dim
        slices[key] = (start, end)
        start = end
    return slices


def robot_config(track: str) -> dict:
    """Return LingBot-VLA's robot config that maps the raw D01 sample keys of a track to the unified layout."""
    slices = part_slices(track)
    states, actions = [], []
    for group in joint_groups(track):
        if not group.parts:
            continue
        assert sum(D01.part(key).dim for key in group.parts) <= group.width, f"{group.name} is too narrow"
        state_keys = [{"observation.state": {"start": slices[key][0], "end": slices[key][1]}} for key in group.parts]
        action_keys = [{"action": {"start": slices[key][0], "end": slices[key][1]}} for key in group.parts]
        states.append({f"observation.state.{group.name}": {"origin_keys": state_keys}})
        actions.append({f"action.{group.name}": {"origin_keys": action_keys, "subtract_state": group.delta}})
    images = [
        {f"observation.images.{name}": {"origin_keys": f"observation.images.{camera}"}}
        for camera, name in CAMERAS.items()
    ]
    return {"states": states, "actions": actions, "images": images}


def write_robot_config(root: Path, track: str) -> Path:
    """Write the D01 robot config of a track as ``<root>/d01.yaml`` and return its path."""
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{DATA_NAME}.yaml"
    path.write_text(yaml.safe_dump(robot_config(track), sort_keys=False))
    return path


_resize = Resize(IMAGE_SIZE)


def image_tensor(rgb: np.ndarray) -> torch.Tensor:
    """Return an (H, W, 3) uint8 RGB image as a (3, 224, 224) float tensor in [0, 1].

    LeRobot decodes frames to float CHW tensors in [0, 1], and LingBot-VLA's dataset resizes them with
    torchvision's ``Resize``; serving uses the same function so that training and serving images match.
    """
    tensor = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).to(torch.float32).div_(255.0)
    return _resize(tensor)


def raw_sample(
    images: dict[str, np.ndarray],
    state: np.ndarray,
    prompt: str,
    chunk_size: int,
    actions: np.ndarray | None = None,
    is_pad: np.ndarray | None = None,
) -> dict:
    """Build the LeRobot item consumed by LingBot-VLA's ``FeatureTransform``.

    Args:
        images: RGB images keyed by benchmark camera key.
        state: The track's state vector: the 66 joint positions, followed by the measured base velocity on the
            mobile track.
        prompt: Language instruction.
        chunk_size: Action chunk length.
        actions: Absolute joint targets, followed by base velocity commands on the mobile track,
            ``(chunk_size, len(state))`` during training; zeros when serving, as LingBot-VLA's own server fills them.
        is_pad: Padding mask of ``actions``; no padding when unset.
    """
    dim = np.asarray(state).shape[-1]
    if actions is None:
        actions = np.zeros((chunk_size, dim), np.float32)
    if is_pad is None:
        is_pad = np.zeros(chunk_size, bool)
    assert actions.shape == (chunk_size, dim), f"actions have shape {actions.shape}"
    sample = {
        "observation.state": torch.from_numpy(np.asarray(state, np.float32).copy()),
        "action": torch.from_numpy(np.asarray(actions, np.float32).copy()),
        "action_is_pad": torch.from_numpy(np.asarray(is_pad, bool).copy()),
        "task": prompt,
    }
    for camera in CAMERAS:
        sample[f"observation.images.{camera}"] = image_tensor(images[camera])
    return sample


@dataclasses.dataclass
class LingbotRunConfig:
    """Training settings saved as ``lingbot_run.json`` in the run directory and reused for serving.

    The defaults are LingBot-VLA's real-robot recipe (``configs/vla/real_load20000h.yaml``); every recipe setting
    not listed here is taken from that file unchanged.
    """

    track: str = "core"
    """Benchmark track, ``core`` or ``mobile``; ``mobile`` adds the base velocity to state and action."""

    chunk_size: int = 50
    """Action chunk length, that of the pre-trained model."""

    norm_type: str = "meanstd"
    """State and action normalization of the recipe; ``bounds_99`` is that of the RoboTwin recipe. Base velocity
    statistics get ``data.widen_velocity_quantiles``, which matters for ``bounds_99`` only."""

    global_batch_size: int = 256
    """The recipe's 8 GPUs x micro batch 32; gradients are accumulated to keep it with smaller micro batches."""

    micro_batch_size: int = 16
    """Largest per-GPU batch. The recipe's 32 runs out of memory on 80 GB A800s (the first forward passes 79 GB); 16
    peaks at 53 GB, so 8 GPUs accumulate 2 micro batches per step to keep the global batch. With more GPUs the
    per-GPU batch shrinks instead, to 8 on 32 GPUs."""

    max_steps: int = 40_000
    lr: float = 5e-5
    """Constant learning rate of the recipe."""

    save_steps: int = 10_000
    num_workers: int = 8
    seed: int = 42
    use_compile: bool = True

    @property
    def action_dim(self) -> int:
        """Length of the track's state and action vectors."""
        return interface_for_track(self.track).dim(D01)

    def per_gpu_batch_size(self, world_size: int) -> int:
        """Return the per-GPU batch on ``world_size`` GPUs: ``micro_batch_size``, or less when that would overshoot
        ``global_batch_size`` without accumulation."""
        assert self.global_batch_size % world_size == 0, f"global_batch_size does not split over {world_size} GPUs"
        return min(self.micro_batch_size, self.global_batch_size // world_size)

    def gradient_accumulation_steps(self, world_size: int) -> int:
        """Return the accumulation steps that reach ``global_batch_size`` on ``world_size`` GPUs."""
        per_step = self.per_gpu_batch_size(world_size) * world_size
        assert self.global_batch_size % per_step == 0, (
            f"global_batch_size {self.global_batch_size} is not a multiple of the per-GPU batch"
            f" {self.per_gpu_batch_size(world_size)} x world size {world_size}"
        )
        return self.global_batch_size // per_step

    def save(self, run_dir: Path) -> None:
        (run_dir / "lingbot_run.json").write_text(json.dumps(dataclasses.asdict(self), indent=2) + "\n")

    @classmethod
    def from_json(cls, path: Path) -> LingbotRunConfig:
        return cls(**json.loads(Path(path).read_text()))

    @classmethod
    def load(cls, run_dir: Path) -> LingbotRunConfig:
        return cls.from_json(run_dir / "lingbot_run.json")


@dataclasses.dataclass
class RunPaths:
    """Locations of one run's inputs and outputs, saved as ``paths.json`` in the run directory."""

    run_dir: Path
    model_path: Path
    """Pre-trained LingBot-VLA checkpoint (robbyant/lingbot-vla-4b)."""

    tokenizer_path: Path
    """Qwen2.5-VL-3B-Instruct, whose processor and configuration LingBot-VLA loads; its name must contain "qwen"."""

    @property
    def manifest(self) -> Path:
        return self.run_dir / "manifest.json"

    @property
    def robot_config_root(self) -> Path:
        return self.run_dir / "robot_configs"

    @property
    def norm_stats(self) -> Path:
        return self.run_dir / "assets" / "norm_stats.json"

    @property
    def train_config(self) -> Path:
        return self.run_dir / "lingbot_train.yaml"

    def save(self) -> None:
        payload = {"model_path": str(self.model_path), "tokenizer_path": str(self.tokenizer_path)}
        (self.run_dir / "paths.json").write_text(json.dumps(payload, indent=2) + "\n")

    @classmethod
    def load(cls, run_dir: Path) -> RunPaths:
        payload = json.loads((run_dir / "paths.json").read_text())
        return cls(run_dir, Path(payload["model_path"]), Path(payload["tokenizer_path"]))


def train_config(run: LingbotRunConfig, paths: RunPaths, world_size: int) -> dict:
    """Return LingBot-VLA's training config: the real-robot recipe with the D01 data, paths and run settings."""
    groups = joint_groups(run.track)
    assert "qwen" in str(paths.tokenizer_path).lower(), "LingBot-VLA loads the Qwen image processor only for such paths"
    config = yaml.safe_load((UPSTREAM_DIR / RECIPE).read_text())
    config["model"].update({"model_path": str(paths.model_path), "tokenizer_path": str(paths.tokenizer_path)})
    config["data"].update({
        "data_name": DATA_NAME,
        "train_path": str(paths.manifest),
        "robot_config_root": str(paths.robot_config_root),
        "norm_stats_file": str(paths.norm_stats),
        "norm_type": run.norm_type,
        "joints": [{group.name: group.width} for group in groups],
        "cameras": list(CAMERAS.values()),
        "num_workers": run.num_workers,
    })
    config["train"].update({
        "output_dir": str(paths.run_dir),
        "chunk_size": run.chunk_size,
        "micro_batch_size": run.per_gpu_batch_size(world_size),
        "gradient_accumulation_steps": run.gradient_accumulation_steps(world_size),
        "max_steps": run.max_steps,
        "lr": run.lr,
        "save_steps": run.save_steps,
        "seed": run.seed,
        "use_compile": run.use_compile,
    })
    unified_width = sum(group.width for group in groups)
    assert unified_width <= config["train"]["max_state_dim"], f"{unified_width} joints exceed the state width"
    assert unified_width <= config["train"]["max_action_dim"], f"{unified_width} joints exceed the action width"
    return config


def write_train_config(run: LingbotRunConfig, paths: RunPaths, world_size: int) -> Path:
    """Write LingBot-VLA's training config for ``world_size`` GPUs and return its path."""
    paths.train_config.write_text(yaml.safe_dump(train_config(run, paths, world_size), sort_keys=False))
    return paths.train_config


class D01LingbotPolicy:
    """Serve one checkpoint: raw samples in, absolute actions ``(chunk_size, action_dim)`` out.

    The model is loaded as LingBot-VLA's ``deploy/lingbot_vla_policy.py`` loads it: the training config saved with
    the checkpoint, the Qwen configuration merged in, eager attention, and bfloat16 weights unless ``use_bf16`` is
    False. Raw samples go through ``FeatureTransform`` with the run's robot config and statistics, the model's
    ``select_action`` samples the chunk with ``num_denoising_steps`` Euler steps, and ``FeatureTransform.unapply``
    restores absolute targets.
    """

    def __init__(
        self,
        hf_checkpoint: Path,
        paths: RunPaths,
        action_dim: int,
        device: str = "cuda:0",
        num_denoising_steps: int = 10,
        use_bf16: bool = True,
        use_compile: bool = False,
    ):
        from glob import glob
        from transformers import AutoConfig
        from types import SimpleNamespace

        from deploy.lingbot_vla_policy import LingBotVlaInferencePolicy, merge_qwen_config
        from lerobot.configs.policies import PreTrainedConfig
        from lingbotvla.data.vla_data.utils import FeatureTransform
        from lingbotvla.models import build_processor
        from safetensors import safe_open

        # select_action places its inputs on the current CUDA device.
        torch.cuda.set_device(torch.device(device))
        self.use_bf16 = use_bf16
        self.num_denoising_steps = num_denoising_steps
        self.action_dim = action_dim
        tokenizer_path = str(paths.tokenizer_path)
        config = PreTrainedConfig.from_pretrained(str(hf_checkpoint))
        training_config = yaml.safe_load((hf_checkpoint / "lingbotvla_cli.yaml").read_text())
        config_kwargs = {**training_config["model"], **training_config["train"]}
        config.__dict__.update({key: value for key, value in config_kwargs.items() if not hasattr(config, key)})
        config.attention_implementation = "eager"
        config.tokenizer_path = tokenizer_path
        config = merge_qwen_config(config, AutoConfig.from_pretrained(tokenizer_path))
        if training_config["model"].get("vocab_size", 0):
            config.vocab_size = training_config["model"]["vocab_size"]
        config.use_cache = True
        processor = build_processor(tokenizer_path)
        data_config = SimpleNamespace(**training_config["data"])
        data_config.max_state_dim = config.max_state_dim
        data_config.max_action_dim = config.max_action_dim
        data_config.resize_imgs_with_padding = config.resize_imgs_with_padding
        data_config.tokenizer_max_length = config.tokenizer_max_length
        policy = LingBotVlaInferencePolicy(config, tokenizer_path=tokenizer_path)
        weights = {}
        for file_path in glob(str(hf_checkpoint / "*.safetensors")):
            with safe_open(file_path, framework="pt", device="cpu") as file:
                for key in file.keys():
                    weights[key] = file.get_tensor(key)
        policy.load_state_dict(weights, strict=True)
        policy.to(torch.device(device))
        if use_compile:
            policy.model.qwenvl_with_expert = torch.compile(policy.model.qwenvl_with_expert)
        policy = policy.eval()
        if use_bf16:
            policy = policy.to(torch.bfloat16)
        policy.feature_transform = FeatureTransform(
            str(paths.robot_config_root / f"{DATA_NAME}.yaml"),
            data_config,
            processor.tokenizer,
            processor.image_processor,
            chunk_size=config.chunk_size,
            norm_stats_path=str(paths.norm_stats),
        )
        self.policy = policy
        self.chunk_size = int(config.chunk_size)

    @torch.no_grad()
    def infer(self, sample: dict) -> np.ndarray:
        """Return the absolute actions ``(chunk_size, action_dim)`` predicted for a raw sample from ``raw_sample``."""
        observation = self.policy.feature_transform.apply(dict(sample))
        if self.use_bf16:
            observation["state"] = observation["state"].to(torch.bfloat16)
        output = self.policy.select_action(observation, self.use_bf16, num_denoising_step=self.num_denoising_steps)
        actions = output["action"].float().cpu().numpy()
        assert actions.shape == (self.chunk_size, self.action_dim), f"Predicted actions have shape {actions.shape}"
        return actions
