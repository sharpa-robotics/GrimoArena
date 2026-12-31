# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""OpenDM transforms, model construction and run settings for DM0.5 on the D01 benchmark tracks.

Raw samples, from training data and from ObsFrames alike, are dicts with keys ``images`` (one HWC uint8 RGB
array per benchmark camera, in track order), ``state`` (66 joints; the mobile tracks append the 3 measured base
velocities and the tactile tracks the 60 tactile values), ``prompt`` and, during training, ``action`` (H, 66), or
(H, 69) on the mobile tracks with the commanded base velocity last. Joint targets are modelled as deltas from the
current joint state, except the run's ``absolute_parts``; base velocity commands stay absolute. DM0.5 has no state
projection: the quantile-normalized state is discretized into 256 bins and written into the prompt, so the state
width only changes the prompt length. The action projections of the pretrained model are 32 wide; they are
re-initialized at the run's ``action_dim`` and the other weights are loaded unchanged.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import numpy as np
import torch
from pathlib import Path
from transformers import AutoProcessor

from opendm.constants.precision import BF16_MIXED_PRECISION_POLICY, FP32_MIXED_PRECISION_POLICY, MODEL_DTYPE
from opendm.data import normalize as _normalize
from opendm.data.augmentations import NoAugmentationPipeline
from opendm.data.transforms import ChatTokenization, Denormalize, Normalize, PadAction, Pipeline, PixelTransform
from opendm.model.dm05.dm05_arch import DM05Config, DM05ForConditionalGeneration
from opendm.model.dm05.dm05_utils import configure_fp32_precision_runtime, dm05_autocast
from PIL import Image

from sharpa_policy_protocol.spec import CORE, D01, interface_for_track

logger = logging.getLogger(__name__)

# Prompt label of each benchmark camera, in track order; the labels are those of the released DM0.5 recipes.
IMAGE_PROMPTS = ("Head", "Left wrist", "Right wrist")
ROBOT_TYPE = "Sharpa D01"
"""Robot label written into the prompt and used as the normalization profile name."""


def raw_sample(images: dict[str, np.ndarray], state: np.ndarray, prompt: str, action: np.ndarray | None = None) -> dict:
    """Build the raw sample consumed by the DM0.5 transforms.

    Args:
        images: RGB images keyed by benchmark camera key; the sample lists them in track order.
        state: Joint state, followed by the measured base velocity on the mobile tracks and the tactile vector
            on the tactile tracks.
        prompt: Language instruction.
        action: Joint targets (deltas, or absolute for the run's ``absolute_parts``), followed by the absolute base
            velocity commands on the mobile tracks, during training.
    """
    sample = {
        "images": [Image.fromarray(np.asarray(images[key], dtype=np.uint8), mode="RGB") for key in CORE.camera_keys],
        "state": np.asarray(state, dtype=np.float32),
        "prompt": prompt,
        "meta_data": {"robot_type": ROBOT_TYPE, "speed": "0.5"},
    }
    if action is not None:
        action = np.asarray(action, dtype=np.float32)[None]
        sample["action"] = action
        sample["action_mask"] = np.ones_like(action, dtype=bool)
    return sample


@dataclasses.dataclass
class Dm05RunConfig:
    """Training settings saved as ``dm05_run.json`` in the run directory and reused for serving.

    The optimizer and schedule defaults follow OpenDM's ``DM05OptimizerConfig``; the batch size, step count and
    chunk length follow the pi0 D01 runs so that the policies execute the same horizon.
    """

    track: str = "core"
    """Benchmark track; ``mobile_tactile`` appends the fingertip force/torque vector to the state and ``mobile`` adds
    the base velocity to state and action."""

    action_horizon: int = 50
    """Action chunk length, that of the pretrained model and of OpenDM's RoboTwin 2.0 recipe."""

    absolute_parts: tuple[str, ...] = ()
    """Joint parts predicted as absolute targets; the other joints are deltas from the current state and base
    velocity commands are always absolute."""

    action_dim: int = 72
    """Padded model action width; at least the track's action length (66, or 69 on the mobile tracks). The
    pretrained projections (32 wide) are re-initialized."""

    n_bins: int = 256
    """Number of bins the normalized state is discretized into for the prompt."""

    model_max_length: int = 1216
    """Prompt length in tokens: 3 images of 256 tokens, the text and the discretized state (about 1100 tokens on
    the core track; the 60 tactile values add about 240 and the 3 base velocities of the mobile tracks add at most 12). Batches
    are padded to this length; longer prompts are shortened."""

    precision_policy: str = FP32_MIXED_PRECISION_POLICY
    """``fp32_mixed`` keeps float32 weights with bfloat16 compute; ``bf16_mixed`` holds bfloat16 weights."""

    llm_attn_implementation: str = "sdpa"
    vision_attn_implementation: str = "sdpa"
    action_attn_implementation: str = "sdpa"
    liger_kernel: bool = True
    """Apply OpenDM's fused Gemma3 kernels."""

    full_chunks_only: bool = True
    """Train only on rows whose whole action chunk lies inside the episode."""

    batch_size: int = 512
    """Global batch size across all GPUs. OpenDM's RoboTwin 2.0 recipe uses 1024 (32 GPUs x 32 in bf16); with
    fp32_mixed weights an 80 GB A800 holds 16, so 32 GPUs train 512 without gradient accumulation."""

    gradient_accumulation_steps: int = 1
    """Minimum gradient accumulation; more is used when a device would exceed ``max_device_batch_size``."""

    max_device_batch_size: int = 16
    """Largest per-device batch; 32 runs out of memory on an 80 GB A800 with fp32_mixed weights. Fewer GPUs
    accumulate gradients to reach the global batch."""

    num_train_steps: int = 100_000
    peak_lr: float = 4e-5
    """Peak learning rate of OpenDM's RoboTwin 2.0 recipe; it decays with a cosine to a tenth after the warmup."""

    warmup_steps: int = 1_000
    weight_decay: float = 1e-10
    optim: str = "muon_adamw"
    """``adamw``, OpenDM's ``muon_adamw``, or a Hugging Face optimizer name such as ``adamw_8bit``."""

    num_workers: int = 8
    save_interval: int = 5_000
    save_total_limit: int | None = 3
    """Checkpoints kept on disk; each holds the optimizer state as well. None keeps all of them."""

    seed: int = 42

    def device_batch(self, world_size: int) -> tuple[int, int]:
        """Return the per-device batch and the gradient accumulation steps that reach ``batch_size`` on
        ``world_size`` devices with at most ``max_device_batch_size`` per device."""
        assert self.batch_size % world_size == 0, f"batch_size {self.batch_size} does not split over {world_size}"
        per_step = self.batch_size // world_size
        accumulation = max(self.gradient_accumulation_steps, -(-per_step // self.max_device_batch_size))
        assert per_step % accumulation == 0, f"{per_step} per device does not split into {accumulation} steps"
        return per_step // accumulation, accumulation

    @property
    def raw_state_dim(self) -> int:
        interface = interface_for_track(self.track)
        return interface.dim(D01) + interface.tactile_dim(D01)

    @property
    def raw_action_dim(self) -> int:
        return interface_for_track(self.track).dim(D01)

    @property
    def delta_mask(self) -> np.ndarray:
        """Mask over the action vector that is True where the target is a delta from the current state."""
        interface = interface_for_track(self.track)
        absolute = np.concatenate(
            [np.full(D01.part(key).dim, key in self.absolute_parts) for key in interface.part_keys]
        )
        return interface.position_mask(D01) & ~absolute

    def save(self, run_dir: Path) -> None:
        (run_dir / "dm05_run.json").write_text(json.dumps(dataclasses.asdict(self), indent=2) + "\n")

    @classmethod
    def from_json(cls, path: Path) -> Dm05RunConfig:
        fields = json.loads(Path(path).read_text())
        fields["absolute_parts"] = tuple(fields.get("absolute_parts", ()))
        return cls(**fields)

    @classmethod
    def load(cls, run_dir: Path) -> Dm05RunConfig:
        return cls.from_json(run_dir / "dm05_run.json")


def model_config(checkpoint: Path, run: Dm05RunConfig) -> DM05Config:
    """Return the checkpoint's config with the run's action width, chunk length and precision policy."""
    assert run.action_dim >= run.raw_action_dim, f"action_dim must be at least {run.raw_action_dim}"
    assert run.precision_policy in (BF16_MIXED_PRECISION_POLICY, FP32_MIXED_PRECISION_POLICY), run.precision_policy
    config = DM05Config.from_pretrained(checkpoint)
    config.action_dim = run.action_dim
    config.chunk_size = run.action_horizon
    config.precision_policy = run.precision_policy
    config.use_cache = False
    # The released config names flash-attention for the vision tower, which transformers checks at construction.
    # Set the run's backends on every nested config before building, as the XPolicyLab OpenDM adapter does.
    vlm_attn = {
        "": run.llm_attn_implementation,
        "text_config": run.llm_attn_implementation,
        "vision_config": run.vision_attn_implementation,
    }
    config.vlm_config._attn_implementation = vlm_attn
    config.vlm_config.attn_implementation = vlm_attn
    config.vlm_config.text_config._attn_implementation = run.llm_attn_implementation
    config.vlm_config.text_config.attn_implementation = run.llm_attn_implementation
    config.vlm_config.vision_config._attn_implementation = run.vision_attn_implementation
    config.vlm_config.vision_config.attn_implementation = run.vision_attn_implementation
    config.action_config._attn_implementation = run.action_attn_implementation
    config.action_config.attn_implementation = run.action_attn_implementation
    return config


def build_model(
    checkpoint: Path, run: Dm05RunConfig, device: torch.device | str, trainable: bool
) -> DM05ForConditionalGeneration:
    """Load a DM0.5 checkpoint with the run's widths on ``device``.

    Weights whose shapes differ from the run's model, the action projections of a checkpoint of another action
    width, are re-initialized; every other weight is loaded. ``trainable`` enables gradient checkpointing and freezes
    the token embedding, as OpenDM's training does; otherwise the model is left in eval mode.
    """
    config = model_config(checkpoint, run)
    dtype = MODEL_DTYPE if run.precision_policy == FP32_MIXED_PRECISION_POLICY else torch.bfloat16
    model, info = DM05ForConditionalGeneration.from_pretrained(
        checkpoint, config=config, dtype=dtype, ignore_mismatched_sizes=True, output_loading_info=True
    )
    mismatched = [key for key, *_ in info["mismatched_keys"]]
    assert all("action_in_proj" in key or "action_out_proj" in key for key in mismatched), mismatched
    assert not info["missing_keys"], f"Checkpoint misses weights: {info['missing_keys'][:5]}"
    if mismatched:
        logger.info("Re-initialized %s at action width %d", mismatched, run.action_dim)
    model.set_precision_policy(run.precision_policy)
    model.set_attention_implementation(
        llm_attn_implementation=run.llm_attn_implementation,
        vision_attn_implementation=run.vision_attn_implementation,
        action_attn_implementation=run.action_attn_implementation,
        bf16=run.precision_policy == BF16_MIXED_PRECISION_POLICY,
    )
    model.enable_gradient_checkpointing(vlm_gradient_checkpointing=trainable, ae_gradient_checkpointing=trainable)
    if trainable:
        model.freeze_vlm_embedding()
    if run.liger_kernel and torch.cuda.is_available():
        model._apply_liger_kernel()
    if run.precision_policy == FP32_MIXED_PRECISION_POLICY:
        model.to(dtype=MODEL_DTYPE)
        configure_fp32_precision_runtime()
    model.to(torch.device(device))
    if not trainable:
        model.eval()
    return model


def input_transforms(
    processor, norm_stats_path: Path, run: Dm05RunConfig, training: bool, device: torch.device | str | None = None
) -> Pipeline:
    """Return the transforms from a raw sample to model inputs.

    Images are padded to squares and resized without augmentation, as in OpenDM's RoboTwin 2.0 recipe. The
    normalized state is clipped to its quantile bounds. Training also normalizes the action targets without
    clipping, which preserves the tails of the delta actions, and pads them to the model width; serving moves the
    tensors to ``device``.
    """
    from opendm.data.transforms import ToDevice

    steps = [
        PixelTransform(NoAugmentationPipeline()),
        Normalize(str(norm_stats_path), ["state"], use_quantiles=True, clip_to_bounds=True),
    ]
    if training:
        steps.append(Normalize(str(norm_stats_path), ["action"], use_quantiles=True, clip_to_bounds=False))
    steps.append(
        ChatTokenization(
            processor,
            n_bins=run.n_bins,
            max_length=run.model_max_length,
            image_prompts=list(IMAGE_PROMPTS),
            add_state=True,
            is_history=False,
        )
    )
    if training:
        steps.append(PadAction(run.action_dim))
    else:
        steps.append(ToDevice(device))
    return Pipeline(steps)


def save_norm_stats(path: Path, state: _normalize.NormStats, action: _normalize.NormStats) -> None:
    """Write the statistics of the state and of the model's action targets under the D01 robot profile."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_normalize.serialize_norm_stats_file({ROBOT_TYPE: {"state": state, "action": action}}, ROBOT_TYPE))


class D01Dm05Policy:
    """Serve one checkpoint: raw observations in, absolute joint targets and base velocity commands out.

    With ``cuda_graph`` False the action expert runs eagerly. OpenDM's suffix CUDA Graphs are captured per prefix
    length bucket, and on a 48 GB RTX 4090 replaying a graph captured after one of a longer bucket has hit an
    illegal memory access.
    """

    def __init__(
        self,
        checkpoint: Path,
        run: Dm05RunConfig,
        device: torch.device | str,
        diffusion_steps: int = 10,
        cuda_graph: bool = False,
    ):
        self.run = run
        self.device = torch.device(device)
        self.diffusion_steps = diffusion_steps
        self.model = build_model(checkpoint, run, self.device, trainable=False)
        if not cuda_graph:
            self.model._can_use_suffix_graph = lambda initial_noise: False
        self.processor = AutoProcessor.from_pretrained(checkpoint, trust_remote_code=True)
        norm_stats_path = checkpoint / "norm_stats.json"
        self.transforms = input_transforms(self.processor, norm_stats_path, run, training=False, device=self.device)
        self.denormalize = Denormalize(str(norm_stats_path), ["action"], use_quantiles=True)
        dtype = self.model.model.action_in_proj.weight.dtype
        self.action_mask = torch.zeros((1, 1, run.action_dim), device=self.device, dtype=dtype)
        self.action_mask[..., : run.raw_action_dim] = 1.0
        self.delta_mask = run.delta_mask

    @torch.no_grad()
    def infer(self, sample: dict) -> np.ndarray:
        """Return the absolute joint targets, followed by the base velocity commands on the mobile tracks, predicted
        for a raw sample built by ``raw_sample``; the array has shape ``(action_horizon, raw_action_dim)``."""
        state = np.asarray(sample["state"][: self.run.raw_action_dim], dtype=np.float32)
        # Delta targets are relative to the current joints; absolute joints and base velocity commands are not.
        reference = np.where(self.delta_mask, state, np.float32(0.0))
        inputs = self.transforms(dict(sample))
        kwargs = {
            "input_ids": inputs["input_ids"],
            "attention_mask": inputs["attention_mask"],
            "pixel_values": inputs["pixel_values"],
            "token_type_ids": inputs["token_type_ids"],
            "diffusion_steps": self.diffusion_steps,
            "action_mask": self.action_mask,
        }
        if self.run.precision_policy == FP32_MIXED_PRECISION_POLICY:
            with dm05_autocast(self.device):
                actions = self.model.inference_action(**kwargs)
        else:
            actions = self.model.inference_action(**kwargs)
        outputs = actions.to(torch.float32).cpu().numpy()[0, :, : self.run.raw_action_dim]
        outputs = self.denormalize({"action": outputs, "meta_data": sample["meta_data"]})["action"]
        return outputs + reference[None, :]
