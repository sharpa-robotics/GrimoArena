# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""openpi transforms, model construction and run settings for pi0 and pi0.5 on the D01 benchmark tracks.

Raw samples, from training data and from ObsFrames alike, are dicts with keys
``observation/image/<camera key>`` (HWC uint8 RGB), ``observation/state`` (66 joints; the mobile track appends
the 3 measured base velocities and the tactile tracks the 60 tactile values), ``prompt`` and, during training,
``actions`` (H, 66), or (H, 69) on the mobile track with the commanded base velocity last. Joint targets are
modelled as deltas from the current joint state, except the run's ``absolute_parts``; base velocity commands stay
absolute. pi0 feeds the state to the action expert through a linear projection; pi0.5 quantile-normalizes it,
discretizes it into 256 bins and writes it into the prompt.
"""

from __future__ import annotations

import dataclasses
import json
import numpy as np
import torch
from pathlib import Path

from openpi import transforms as _transforms
from openpi.models import pi0_config
from openpi.models import tokenizer as _tokenizer
from openpi.models_pytorch.pi0_pytorch import PI0Pytorch
from openpi.training import config as _config
from openpi.training import optimizer as _optimizer
from PIL import Image

from sharpa_policy_protocol.spec import CAM_HEAD, CAM_LEFT_WRIST, CAM_RIGHT_WRIST, D01, interface_for_track

# openpi image slots filled by each benchmark camera.
IMAGE_SLOTS = {
    "base_0_rgb": CAM_HEAD,
    "left_wrist_0_rgb": CAM_LEFT_WRIST,
    "right_wrist_0_rgb": CAM_RIGHT_WRIST,
}


def raw_sample(
    images: dict[str, np.ndarray], state: np.ndarray, prompt: str, actions: np.ndarray | None = None
) -> dict:
    """Build the raw sample consumed by ``D01Inputs``.

    Args:
        images: RGB images keyed by benchmark camera key.
        state: Joint state, followed by the tactile vector on the tactile tracks.
        prompt: Language instruction.
        actions: Absolute joint targets, followed by base velocity commands on the mobile track, during training.
    """
    sample = {f"observation/image/{key}": image for key, image in images.items()}
    sample["observation/state"] = np.asarray(state, dtype=np.float32)
    sample["prompt"] = prompt
    if actions is not None:
        sample["actions"] = np.asarray(actions, dtype=np.float32)
    return sample


def _stretch_to_square(image: np.ndarray) -> np.ndarray:
    """Resize a non-square image to a square of its longer side with bicubic filtering, without padding."""
    height, width = image.shape[:2]
    if height == width:
        return image
    side = max(height, width)
    return np.asarray(Image.fromarray(image).resize((side, side), resample=Image.Resampling.BICUBIC))


@dataclasses.dataclass(frozen=True)
class D01Inputs(_transforms.DataTransformFn):
    """Map a raw D01 sample to openpi's image slots, state, actions and prompt.

    By default images are stretched to squares, so the later 224x224 resize adds no padding; with
    ``stretch_images`` False the resize pads them instead, as openpi does.
    """

    state_dim: int
    """Length of the raw state: the joints, plus the tactile vector on the tactile tracks."""

    stretch_images: bool = True

    def __call__(self, data: dict) -> dict:
        state = np.asarray(data["observation/state"], dtype=np.float32)
        assert state.shape == (self.state_dim,), f"Expected state ({self.state_dim},), got {state.shape}"
        images = {slot: np.asarray(data[f"observation/image/{camera}"]) for slot, camera in IMAGE_SLOTS.items()}
        inputs = {
            "state": state,
            "image": {
                slot: _stretch_to_square(image) if self.stretch_images else image for slot, image in images.items()
            },
            "image_mask": {slot: np.True_ for slot in IMAGE_SLOTS},
        }
        if "actions" in data:
            inputs["actions"] = np.asarray(data["actions"], dtype=np.float32)
        if "prompt" in data:
            inputs["prompt"] = data["prompt"]
        return inputs


@dataclasses.dataclass(frozen=True)
class D01Outputs(_transforms.DataTransformFn):
    """Drop the padding the model adds beyond the track's action dimensions."""

    action_dim: int
    """Unpadded action length of the track."""

    def __call__(self, data: dict) -> dict:
        return {"actions": np.asarray(data["actions"][:, : self.action_dim])}


@dataclasses.dataclass(frozen=True)
class ClipNormalizedState(_transforms.DataTransformFn):
    """Clip normalized state entries from ``start`` on to ``[-limit, limit]``; a no-op when ``limit`` is None."""

    start: int
    limit: float | None

    def __call__(self, data: dict) -> dict:
        if self.limit is not None and data["state"].shape[-1] > self.start:
            data["state"] = data["state"].copy()
            data["state"][..., self.start :] = np.clip(data["state"][..., self.start :], -self.limit, self.limit)
        return data


@dataclasses.dataclass(frozen=True)
class PadStateAndActions(_transforms.DataTransformFn):
    """Zero-pad the state and the actions to separate model widths."""

    state_dim: int
    action_dim: int

    def __call__(self, data: dict) -> dict:
        data["state"] = _transforms.pad_to_dim(data["state"], self.state_dim, axis=-1)
        if "actions" in data:
            data["actions"] = _transforms.pad_to_dim(data["actions"], self.action_dim, axis=-1)
        return data


@dataclasses.dataclass
class Pi0RunConfig:
    """Training settings saved as ``pi0_run.json`` in the run directory and reused for serving."""

    track: str = "core"
    """Benchmark track; ``mobile_tactile`` appends the fingertip force/torque vector to the state and ``mobile`` adds
    the base velocity to state and action."""

    action_horizon: int = 50
    action_dim: int = 72
    """Padded model action width; at least the track's action length (66, or 69 on the mobile track)."""

    model_state_dim: int = 72
    """Padded model state width; at least the raw state length of the track."""

    absolute_parts: tuple[str, ...] = ()
    """Joint parts predicted as absolute targets; the other joints are deltas from the current state and base
    velocity commands are always absolute."""

    pad_images: bool = False
    """Pad images to squares in the 224x224 resize, as openpi does, instead of stretching them first."""

    tactile_clip: float | None = 5.0
    """Bound on the normalized tactile values, in standard deviations; None disables clipping. pi0.5 instead
    clips the whole quantile-normalized state to [-1, 1] before discretizing it."""

    pi05: bool = False
    """Train pi0.5 instead of pi0."""

    max_token_len: int | None = None
    """Prompt length in tokens; None takes openpi's default (48 for pi0, 200 for pi0.5). The pi0.5 prompt holds
    the discretized state: about 270 tokens on the core track; the 60 tactile values add about 130."""

    full_chunks_only: bool = True
    """Train only on rows whose whole action chunk lies inside the episode."""

    batch_size: int = 256
    """Global batch size across all GPUs."""

    num_train_steps: int = 60_000
    peak_lr: float = 2.5e-5
    warmup_steps: int = 1_000
    decay_steps: int | None = None
    """Step at which the cosine decay reaches decay_lr and stays; None decays over all of num_train_steps."""

    decay_lr: float | None = None
    """Final learning rate of the cosine decay; None takes a tenth of peak_lr."""

    ema_decay: float | None = 0.99
    """Decay of the exponential moving average of the weights served for inference; None disables it."""

    num_workers: int = 8
    save_interval: int = 5_000
    log_interval: int = 10
    seed: int = 42

    @property
    def asset_id(self) -> str:
        return f"d01_{self.track}"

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
        (run_dir / "pi0_run.json").write_text(json.dumps(dataclasses.asdict(self), indent=2) + "\n")

    @classmethod
    def from_json(cls, path: Path) -> Pi0RunConfig:
        fields = json.loads(Path(path).read_text())
        fields["absolute_parts"] = tuple(fields.get("absolute_parts", ()))
        return cls(**fields)

    @classmethod
    def load(cls, run_dir: Path) -> Pi0RunConfig:
        return cls.from_json(run_dir / "pi0_run.json")


@dataclasses.dataclass(frozen=True)
class D01DataConfig(_config.DataConfigFactory):
    """D01 data transforms with delta joint actions and pi0 model transforms with separate state padding."""

    run: Pi0RunConfig = dataclasses.field(default_factory=Pi0RunConfig)

    def create(self, assets_dirs: Path, model_config) -> _config.DataConfig:
        # Joint targets become deltas from the joint state, except absolute_parts; base velocity commands keep
        # absolute values.
        mask = tuple(bool(value) for value in self.run.delta_mask)
        if self.run.pi05:
            # pi0.5 discretizes every state entry over [-1, 1].
            clip_state = ClipNormalizedState(0, 1.0)
        else:
            clip_state = ClipNormalizedState(self.run.raw_action_dim, self.run.tactile_clip)
        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            data_transforms=_transforms.Group(
                inputs=[
                    D01Inputs(self.run.raw_state_dim, stretch_images=not self.run.pad_images),
                    _transforms.DeltaActions(mask),
                ],
                outputs=[_transforms.AbsoluteActions(mask), D01Outputs(self.run.raw_action_dim)],
            ),
            model_transforms=_transforms.Group(
                inputs=[
                    _transforms.ResizeImages(224, 224),
                    clip_state,
                    _transforms.TokenizePrompt(
                        _tokenizer.PaligemmaTokenizer(model_config.max_token_len),
                        discrete_state_input=model_config.discrete_state_input,
                    ),
                    PadStateAndActions(self.run.model_state_dim, self.run.action_dim),
                ]
            ),
        )


def make_train_config(run_dir: Path, run: Pi0RunConfig) -> _config.TrainConfig:
    """Return the openpi TrainConfig of a run; norm stats live in ``<run_dir>/assets/<asset_id>``."""
    assert run.action_dim >= run.raw_action_dim, f"action_dim must be at least {run.raw_action_dim}"
    assert run.model_state_dim >= run.raw_state_dim, f"model_state_dim must be at least {run.raw_state_dim}"
    return _config.TrainConfig(
        name=f"{'pi05' if run.pi05 else 'pi0'}_{run.asset_id}",
        exp_name=run_dir.name,
        model=pi0_config.Pi0Config(
            action_dim=run.action_dim,
            action_horizon=run.action_horizon,
            pi05=run.pi05,
            max_token_len=run.max_token_len,
        ),
        data=D01DataConfig(
            repo_id=run.asset_id,
            assets=_config.AssetsConfig(assets_dir=str(run_dir / "assets"), asset_id=run.asset_id),
            run=run,
        ),
        pytorch_training_precision="bfloat16",
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=run.warmup_steps,
            peak_lr=run.peak_lr,
            decay_steps=run.decay_steps or run.num_train_steps,
            decay_lr=run.peak_lr / 10 if run.decay_lr is None else run.decay_lr,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        assets_base_dir=str(run_dir / "assets"),
        checkpoint_base_dir=str(run_dir.parent),
        batch_size=run.batch_size,
        num_workers=run.num_workers,
        num_train_steps=run.num_train_steps,
        save_interval=run.save_interval,
        seed=run.seed,
        wandb_enabled=False,
    )


def build_model(model_config: pi0_config.Pi0Config, run: Pi0RunConfig, device: torch.device | str) -> PI0Pytorch:
    """Create PI0Pytorch directly on ``device``, with a state projection of width ``run.model_state_dim``.

    openpi sizes the state projection by the action width; a wider state, such as joints plus tactile,
    gets its own projection so that the action head and its loss stay identical across tracks. pi0.5 has no
    state projection.
    """
    with torch.device(device):
        model = PI0Pytorch(model_config)
        if not model_config.pi05 and run.model_state_dim != model_config.action_dim:
            old = model.state_proj
            model.state_proj = torch.nn.Linear(run.model_state_dim, old.out_features, dtype=old.weight.dtype)
    return model
