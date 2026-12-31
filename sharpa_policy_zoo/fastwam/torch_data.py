# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Optional Torch data bridge; no FastWAM model imports or construction occur here."""

import hashlib
import numpy as np
import torch
from pathlib import Path
from torchvision.transforms import InterpolationMode
from torchvision.transforms.functional import resize
from types import SimpleNamespace

from .data import NumericDataset
from .spec import CAMERAS


def pack_rgb_native(images):
    """Apply the pinned RoboTwin tensor resizing and mosaic operations to D01 RGB clips."""
    views = []
    for camera in CAMERAS:
        array = np.asarray(images[camera["key"]])
        if array.ndim != 4 or array.shape[1:] != (camera["height"], camera["width"], 3) or array.dtype != np.uint8:
            raise ValueError(f"Expected T x H x W x 3 RGB for {camera['key']}")
        tensor = torch.from_numpy(array.copy()).permute(0, 3, 1, 2).float() / 255.0
        views.append(
            resize(
                tensor,
                [240, 320],
                interpolation=InterpolationMode.BILINEAR,
                antialias=True,
            )
        )
    top = resize(views[0], [256, 320], interpolation=InterpolationMode.BILINEAR, antialias=True)
    left = resize(views[1], [128, 160], interpolation=InterpolationMode.BILINEAR, antialias=True)
    right = resize(views[2], [128, 160], interpolation=InterpolationMode.BILINEAR, antialias=True)
    video = torch.cat([top, torch.cat([left, right], dim=-1)], dim=-2)
    return ((video - 0.5) / 0.5).permute(1, 0, 2, 3).contiguous()


class _SinglePartMerger:
    def backward(self, batch):
        return {key: {"default": value} for key, value in batch.items()}

    def forward(self, batch):
        return {key: value["default"] for key, value in batch.items()}


class _EvalNormalizer:
    def __init__(self, normalization):
        self.normalization = normalization

    def backward(self, batch):
        return {
            key: {"default": torch.from_numpy(self.normalization.backward(key, value["default"].numpy()))}
            for key, value in batch.items()
        }


class D01Dataset(torch.utils.data.Dataset):
    """Supply the exact tensor-key contract consumed by FastWAM's trainer.

    The `lerobot_dataset.processor` member is only an upstream evaluation compatibility
    facade for de-normalization. This dataset reads original H5 and is not LeRobot.
    """

    def __init__(
        self,
        manifest_path,
        split,
        pretrained_norm_stats,
        *,
        data_root=None,
        horizon=32,
        video_stride=4,
        full_chunks_only=False,
        track="core",
        text_mode="cache",
        text_embedding_cache_dir=None,
        context_len=128,
        processor=None,
        latent_cache_dir=None,
        latent_cache_sha256=None,
    ):
        if text_mode not in ("cache", "prompt"):
            raise ValueError("text_mode must be cache or prompt")
        self.numeric = NumericDataset(
            manifest_path,
            split,
            pretrained_norm_stats,
            data_root=data_root,
            horizon=horizon,
            video_stride=video_stride,
            full_chunks_only=full_chunks_only,
            track=track,
        )
        if self.numeric.normalization is None:
            raise ValueError("Precomputed train-only normalization is required")
        self.latent_cache = None
        if latent_cache_dir is not None:
            if split != "train":
                raise ValueError("VAE caching is for training; native validation requires RGB")
            from .vae_cache import VAECache

            self.latent_cache = VAECache(latent_cache_dir, self.numeric, pretrained_norm_stats, latent_cache_sha256)
        elif latent_cache_sha256 is not None:
            raise ValueError("A VAE cache binding requires a cache directory")
        if processor is not None and any(
            processor.get(key) != self.numeric.dim for key in ("action_output_dim", "proprio_output_dim")
        ):
            raise ValueError("Processor dimensions differ from the selected track")
        self.text_mode = text_mode
        self.text_embedding_cache_dir = text_embedding_cache_dir
        self.context_len = int(context_len)
        if self.context_len != 128:
            raise ValueError("The pinned FastWAM task uses context_len=128")
        self.lerobot_dataset = SimpleNamespace(
            processor=SimpleNamespace(
                shape_meta={key: [{"key": "default", "shape": self.numeric.dim}] for key in ("action", "state")},
                action_state_merger=_SinglePartMerger(),
                normalizer=_EvalNormalizer(self.numeric.normalization),
            )
        )

    def __len__(self):
        return len(self.numeric)

    def __getitem__(self, index):
        item = self.numeric.window(index)
        sample = {
            key: torch.from_numpy(item[key].copy())
            for key in (
                "action",
                "proprio",
                "action_is_pad",
                "image_is_pad",
                "proprio_is_pad",
            )
        }
        if self.latent_cache is not None:
            sample["input_latents"] = self.latent_cache[index if index >= 0 else len(self) + index]
        else:
            episode = self.numeric.episodes[item["episode_index"]]
            images = {
                camera["key"]: np.stack([episode.image(camera["key"], int(r)) for r in item["image_rows"]])
                for camera in CAMERAS
            }
            sample["video"] = pack_rgb_native(images)
        sample["prompt"] = item["prompt"]
        if self.text_mode == "cache":
            if not self.text_embedding_cache_dir:
                raise ValueError("Text cache directory is required")
            name = hashlib.sha256(item["prompt"].encode()).hexdigest() + f".t5_len{self.context_len}.wan22ti2v5b.pt"
            payload = torch.load(
                Path(self.text_embedding_cache_dir) / name,
                map_location="cpu",
                weights_only=True,
            )
            context, mask = payload["context"], payload["mask"].bool()
            if (
                context.shape != (self.context_len, 4096)
                or mask.shape != (self.context_len,)
                or not torch.isfinite(context).all()
            ):
                raise ValueError("Invalid T5 cache shape or non-finite values")
            context = context.clone()
            context[~mask] = 0
            sample["context"] = context
            # Match Wan/FastWAM: zero padded embeddings, but attend over all context positions.
            sample["context_mask"] = torch.ones_like(mask)
        return sample

    def close(self):
        self.numeric.close()


class FastWAMBackend:
    """Action inference for an already constructed core/mobile FastWAM model."""

    def __init__(self, model, *, text_cache=None, horizon=32, inference_steps=10, seed=None):
        self.model = model
        self.text_cache = text_cache
        self.horizon = horizon
        self.inference_steps = int(inference_steps)
        self.seed = seed
        if self.inference_steps < 1:
            raise ValueError("inference_steps must be positive")

    def predict(self, frame, normalized_state):
        from .spec import DEFAULT_PROMPT

        images = {c["key"]: frame["vision"][c["key"]]["color"][None] for c in CAMERAS}
        image = pack_rgb_native(images)[:, 0].unsqueeze(0)
        prompt = DEFAULT_PROMPT.format(task=frame["instruction"])
        kwargs = {
            "prompt": prompt,
            "input_image": image,
            "proprio": torch.from_numpy(normalized_state),
            "action_horizon": self.horizon,
            "num_inference_steps": self.inference_steps,
            "seed": self.seed,
            "sigma_shift": 1.0,
            "compile_action_infer": False,
            "text_cfg_scale": 1.0,
            "tiled": False,
        }
        if self.text_cache is not None:
            name = hashlib.sha256(prompt.encode()).hexdigest() + ".t5_len128.wan22ti2v5b.pt"
            cache = torch.load(Path(self.text_cache) / name, map_location="cpu", weights_only=True)
            context, mask = cache["context"].clone(), cache["mask"].bool()
            if context.shape != (128, 4096) or mask.shape != (128,) or not torch.isfinite(context).all():
                raise ValueError("Invalid inference text cache")
            context[~mask] = 0
            kwargs.update(prompt=None, context=context, context_mask=torch.ones_like(mask))
        with torch.inference_mode():
            return self.model.infer_action(**kwargs)["action"].detach().float().cpu().numpy()
