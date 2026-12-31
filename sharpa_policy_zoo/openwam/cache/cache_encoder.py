# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Run the frozen Wan 2.2 TI2V Foundation encoders used by OpenWAM training."""

import numpy as np
import torch
import yaml
from pathlib import Path

from openwam.model.video_backbone.wan import encode
from openwam.model.video_backbone.wan.models.text_encoder import HuggingfaceTokenizer, WanTextEncoder
from openwam.model.video_backbone.wan.models.vae import WanVideoVAE38
from openwam.model.video_backbone.wan.variants.ti2v import TI2VVariant
from PIL import Image
from safetensors import safe_open


def _load_component(checkpoint, name, module, device):
    prefix = f"video_backbone.{name}."
    with safe_open(checkpoint, framework="pt", device="cpu") as source:
        tensors = {
            key[len(prefix) :]: source.get_tensor(key).to(device=device, dtype=torch.bfloat16)
            for key in source.keys()
            if key.startswith(prefix)
        }
    module.load_state_dict(tensors, strict=True, assign=True)
    return module.eval().requires_grad_(False)


class FoundationCacheEncoder:
    def __init__(self, weights_dir: Path, device, *, load_text=True, load_video=True):
        self.device = torch.device(device)
        self._video_inputs = {}
        weights_dir = Path(weights_dir)
        checkpoints = sorted(weights_dir.glob("checkpoint_step_*.safetensors"))
        if len(checkpoints) != 1:
            raise ValueError(f"Expected one Foundation checkpoint in {weights_dir}, found {checkpoints}")
        backbone = yaml.safe_load((weights_dir / "config.yaml").read_text())["model"]["video_backbone"]
        if backbone["name"] != "wan22_ti2v_5b" or backbone["encoder"]["name"] != "wan22_vae":
            raise ValueError(f"Expected a Wan 2.2 TI2V Foundation checkpoint in {weights_dir}")
        components = {spec["attr"]: spec.get("extra_kwargs", {}) for spec in backbone["components"]}
        if load_video:
            # Wan's normalization constants are plain CPU tensors, outside the state dict.
            vae = WanVideoVAE38(**components["vae"])
            self.vae = _load_component(checkpoints[0], "vae", vae, self.device)
        if load_text:
            with torch.device("meta"):
                text_encoder = WanTextEncoder(**components["text_encoder"])
            self.text_encoder = _load_component(checkpoints[0], "text_encoder", text_encoder, self.device)
            tokenizer = backbone["tokenizer"]
            self.tokenizer = HuggingfaceTokenizer(
                str(weights_dir / tokenizer["subdir"]), local_files_only=True, **tokenizer["kwargs"]
            )

    @torch.inference_mode()
    def encode_text(self, prompts: list[str]) -> dict[str, torch.Tensor]:
        context, lengths = encode.encode_text(
            prompts, tokenizer=self.tokenizer, text_encoder=self.text_encoder, device=self.device
        )
        return {"context": context.cpu(), "seq_lens": lengths.cpu()}

    @torch.inference_mode()
    def encode_video(self, clips: list[list[Image.Image] | torch.Tensor]) -> dict[str, torch.Tensor]:
        """Use the official training pixel range, VAE and clean-first-latent conditioning."""
        uint8_clips = []
        for clip in clips:
            if isinstance(clip, torch.Tensor):
                pixels = clip
            else:
                pixels = torch.from_numpy(np.stack([np.asarray(frame) for frame in clip]))
            if pixels.dtype != torch.uint8 or pixels.ndim != 4 or pixels.shape[-1] != 3:
                raise ValueError("Expected a (T, H, W, 3) uint8 RGB clip")
            uint8_clips.append(pixels)
        frames = encode.preprocess_video(uint8_clips, dtype=torch.bfloat16, device=self.device)
        shape = tuple(frames.shape)
        if shape not in self._video_inputs:
            self._video_inputs[shape] = torch.empty_like(frames)
        pixels = self._video_inputs[shape]
        pixels.copy_(frames)
        latents = encode.encode_video(pixels, vae=self.vae)
        ref_images = [clip[0] for clip in clips]
        conditioning = TI2VVariant().build_train_conditioning(None, input_latents=latents, ref_images=ref_images)
        return {"input_latents": latents.cpu(), "first_frame_latents": conditioning["first_frame_latents"].cpu()}
