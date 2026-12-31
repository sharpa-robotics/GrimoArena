# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Assigned-GPU Phoenix inference from a strict standalone trained export."""

import json
import torch
from pathlib import Path

from phoenix_d01.gpu import require_gpu


def load_prompt_features(root):
    """Return the frozen T5 features of a ``precompute --text-only`` artifact, keyed by task instruction."""
    from phoenix_d01.cache import _check_text
    from phoenix_d01.contract import PROMPT_TEMPLATE, semantics
    from phoenix_d01.io import json_sha256, verify
    from phoenix_d01.text_features import TEXT_SCHEMA

    root = Path(root)
    marker = verify(root, TEXT_SCHEMA)
    contract = json.loads((root / "contract.json").read_text())
    if marker.get("contract_sha256") != json_sha256(contract) or contract.get("semantics") != semantics():
        raise ValueError("Text feature contract mismatch")
    if contract["prompt_template"] != PROMPT_TEMPLATE or contract["encoder_autocast"] != "disabled":
        raise ValueError("Text features were encoded with another prompt path")
    features = {}
    for instruction in contract["instructions"]:
        path = root / "text" / (json_sha256(instruction) + ".pt")
        features[instruction] = torch.load(path, map_location="cpu", weights_only=True)
        _check_text(features[instruction])
    return features


class PhoenixBackend:
    """Run a trained export.

    With ``text_features`` the T5 encoder is not loaded: prompts come from the features used in training, and an
    instruction outside them raises. This saves 11 GB, which the simulator needs when it shares the GPU.
    """

    def __init__(self, export, upstream_root, device="cuda:0", *, denoise_steps=10, seed=42, text_features=None):
        require_gpu(device)
        if type(denoise_steps) is not int or denoise_steps < 1:
            raise ValueError("Positive denoising steps required")
        from phoenix_d01.artifacts import read_export, restore_export
        from phoenix_d01.d01_policy import build_d01_model

        self.metadata = read_export(export)
        self.text = None if text_features is None else load_prompt_features(text_features)
        self.model = build_d01_model(
            Path(export) / "core.json", upstream_root, device=device, load_text_encoder=self.text is None
        )
        restore_export(self.model, export)
        self.model.eval()
        # Autocast caches a BF16 copy of every FP32 weight that requires grad for the whole forward (+11 GB peak).
        # Frozen weights are cast per operation instead, with identical results.
        self.model.requires_grad_(False)
        self.steps, self.seed = denoise_steps, seed

    def prompt_inputs(self, instruction):
        """Return the prompt arguments of ``infer_frame_joint_window`` for one task instruction."""
        from phoenix_d01.contract import PROMPT_TEMPLATE

        if self.text is None:
            return dict(prompt=PROMPT_TEMPLATE.format(task=instruction))
        if instruction not in self.text:
            raise KeyError(f"No prompt features for instruction {instruction!r}")
        device = self.model.device
        return dict(prompt=None, **{key: value.to(device) for key, value in self.text[instruction].items()})

    @torch.inference_mode()
    def predict(self, images, proprio, instruction):
        from phoenix_d01.contract import MODEL_DIM, NATIVE_DIM
        from wam.inference.frame_joint import infer_frame_joint_window

        device = self.model.device
        pad = (torch.arange(MODEL_DIM, device=device) >= NATIVE_DIM).unsqueeze(0)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            value = infer_frame_joint_window(
                self.model,
                **self.prompt_inputs(instruction),
                input_image=images,
                num_frames=9,
                action_horizon=32,
                proprio=proprio,
                num_inference_steps=self.steps,
                seed=self.seed,
                video_layout="latent_horizontal",
                video_view_names="main|left|right",
                camera_is_pad=torch.zeros((1, 3), dtype=torch.bool, device=device),
                action_dim_is_pad=pad,
                proprio_dim_is_pad=pad,
                embodiment_ids=torch.tensor([19], device=device),
                decode_video=False,
            )
        return value["action"].detach().cpu().float().numpy()
