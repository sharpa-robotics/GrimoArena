# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Batch the pinned FastWAM action path without changing weights or sample noise."""

import hashlib
import json
import numpy as np
import time
import torch
from pathlib import Path

from .spec import CAMERAS, DEFAULT_PROMPT
from .torch_data import pack_rgb_native


@torch.inference_mode()
def infer_action_batch(
    model,
    images,
    proprio,
    context,
    mask,
    *,
    seeds,
    horizon=32,
    inference_steps=10,
    compile_action=False,
    vae_batch_size=None,
):
    """Return [B,H,D], with each sample using its own reproducible noise generator."""
    batch = images.shape[0]
    if images.ndim != 4 or images.shape[1] != 3 or batch != len(seeds):
        raise ValueError("Expected images[B,3,H,W] and one seed per sample")
    if proprio.shape != (batch, model.proprio_dim):
        raise ValueError("Proprio batch/dimension mismatch")
    if context.shape[0] != batch or mask.shape != context.shape[:2]:
        raise ValueError("Text context batch mismatch")
    if model.video_expert.video_attention_mask_mode != "first_frame_causal":
        raise ValueError("Only the pinned first-frame causal FastWAM is supported")
    if images.shape[-1] % 16 or images.shape[-2] % 16:
        raise ValueError("Image dimensions must be multiples of 16")
    dtype, device = model.torch_dtype, model.device
    # Independent CPU generators preserve the native B=1 noise for EVERY sample.
    noise = [
        torch.randn(
            (1, horizon, model.action_expert.action_dim),
            generator=torch.Generator(device="cpu").manual_seed(int(seed)),
            device="cpu",
            dtype=torch.float32,
        )
        for seed in seeds
    ]
    actions = torch.cat(noise).to(device=device, dtype=dtype)
    images = images.to(device=device, dtype=dtype)
    vae_batch_size = vae_batch_size or batch
    latents = torch.cat(
        [model.vae.model.encode(part.unsqueeze(2), model.vae.scale) for part in images.split(vae_batch_size)]
    )
    context = context.to(device=device, dtype=dtype)
    mask = mask.to(device=device, dtype=torch.bool)
    context, mask = model._append_proprio_to_context(context, mask, proprio.to(device=device, dtype=dtype))
    prepared = model.video_expert.prepare(
        x=latents,
        timestep=torch.zeros(batch, device=device, dtype=dtype),
        context=context,
        context_mask=mask,
        action=None,
        fuse_vae_embedding_in_latents=bool(model.video_expert.fuse_vae_embedding_in_latents),
    )
    tokens, _, modulation, video_context, video_mask, freqs, _, _, _, per_frame = prepared
    length = tokens.shape[1]
    attention = model._build_mot_attention_mask(
        video_seq_len=length,
        action_seq_len=horizon,
        video_tokens_per_frame=per_frame,
        device=device,
    )
    prefill = model.mot.prefill_video_cache_tensor  # codespell:ignore mot
    denoise = model._denoise_action_with_video_cache
    if compile_action:
        if not hasattr(model, "_batch_prefill"):
            model._batch_prefill = torch.compile(prefill, mode="reduce-overhead", fullgraph=True)
            model._batch_denoise = torch.compile(denoise, mode="reduce-overhead", fullgraph=True)
        prefill, denoise = model._batch_prefill, model._batch_denoise
        torch.compiler.cudagraph_mark_step_begin()
    cache_k, cache_v = prefill(
        video_tokens=tokens,
        video_freqs=freqs,
        video_t_mod=modulation,
        video_context=video_context,
        video_context_mask=video_mask,
        video_attention_mask=attention[:length, :length],
    )
    if compile_action:
        cache_k, cache_v = [x.clone() for x in cache_k], [x.clone() for x in cache_v]
    timesteps, deltas = model.infer_action_scheduler.build_inference_schedule(
        num_inference_steps=inference_steps,
        device=device,
        dtype=dtype,
        shift_override=1.0,
    )
    for timestep, delta in zip(timesteps, deltas):
        if compile_action:
            torch.compiler.cudagraph_mark_step_begin()
        prediction = denoise(
            latents_action=actions,
            timestep_action=timestep.unsqueeze(0).to(dtype=dtype, device=device),
            context=context,
            context_mask=mask,
            video_cache_k=cache_k,
            video_cache_v=cache_v,
            action_attention_mask=attention[length:, :],
        )
        actions = model.infer_action_scheduler.step(prediction, delta, actions)
    return actions.detach().float().cpu()


class BatchedFastWAMBackend:
    """Cache immutable prompts and microbatch independent environment observations."""

    def __init__(
        self,
        model,
        *,
        text_cache,
        horizon=32,
        inference_steps=10,
        seed=42,
        batch_size=1,
        compile_action=False,
        metrics_file=None,
        vae_batch_size=None,
    ):
        if batch_size < 1 or seed is None:
            raise ValueError("Positive batch size and explicit model seed are required")
        self.model, self.text_cache = model, Path(text_cache)
        self.horizon, self.inference_steps = horizon, inference_steps
        self.seed, self.batch_size = int(seed), int(batch_size)
        self.compile_action, self.metrics_file = compile_action, metrics_file
        self.vae_batch_size = vae_batch_size
        self.contexts = {}

    def context(self, instruction):
        prompt = DEFAULT_PROMPT.format(task=instruction)
        if prompt not in self.contexts:
            name = hashlib.sha256(prompt.encode()).hexdigest() + ".t5_len128.wan22ti2v5b.pt"
            cache = torch.load(self.text_cache / name, map_location="cpu", weights_only=True)
            context, mask = cache["context"].clone(), cache["mask"].bool()
            if context.shape != (128, 4096) or mask.shape != (128,) or not torch.isfinite(context).all():
                raise ValueError("Invalid cached text embedding")
            context[~mask] = 0
            self.contexts[prompt] = context, torch.ones_like(mask)
        return self.contexts[prompt]

    def predict(self, frame, normalized_state):
        return self.predict_batch([frame], normalized_state[None])[0]

    def predict_batch(self, frames, normalized_states):
        results = []
        for start in range(0, len(frames), self.batch_size):
            part = frames[start : start + self.batch_size]
            started = time.perf_counter()
            images = (
                pack_rgb_native(
                    {c["key"]: np.stack([frame["vision"][c["key"]]["color"] for frame in part]) for c in CAMERAS}
                )
                .permute(1, 0, 2, 3)
                .contiguous()
            )
            text = [self.context(frame["instruction"]) for frame in part]
            output = infer_action_batch(
                self.model,
                images,
                torch.as_tensor(normalized_states[start : start + len(part)]),
                torch.stack([x[0] for x in text]),
                torch.stack([x[1] for x in text]),
                seeds=[self.seed] * len(part),
                horizon=self.horizon,
                inference_steps=self.inference_steps,
                compile_action=self.compile_action,
                vae_batch_size=self.vae_batch_size,
            )
            results.append(output.numpy())
            if self.metrics_file:
                with open(self.metrics_file, "a") as stream:
                    stream.write(
                        json.dumps({
                            "time": time.time(),
                            "batch": len(part),
                            "seconds": time.perf_counter() - started,
                            "model_seed": self.seed,
                        })
                        + "\n"
                    )
        return np.concatenate(results)
