# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Batched TouchWAM VAT generation for serving several environments in one denoising loop.

TouchWAM's generate_three_stream accepts one observation, so 10 environments would need 10 full denoising loops per
action chunk. Here the cheap per-observation preparation (text and
first-frame VAE encoding, tactile encoder, initial noise drawn from each request's own seed) is done exactly as
generate_three_stream does it, one observation at a time; the results are stacked on the batch axis and the
expensive denoising loop runs once for the whole batch through the same model forward (and its CUDA-graph wrapper,
which keys graphs by input shape). With batch size 1 the computation equals generate_three_stream's.

Supported here: the serving case only (actions + tactile, cfg_scale 1, no action prefix, no DiT/VACE cache,
no video decoding). The TouchWAM library itself is not modified.
"""

import torch


def _stack(items, path="shared"):
    """Stack per-request trees on the leading axis: tensors with batch 1 are concatenated, everything else must match."""
    first = items[0]
    if isinstance(first, torch.Tensor):
        if first.dim() > 0 and first.shape[0] == 1:
            return torch.cat(items, 0)
        if not all(torch.equal(x, first) for x in items[1:]):
            raise ValueError(f"{path}: per-request tensors without a batch axis differ")
        return first
    if isinstance(first, dict):
        if any(set(x) != set(first) for x in items[1:]):
            raise ValueError(f"{path}: per-request keys differ")
        return {k: _stack([x[k] for x in items], f"{path}.{k}") for k in first}
    if isinstance(first, (tuple, list)):
        out = [_stack([x[i] for x in items], f"{path}[{i}]") for i in range(len(first))]
        return type(first)(out) if isinstance(first, tuple) else out
    if not all(x == first for x in items[1:]):
        raise ValueError(f"{path}: per-request values differ")
    return first


def _prepare_one(
    model,
    prompt,
    first_frame,
    proprio,
    touch,
    seed,
    *,
    num_frames,
    action_num_frames,
    height,
    width,
    num_inference_steps,
    shift,
    prompt_embed_cache,
):
    """generate_three_stream's per-request setup for VAT serving (same calls, same order, same RNG)."""
    device, dtype, vb = model.device, model.dtype, model.video_backbone
    shared = vb.preprocess_input_for_inference(
        prompt=prompt,
        vace_video=None,
        first_frame_image=[first_frame],
        num_frames=num_frames,
        height=height,
        width=width,
        seed=seed,
        num_inference_steps=num_inference_steps,
        shift=shift,
        tiled=False,
        vace_cache=None,
        prompt_embed_cache=prompt_embed_cache,
        cfg_scale=1.0,
        cfg_merge=False,
    )
    if shared["latents"].shape[0] != 1:
        raise ValueError("expected one observation per request")
    ref = shared.get("first_frame_latents")
    if ref is not None:
        shared["latents"] = shared["latents"].clone()
        shared["latents"][:, :, : ref.shape[2]] = ref
    if model.uses_proprioception:
        shared["proprio"] = torch.as_tensor(proprio, device=device, dtype=dtype).reshape(1, -1)
    codec_options = {"tactile_codec": touch["tactile_codec"]} if touch.get("tactile_codec") is not None else {}
    codec_options.update(
        observation_maps=touch.get("tactile_observation_maps"),
        observation_spatial_valid=touch.get("tactile_observation_spatial_valid"),
        encoder_ids=touch.get("tactile_encoder_ids"),
    )
    history, future_valid, token_valid = model.prepare_tactile_generation(
        touch["tactile_maps"],
        touch["tactile_valid"],
        region_ids=touch["tactile_region_ids"],
        layout_present=touch["tactile_layout_present"],
        query_mask=touch["tactile_query_mask"],
        spatial_valid=touch["tactile_spatial_valid"],
        sensor_ids=touch["tactile_sensor_ids"],
        palm_mode=None,
        **codec_options,
    )
    shared["touch_condition"] = history
    shared["tactile_future_valid"] = token_valid
    actions = torch.randn(
        1,
        action_num_frames - 1,
        model.action_dim,
        device=device,
        dtype=dtype,
        generator=torch.Generator(device=device).manual_seed(seed),
    )
    noise = model.sample_tactile_noise(history, token_valid, seed)
    return shared, ref, actions, noise, token_valid


@torch.inference_mode()
def generate_vat_batch(
    model,
    schedule,
    prompts,
    first_frames,
    proprios,
    touches,
    seeds,
    *,
    num_frames=9,
    action_num_frames=33,
    height=384,
    width=320,
    num_inference_steps=10,
    shift=5.0,
    active_action_mask=None,
    prompt_embed_cache=None,
):
    """B observations -> normalized action chunks, float32 numpy [B, action_num_frames - 1, action_dim]."""
    schedule = [(float(v), float(a)) for v, a in schedule]
    nv, na = model.video_scheduler.num_train_timesteps, model.action_scheduler.num_train_timesteps
    nt = model.tactile_scheduler.num_train_timesteps
    if schedule[0] != (float(nv), float(na)) or schedule[-1] != (0.0, 0.0):
        raise ValueError("Generation from noise requires sigma endpoints 1 -> 0 for both schedule axes")
    s = model.tactile_spec
    if action_num_frames - 1 < s["future_frames"] * s["future_stride"]:
        raise ValueError("Action chunk must cover the configured future tactile horizon")
    b = len(prompts)
    if not (len(first_frames) == len(touches) == len(seeds) == len(proprios) == b) or b == 0:
        raise ValueError("one prompt, frame, proprio, touch and seed per request")
    parts = [
        _prepare_one(
            model,
            prompts[i],
            first_frames[i],
            proprios[i],
            touches[i],
            int(seeds[i]),
            num_frames=num_frames,
            action_num_frames=action_num_frames,
            height=height,
            width=width,
            num_inference_steps=num_inference_steps,
            shift=shift,
            prompt_embed_cache=prompt_embed_cache,
        )
        for i in range(b)
    ]
    shared = _stack([p[0] for p in parts])
    ref = _stack([p[1] for p in parts], "first_frame_latents") if parts[0][1] is not None else None
    actions = torch.cat([p[2] for p in parts])
    touch = torch.cat([p[3] for p in parts])
    token_valid = _stack([p[4] for p in parts], "token_valid")
    device, dtype = model.device, model.dtype
    inactive = model._resolve_inactive_action_dims(active_action_mask, device)
    inactive_noise = actions[..., inactive].clone() if inactive is not None else None
    graphed = None
    if device.type == "cuda" and not model.__dict__.get("_serving_graph_suspended", False):
        from touchwam.models.architectures.touchwam import cuda_graph
        from touchwam.models.architectures.touchwam.inference import _rtc_step

        if cuda_graph.enabled():
            graphed = getattr(model, "_cuda_graph_step", None)
            if graphed is None:
                graphed = cuda_graph.GraphedStep(
                    lambda a, at_, t, sh, v, tt_, rtc=None: _rtc_step(model, a, at_, t, sh, v, tt_, rtc), model=model
                )
                model._cuda_graph_step = graphed
    from touchwam.models.architectures.touchwam.inference import _predict

    first_step = True
    for (tv, ta), (tv_next, ta_next) in zip(schedule, schedule[1:]):
        if tv == tv_next and ta == ta_next:
            continue
        vt = torch.full((b,), tv, device=device, dtype=dtype)
        at = torch.full((b,), ta, device=device, dtype=dtype)
        touch_time = ta if nt == na else ta * (nt / na)
        tt = torch.full((b,), touch_time, device=device, dtype=dtype)
        if graphed is not None:
            pv, pa, pt = graphed(actions, at, touch, shared, vt, tt, rtc=None, new_request=first_step)
        else:
            pv, pa, pt = _predict(model, actions, at, touch, shared, vt, 1, False, tt=tt)
        first_step = False
        shared["latents"] = shared["latents"] + pv * ((tv_next - tv) / nv)
        if ref is not None:
            shared["latents"][:, :, : ref.shape[2]] = ref
        actions = actions + pa * ((ta_next - ta) / na)
        touch = (touch + pt * ((ta_next - ta) / na)).masked_fill(~token_valid[..., None], 0)
        if inactive is not None:
            actions[..., inactive] = inactive_noise * (ta_next / na)
    return actions.float().cpu().numpy()
