# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Real-GPU pilot comparing online and cached features, objectives and gradients."""

import argparse
import json
from pathlib import Path

from phoenix_d01.io import atomic_json, file_sha256

PILOT_SCHEMA = "phoenix.d01.gpu_pilot.v1"


def validator_identity():
    import hashlib
    import inspect

    from phoenix_d01.train import CachedTrainingModule

    return dict(
        pilot_sha256=file_sha256(__file__),
        training_wrapper_sha256=hashlib.sha256(inspect.getsource(CachedTrainingModule).encode()).hexdigest(),
    )


def verify_pilot(cache, initialization, report):
    contract = json.loads((Path(cache) / "contract.json").read_text())
    return verify_pilot_contract(contract, initialization, report)


def verify_pilot_contract(contract, initialization, report):
    value = json.loads(Path(report).read_text())
    if (
        value.get("schema") != PILOT_SCHEMA
        or value.get("passed") is not True
        or value.get("real_gpu") is not True
        or value.get("prepared_sha256") != contract["prepared_sha256"]
        or value.get("implementation") != contract["implementation"]
        or value.get("runtime") != contract["runtime"]
        or value.get("encoder_sdpa") != contract.get("encoder_sdpa")
        or value.get("encoder_autocast") != contract.get("encoder_autocast")
        or value.get("validator") != validator_identity()
        or value.get("initialization_sha256") != file_sha256(Path(initialization) / "COMPLETE.json")
        or not value.get("windows")
    ):
        raise ValueError("A matching real-GPU feature/loss/gradient pilot is required")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "initialization", "upstream-root", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--validation-windows", type=int, default=2)
    args = parser.parse_args()
    from phoenix_d01.gpu import require_gpu

    require_gpu()
    import torch
    from torch.utils.data import default_collate

    from phoenix_d01.cache import CachedDataset, encoder_attention
    from phoenix_d01.checkpoint import load_initialization
    from phoenix_d01.d01_policy import build_d01_model
    from phoenix_d01.indexed_data import IndexedPhoenixDataset
    from wam.model.modules.codecs.video_latent_codec import encode_input_image_latents_tensor, encode_video_latents
    from wam.training.losses import frame_training_loss

    if args.output.exists():
        raise FileExistsError(args.output)
    prepared = args.cache / "prepared"
    numeric = IndexedPhoenixDataset(prepared, "train")
    cached = CachedDataset(args.cache, numeric)
    if cached.contract["scope"] != "pilot" or len(cached) > 64 or cached.marker.get("gpu_features") is not True:
        raise ValueError("Pilot validation requires a bounded cache produced on real assigned GPUs")
    if not 1 <= args.validation_windows <= len(cached):
        raise ValueError("Invalid number of pilot validation windows")
    for name, digest in cached.contract["implementation"].items():
        if file_sha256(Path(__file__).parent / name) != digest:
            raise ValueError("Regenerate the bounded cache after a producer/validator source change")
    model = build_d01_model(prepared / "core.json", args.upstream_root, load_text_encoder=True)
    model.mot.attention_backend, model.mot.flex_masked_batches = "sdpa", False
    load_initialization(model, args.initialization)
    model.mot.train()
    model.proprio_encoder.train()
    original_encode = model.joint_visual_encoder.encode

    def encode_with_producer_backend(*a, **kw):
        with encoder_attention(cached.contract["encoder_sdpa"]):
            return original_encode(*a, **kw)

    model.joint_visual_encoder.encode = encode_with_producer_backend
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    from phoenix_d01.train import CachedTrainingModule

    CachedTrainingModule(model)  # Validate that the wrapper covers exactly the trainable groups.
    # Probe representative interfaces without retaining a full second set of 6B gradients.
    probe_names = (
        "mot.mixtures.action.head.weight",
        "proprio_encoder.weight",
        "mot.mixtures.video.head.head.weight",
        "mot.mixtures.action.embodiment_prompt.embedding.d01_row",
    )
    probes = [dict(model.named_parameters())[name] for name in probe_names]
    reports = []
    try:
        import numpy as np

        for i in np.linspace(0, len(cached) - 1, args.validation_windows, dtype=int).tolist():
            source_index = cached.contract["selections"]["train"][i]
            online = default_collate([numeric[source_index]])
            batch = default_collate([cached[i]])
            kwargs = dict(
                tiled=False,
                video_layout="latent_horizontal",
                video_view_names="main|left|right",
                camera_is_pad=online["camera_is_pad"],
            )
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                text, mask = model.encode_prompt([online["prompt"][0]])
                reference = encode_video_latents(model, online["video"], **kwargs).detach().cpu()
                current = (
                    encode_input_image_latents_tensor(model, online["current_images"].squeeze(3), **kwargs)
                    .detach()
                    .cpu()
                )
                changed = online["video"].clone()
                changed[:, :, :, 1:] *= -1
                changed_latent = encode_video_latents(model, changed, **kwargs).detach().cpu()
            torch.testing.assert_close(reference, batch["video_latents"], rtol=0, atol=0)
            torch.testing.assert_close(text.detach().cpu(), batch["context"], rtol=0, atol=0)
            torch.testing.assert_close(mask.detach().cpu(), batch["context_mask"], rtol=0, atol=0)
            torch.testing.assert_close(reference[:, :, :1], current, rtol=0, atol=0)
            torch.testing.assert_close(reference[:, :, :1], changed_latent[:, :, :1], rtol=0, atol=0)
            online.update(context=batch["context"], context_mask=batch["context_mask"])
            results = []
            for sample in (online, batch):
                torch.manual_seed(42 + i)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss, metrics = frame_training_loss(model, sample)
                grads = torch.autograd.grad(loss, probes, allow_unused=False)
                if not torch.isfinite(loss) or any(not torch.isfinite(g).all() for g in grads):
                    raise ValueError("Nonfinite pilot objective/gradient")
                results.append((loss.detach().cpu(), [g.detach().cpu() for g in grads]))
            torch.testing.assert_close(results[0][0], results[1][0], atol=1e-5, rtol=1e-4)
            for a, b in zip(results[0][1], results[1][1]):
                torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-4)
            reports.append(
                dict(
                    index=source_index,
                    feature_bitwise_equal=True,
                    text_bitwise_equal=True,
                    current_condition_no_future_leak=True,
                    loss=float(results[1][0]),
                    gradients_compared=list(probe_names),
                )
            )
        atomic_json(
            args.output,
            dict(
                schema=PILOT_SCHEMA,
                passed=True,
                real_gpu=True,
                prepared_sha256=cached.contract["prepared_sha256"],
                implementation=cached.contract["implementation"],
                runtime=cached.contract["runtime"],
                encoder_sdpa=cached.contract["encoder_sdpa"],
                encoder_autocast=cached.contract["encoder_autocast"],
                validator=validator_identity(),
                initialization_sha256=file_sha256(args.initialization / "COMPLETE.json"),
                windows=reports,
                tolerance=dict(atol=1e-5, rtol=1e-4),
                full_training_started=False,
            ),
        )
    finally:
        numeric.close()


if __name__ == "__main__":
    main()
