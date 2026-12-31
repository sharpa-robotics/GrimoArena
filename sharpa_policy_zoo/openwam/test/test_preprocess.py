# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Compare cache samples with independent H5 samples through the official Foundation model on one GPU."""

from __future__ import annotations

import argparse
import hashlib
import json
import numpy as np
import random
import torch
from pathlib import Path
from torch.nn.functional import pad
from torch.utils.data import DataLoader
from unittest.mock import patch

from openwam.dataloader.collate import openwam_collate
from openwam.dataloader.transforms.video import VideoColorJitter
from openwam.model.video_backbone.wan import encode
from openwam.train.utils.ckpt_model_loader import build_architecture_from_ckpt_dir
from safetensors import safe_open
from safetensors.torch import load_file

from sharpa_policy_protocol.dataset import DatasetManifest, EpisodeReader
from sharpa_policy_protocol.spec import D01
from sharpa_policy_zoo.openwam.cache.cache_data import window_seed
from sharpa_policy_zoo.openwam.cache.cached_dataset import CachedOpenWAMDataset
from sharpa_policy_zoo.openwam.data import DataConfig, episode_sample, joint_tensor, load_joint_ranges


def foundation_sample(sample, width):
    """Only the comparison model uses Foundation's stock 80-D head; the cache stores D01 joints at width 66."""
    sample = sample.copy()
    for key in ("proprio", "proprio_mask", "action", "action_mask"):
        dims = sample[key].shape[-1]
        assert dims in (66, 69)
        sample[key] = pad(sample[key], (0, width - dims))
    return sample


def reference_sample(reader, row, prompt, config, ranges, seed, session, split):
    random.seed(window_seed(seed, session, row))
    jitter = None
    if split == "train" and config.color_jitter:
        strength = config.color_jitter
        jitter = VideoColorJitter(brightness=strength, contrast=strength, saturation=strength)
    return episode_sample(reader, row, prompt, config=config, ranges=ranges, jitter=jitter)


def compare_window(model, dataset, cached, entry, session, reader, row, config, ranges, seed, width, batch_size):
    prompt = dataset.instruction_for(session)
    assert cached["session"] == session and cached["start_row"] == row and cached["prompt"] == prompt
    raw = reference_sample(reader, row, prompt, config, ranges, seed, session, entry["split"])
    online = model.prepare_inputs(openwam_collate([foundation_sample(raw, width)]))

    (shard,) = (s for s in entry["shards"] if row in s["start_rows"])
    i = shard["start_rows"].index(row)
    # BF16 Conv3D can round differently for B=1 and B=32. Recreate the producer batch,
    # including a shorter last batch, and use the pinned official VAE on raw H5 images.
    start = i // batch_size * batch_size
    batch_rows = shard["start_rows"][start : start + batch_size]
    if len(batch_rows) > 1:
        clips = []
        for r in batch_rows:
            sample = reference_sample(reader, r, prompt, config, ranges, seed, session, entry["split"])
            clips.append(openwam_collate([sample])[0]["video"])
        backbone = model.video_backbone
        pixels = encode.preprocess_video(clips, dtype=model.dtype, device=model.device)
        latents = encode.encode_video(pixels, vae=backbone.vae, encoder=backbone.video_encoder)
        online["input_latents"] = latents[i - start : i - start + 1].clone()
        online["first_frame_latents"] = online["input_latents"][:, :, :1].clone()
        del latents, pixels
    features = {}
    for key in ("input_latents", "first_frame_latents", "context", "seq_lens"):
        features[key] = cached[key].unsqueeze(0).to(model.device)
        torch.testing.assert_close(
            features[key], online[key], rtol=0, atol=0, msg=lambda m: f"{session}/{row}/{key}: {m}"
        )
    for key in ("action", "proprio", "action_mask", "proprio_mask", "video_mask"):
        torch.testing.assert_close(cached[key], raw[key], rtol=0, atol=0)

    # The actual upstream bridge constructs numeric inputs, padding masks and runtime flags.
    # Supply saved features at its frozen preprocessing boundary; no image or text encoding occurs.
    features.update(
        num_frames=config.action_horizon // config.video_stride + 1,
        height=config.image_height,
        width=config.image_width,
        vace_context=None,
        clip_feature=None,
        y=None,
        fuse_vae_embedding_in_latents=online["fuse_vae_embedding_in_latents"],
        num_clean_prefix_frames=online["num_clean_prefix_frames"],
    )
    with patch.object(model, "preprocess", return_value=features):
        prepared = model.prepare_inputs([foundation_sample(dict(cached, video=[]), width)])
    for key in ("proprio", "actions", "action_is_pad", "video_is_pad"):
        torch.testing.assert_close(online[key], prepared[key], rtol=0, atol=0)

    torch.manual_seed(seed)
    reference = model.compute_loss(**online)
    torch.manual_seed(seed)
    result = model.compute_loss(**prepared)
    for key, exact in reference.items():
        assert torch.isfinite(exact).all(), (key, exact)
        torch.testing.assert_close(result[key], exact, rtol=1e-5, atol=1e-6)
    action_mask, video_mask = cached["action_mask"], cached["video_mask"]
    print(
        f"PASS {entry['split']} {session} row={row} action={action_mask[:, 0].sum().item()} "
        f"frames={video_mask.sum().item()} foundation_loss={result['loss'].item():.8g}",
        flush=True,
    )


def verify_statistics(manifest, ranges, config):
    """Fit the train-only reference directly from H5 rows, independently of the saved joints."""
    lows, highs = {"state": [], "action": []}, {"state": [], "action": []}
    for session in manifest.train:
        reader = EpisodeReader(manifest.episode_path(session), interface=config.interface)
        try:
            for key, values in (("state", reader.states), ("action", reader.actions[1:])):
                if len(values):
                    lows[key].append(values.min(axis=0))
                    highs[key].append(values.max(axis=0))
        finally:
            reader.close()
    for key in ranges:
        np.testing.assert_array_equal(np.min(lows[key], axis=0).astype(np.float32), ranges[key][0])
        np.testing.assert_array_equal(np.max(highs[key], axis=0).astype(np.float32), ranges[key][1])
    print(f"PASS train-only state/action ranges on {len(manifest.train)} sessions", flush=True)


def verify_shards(root, dataset, index, config):
    contract_path = root / "contract.json"
    complete = json.loads((root / "COMPLETE.json").read_text())
    contract = json.loads(contract_path.read_text())
    assert hashlib.sha256(contract_path.read_bytes()).hexdigest() == complete["contract_sha256"]
    for key in ("seed", "smoke", "data_config"):
        assert index[key] == contract[key], key
    totals = {}
    shard_count = 0
    paths = set()
    sessions = set()
    for split in ("train", "val"):
        totals[split] = 0
        chosen = getattr(dataset, split)
        if index["smoke"]:
            chosen = chosen[:1]
        for session in chosen:
            assert session not in sessions
            sessions.add(session)
            entry = index["sessions"][session]
            assert entry["split"] == split and entry["prompt"] == dataset.instruction_for(session)
            assert entry["text"] == "text/" + hashlib.sha256(entry["prompt"].encode()).hexdigest() + ".safetensors"
            text = load_file(root / entry["text"])
            assert text["context"].shape == (1, 512, 4096) and text["context"].dtype == torch.bfloat16
            assert text["context"].isfinite().all() and 0 < text["seq_lens"].item() <= 512
            reader = EpisodeReader(dataset.episode_path(session), interface=config.interface)
            try:
                n = reader.num_rows
                assert entry["num_rows"] == n and entry["num_windows"] == n - 1
                with np.load(root / entry["joints"], allow_pickle=False) as stored:
                    for k, expected in (("state", reader.states), ("action", reader.actions)):
                        np.testing.assert_array_equal(stored[k], expected.astype(np.float32))
            finally:
                reader.close()
            seen = []
            for shard in entry["shards"]:
                path = shard["path"]
                assert path not in paths, path
                paths.add(path)
                rows = torch.tensor(shard["start_rows"])
                seen.extend(rows.tolist())
                data = load_file(root / path)
                video = data["input_latents"]
                first = data["first_frame_latents"]
                horizon = config.action_horizon
                offsets = torch.arange(0, horizon + 1, config.video_stride)
                assert video.shape == (
                    len(rows),
                    48,
                    1 + (len(offsets) - 1) // 4,
                    config.image_height // 16,
                    config.image_width // 16,
                ), path
                assert first.dtype == video.dtype == torch.bfloat16 and video.isfinite().all(), path
                assert torch.equal(first, video[:, :, :1]), path
                a = (rows[:, None] + torch.arange(1, horizon + 1) < n)[:, :, None].expand(
                    -1, -1, config.interface.dim(D01)
                )
                v = rows[:, None] + offsets < n
                for key, expected in (("action_mask", a), ("video_mask", v)):
                    assert data[key].dtype == torch.bool and torch.equal(data[key], expected), (path, key)
                shard_count += 1
            assert seen == (sorted({0, n - 2}) if index["smoke"] else list(range(n - 1))), session
            totals[split] += len(seen)
    assert sessions == set(index["sessions"])
    assert totals == complete["windows"]
    assert paths == {str(p.relative_to(root)) for p in (root / "vision").rglob("*.safetensors")}
    print(f"PASS all {shard_count} shards, H5 joints, prompts, finite features and masks: {totals}", flush=True)
    return contract["batch_size"]


def check_dataset_batch(batch, samples, root, ranges, config):
    """Compare worker-collated windows with the index, raw joint rows and tensors on disk."""
    for i, (_, session, entry, shard, offset) in enumerate(samples):
        row = shard["start_rows"][offset]
        assert batch["session"][i] == session and int(batch["start_row"][i]) == row
        assert batch["prompt"][i] == entry["prompt"]
        with safe_open(root / shard["path"], framework="pt", device="cpu") as file:
            for key in ("input_latents", "first_frame_latents", "video_mask", "action_mask"):
                torch.testing.assert_close(batch[key][i], file.get_slice(key)[offset], rtol=0, atol=0)
        text = load_file(root / entry["text"])
        for key in ("context", "seq_lens"):
            torch.testing.assert_close(batch[key][i], text[key][0], rtol=0, atol=0)
        with np.load(root / entry["joints"], allow_pickle=False) as joints:
            future = np.minimum(row + 1 + np.arange(config.action_horizon), entry["num_rows"] - 1)
            actions = joint_tensor(joints["action"][future], ranges["action"], config.track)
            proprio = joint_tensor(joints["state"][row : row + 1], ranges["state"], config.track)
        torch.testing.assert_close(batch["action"][i], actions, rtol=0, atol=0)
        torch.testing.assert_close(batch["proprio"][i], proprio, rtol=0, atol=0)
        torch.testing.assert_close(batch["proprio_mask"][i], torch.ones_like(proprio, dtype=torch.bool))


def check_dataset(root, manifest, index, config, ranges, split):
    # Include both sides of shard and session boundaries in the same DataLoader run.
    samples = []
    count = 0
    for session in getattr(manifest, split):
        if session not in index["sessions"]:
            assert index["smoke"]
            continue
        entry = index["sessions"][session]
        for j, shard in enumerate(entry["shards"]):
            size = len(shard["start_rows"])
            if j in (0, 1, len(entry["shards"]) - 1):
                for offset in sorted({0, size - 1}):
                    samples.append((count + offset, session, entry, shard, offset))
            count += size

    # The forked workers inherit the source-access guards. Prewarm the reader in the
    # parent first to exercise the same cache ownership transition used in training.
    with (
        patch("h5py.File", side_effect=AssertionError("the cache reader opened H5")),
        patch.object(DatasetManifest, "instruction_for", side_effect=AssertionError("opened source metadata")),
        patch.object(DatasetManifest, "episode_path", side_effect=AssertionError("looked up a source episode")),
    ):
        dataset = CachedOpenWAMDataset(root, split)
        assert len(dataset) == count
        if samples:
            assert dataset[samples[0][0]]["start_row"] == samples[0][3]["start_rows"][samples[0][4]]
            indices = [sample[0] for sample in samples]
            loader = DataLoader(
                dataset, sampler=indices, batch_size=2, num_workers=2, multiprocessing_context="fork", prefetch_factor=1
            )
            checked = 0
            for batch in loader:
                n = len(batch["start_row"])
                check_dataset_batch(batch, samples[checked : checked + n], root, ranges, config)
                checked += n
            assert checked == len(samples)
    print(
        f"PASS cached {split} dataset: {len(dataset)} windows, {len(samples)} boundary samples, "
        "two DataLoader workers, source H5 access disabled",
        flush=True,
    )
    return dataset


@torch.inference_mode()
def check(cache_dir, weights_dir, reader_only=False):
    if not (cache_dir / "COMPLETE.json").is_file():
        raise ValueError(f"Cache is incomplete: {cache_dir}")
    index = json.loads((cache_dir / "index.json").read_text())
    dataset = DatasetManifest.load(cache_dir / "manifest.json")
    config = DataConfig(**index["data_config"])
    ranges = load_joint_ranges(cache_dir / "normalization.json", dataset, config.track)
    readers = {split: check_dataset(cache_dir, dataset, index, config, ranges, split) for split in ("train", "val")}
    if reader_only:
        return
    verify_statistics(dataset, ranges, config)
    batch_size = verify_shards(cache_dir, dataset, index, config)
    print("Loading Foundation checkpoint for independent online comparison", flush=True)
    _, model, cfg = build_architecture_from_ckpt_dir(str(weights_dir), weights_required=True)
    model.set_dtype_device(torch.bfloat16, torch.device("cuda"))
    model.eval()
    model.init_training_schedulers(1000)
    model.set_training_runtime(use_gradient_checkpointing=False, text_encoder_offload=False)
    width = int(cfg.model.architecture.action_dim)
    assert width == int(cfg.model.architecture.state_dim)
    with torch.no_grad():
        for split in ("train", "val"):
            if not getattr(dataset, split):
                continue
            session = getattr(dataset, split)[0]
            entry = index["sessions"][session]
            reader = EpisodeReader(dataset.episode_path(session), interface=config.interface)
            try:
                last = sum(len(s["start_rows"]) for s in entry["shards"]) - 1
                for idx, row in ((0, 0), (last, reader.num_rows - 2)):
                    compare_window(
                        model,
                        dataset,
                        readers[split][idx],
                        entry,
                        session,
                        reader,
                        row,
                        config,
                        ranges,
                        index["seed"],
                        width,
                        batch_size,
                    )
            finally:
                reader.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--weights-dir", type=Path)
    parser.add_argument(
        "--reader-only", action="store_true", help="Run the dataset checks on CPU without H5 or model weights"
    )
    args = parser.parse_args()
    if not args.reader_only and args.weights_dir is None:
        parser.error("--weights-dir is required for the Foundation comparison")
    check(args.cache_dir, args.weights_dir, args.reader_only)
