# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Check a real OpenWAM sample and the episode tail against the original H5 joint rows and camera frames on CPU."""

import argparse
import json
import numpy as np
import random
import torch
from pathlib import Path

from openwam.dataloader.transforms.video import VideoColorJitter
from PIL import Image

from sharpa_policy_protocol.dataset import DatasetManifest, EpisodeReader
from sharpa_policy_protocol.spec import CAM_HEAD, CAM_LEFT_WRIST, CAM_RIGHT_WRIST, D01
from sharpa_policy_zoo.openwam.data import DEFAULT_CONFIG_PATH, DataConfig, OpenWAMDataset


def reference_canvas(reader, row, width, height):
    """Resize each source camera directly into its expected slot."""
    top = round(height * 2 / 3)
    half = width // 2
    slots = (
        (CAM_HEAD, (0, 0), (width, top)),
        (CAM_LEFT_WRIST, (0, top), (half, height - top)),
        (CAM_RIGHT_WRIST, (half, top), (width - half, height - top)),
    )
    canvas = Image.new("RGB", (width, height))
    for key, origin, size in slots:
        rgb = Image.fromarray(reader.image(key, row))
        canvas.paste(rgb.resize(size, Image.Resampling.BILINEAR), origin)
    return canvas


def check_window(dataset, reader, index, row, session, prompt, args):
    config = dataset.config
    random.seed(42)
    sample = dataset[index]
    assert sample["session"] == session and sample["start_row"] == row
    assert sample["prompt"] == prompt
    assert isinstance(sample["prompt"], str) and sample["prompt"].strip()

    last_row = reader.num_rows - 1
    raw_state = reader.states[row : row + 1]
    action_rows = np.arange(row + 1, row + config.action_horizon + 1)
    valid_actions = action_rows <= last_row
    raw_action = reader.actions[np.minimum(action_rows, last_row)]
    video_rows = range(row, row + config.action_horizon + 1, config.video_stride)
    valid_frames = [t <= last_row for t in video_rows]
    frames = [reference_canvas(reader, min(t, last_row), config.image_width, config.image_height) for t in video_rows]

    strength = config.color_jitter
    if args.split == "train" and strength:
        random.seed(42)
        jitter = VideoColorJitter(brightness=strength, contrast=strength, saturation=strength)
        frames = jitter.apply({"video": frames})["video"]
    assert len(sample["video"]) == len(frames)
    for actual, expected in zip(sample["video"], frames, strict=True):
        assert actual.mode == "RGB"
        np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))
    assert len(sample["first_frame_image"]) == 1
    np.testing.assert_array_equal(np.asarray(sample["first_frame_image"][0]), np.asarray(frames[0]))

    stats = json.loads(args.statistics.read_text()) if args.statistics else None
    dim = config.interface.dim(D01)
    for key, raw, name, valid in (
        ("proprio", raw_state, "state", np.array([True])),
        ("action", raw_action, "action", valid_actions),
    ):
        expected = raw
        if stats is not None:
            lo, hi = (np.asarray(stats[name][field]) for field in ("minimum", "maximum"))
            expected = np.clip(2 * (raw - lo) / np.where(hi > lo, hi - lo, 1) - 1, -1, 1)
            expected[:, hi == lo] = 0
        tensor = sample[key]
        assert tensor.dtype == torch.float32 and tensor.shape == (len(valid), dim)
        np.testing.assert_allclose(tensor.numpy(), expected, rtol=1e-5, atol=2e-6)
        mask = sample[key + "_mask"]
        assert mask.dtype == torch.bool and mask.shape == tensor.shape
        np.testing.assert_array_equal(mask.numpy(), np.broadcast_to(valid[:, None], tensor.shape))
    mask = sample["video_mask"]
    assert mask.dtype == torch.bool and mask.shape == (len(frames),)
    np.testing.assert_array_equal(mask.numpy(), valid_frames)
    print(
        f"PASS split={args.split} windows={len(dataset)} session={session} row={row} "
        f"video={len(frames)}x{config.image_height}x{config.image_width} "
        f"action_rows={row + 1}..{min(row + config.action_horizon, last_row)} action={tuple(raw_action.shape)} "
        f"valid_actions={valid_actions.sum()}/{len(action_rows)} valid_frames={sum(valid_frames)}/{len(frames)} "
        f"proprio={tuple(raw_state.shape)} units={'minmax' if stats else 'rad'}"
    )


def check_sample(args):
    """Check the requested sample and the penultimate H5 row of the same episode."""
    config = DataConfig.load(args.config)
    manifest = DatasetManifest.load(args.manifest, root=args.data_root)
    dataset = OpenWAMDataset(manifest, args.split, statistics=args.statistics, config=config)
    try:
        counts = [max(episode.num_rows - 1, 0) for episode in dataset.readers]
        assert len(dataset) == sum(counts), "Expected a sample for every row with a future target"
        assert 0 <= args.index < len(dataset), f"Choose an index between 0 and {len(dataset) - 1}"
        row = args.index
        for session, count in zip(getattr(manifest, args.split), counts, strict=True):
            if row < count:
                break
            row -= count
        prompt = manifest.instruction_for(session)
        reader = EpisodeReader(manifest.episode_path(session), interface=config.interface)
        try:
            check_window(dataset, reader, args.index, row, session, prompt, args)
            tail_row = reader.num_rows - 2
            if row != tail_row:
                check_window(dataset, reader, args.index - row + tail_row, tail_row, session, prompt, args)
        finally:
            reader.close()
    finally:
        dataset.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--statistics", type=Path, help="Training min/max JSON; omit to check raw joint radians")
    parser.add_argument("--data_root", type=Path, help="Override the data root saved in the manifest")
    parser.add_argument("--split", choices=["train", "val"], default="val")
    parser.add_argument("--index", type=int, default=0)
    check_sample(parser.parse_args())
