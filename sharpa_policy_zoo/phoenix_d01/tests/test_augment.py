# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import torch
from types import SimpleNamespace

import pytest
from phoenix_d01.augment import (
    ROBOTWIN_AUGMENTATION,
    ROBOTWIN_PARAMETERS,
    color_jitter,
    sample_augmentation,
    window_generator,
)
from phoenix_d01.contract import CAMERA_LAYOUT, CONTRACT, PROMPT_TEMPLATE
from phoenix_d01.data import PhoenixDataset, preprocess_images, preprocess_view
from phoenix_d01.inference import PhoenixBackend, load_prompt_features
from phoenix_d01.prepare import prepare
from phoenix_d01.text_features import TextFeatures, text_contract, write_text_features
from phoenix_d01.train import OnlineWindowBatches, online_batches
from phoenix_d01.training_state import RECIPE_SCHEMA, validate_recipe

from sharpa_policy_protocol.spec import D01

HEAD, LEFT, RIGHT = CAMERA_LAYOUT
IDENTITY = dict(brightness=1.0, contrast=1.0, saturation=1.0, gamma=1.0)


def random_frames(key, count=2, seed=0):
    camera = D01.camera(key)
    rng = np.random.default_rng(seed)
    return [rng.integers(0, 256, (camera.height, camera.width, 3), dtype=np.uint8) for _ in range(count)]


def test_parameters_follow_the_official_robotwin_recipe():
    draws = [sample_augmentation(window_generator(42, i, 0, 0, 0)) for i in range(4000)]
    assert np.mean(["crop" in d for d in draws]) == pytest.approx(0.5, abs=0.03)
    assert np.mean(["rgb" in d for d in draws]) == pytest.approx(0.7, abs=0.03)
    assert np.mean(["shadows" in d for d in draws]) == pytest.approx(0.7, abs=0.03)
    for name, amount in ROBOTWIN_PARAMETERS["color"].items():
        values = [d["color"][name] for d in draws]
        assert 1 - amount <= min(values) < 1 - amount * 0.9 and 1 + amount * 0.9 < max(values) <= 1 + amount
    for d in draws:
        if "crop" in d:
            assert 0.95 <= d["crop"]["scale"] <= 1.0 and d["crop"]["views"] == (HEAD,)
        if "rgb" in d:
            assert sum(d["rgb"]) / 3 == pytest.approx(1.0)
        if "shadows" in d:
            assert set(d["shadows"]) == set(CAMERA_LAYOUT)
            assert all(0.15 <= s["depth"] <= 0.35 and 0.25 <= s["sigma"] <= 0.6 for s in d["shadows"].values())


def test_cursor_seeding_is_reproducible_and_distinct():
    assert sample_augmentation(window_generator(42, 7, 1, 3, 2)) == sample_augmentation(
        window_generator(42, 7, 1, 3, 2)
    )
    assert sample_augmentation(window_generator(42, 7, 1, 3, 2)) != sample_augmentation(
        window_generator(42, 7, 1, 3, 3)
    )


def test_unaugmented_views_match_serving_preprocessing():
    frames = {key: random_frames(key, 1) for key in CAMERA_LAYOUT}
    serving = preprocess_images({key: frames[key][0] for key in CAMERA_LAYOUT})
    for view, key in enumerate(CAMERA_LAYOUT):
        assert torch.equal(preprocess_view(frames[key], key), serving[view].transpose(0, 1))


def test_crop_reaches_only_the_head_camera():
    crop = dict(color=IDENTITY, crop=dict(scale=0.95, offset_x=0.3, offset_y=0.8, views=(HEAD,)))
    for key in CAMERA_LAYOUT:
        frames = random_frames(key)
        changed = not torch.equal(preprocess_view(frames, key, crop), preprocess_view(frames, key))
        assert changed == (key == HEAD)


def test_one_parameter_set_is_shared_by_all_frames():
    params = sample_augmentation(window_generator(1, 0, 0, 0, 0))
    params.update(crop=dict(scale=0.96, offset_x=0.5, offset_y=0.5, views=(HEAD,)), rgb=[1.1, 0.9, 1.0])
    params["shadows"] = {key: dict(x=0.3, y=0.6, sigma=0.3, depth=0.3) for key in CAMERA_LAYOUT}
    for key in CAMERA_LAYOUT:
        frame = random_frames(key, 1)[0]
        video = preprocess_view([frame] * 4, key, params)
        assert all(torch.equal(video[0], video[t]) for t in range(1, 4))
        assert not torch.equal(video, preprocess_view([frame] * 4, key))


def test_color_jitter_matches_upstream_operations():
    frames = torch.rand(2, 3, 8, 8)
    color = dict(brightness=1.1, contrast=0.9, saturation=1.2, gamma=0.95)
    expected = frames * 1.1
    mean = expected.mean(dim=(-3, -2, -1), keepdim=True)
    expected = (expected - mean) * 0.9 + mean
    gray = (expected * torch.tensor([0.2989, 0.5870, 0.1140]).view(1, 3, 1, 1)).sum(1, keepdim=True)
    expected = ((expected - gray) * 1.2 + gray).clamp(0, 1).pow(0.95).clamp(0, 1)
    torch.testing.assert_close(color_jitter(frames, color), expected)
    assert color_jitter(frames, IDENTITY) is frames


def test_validation_windows_reject_augmentation(data):
    val = PhoenixDataset(data["manifest"], "val", data["norm"])
    train = PhoenixDataset(data["manifest"], "train", data["norm"])
    try:
        params = sample_augmentation(window_generator(0, 0, 0, 0, 0))
        with pytest.raises(ValueError, match="training-only"):
            val.window(0, params)
        assert torch.equal(train[0]["video"], train.window(0)["video"])
    finally:
        val.close()
        train.close()


def online_recipe(**change):
    return (
        dict(
            schema=RECIPE_SCHEMA,
            contract=CONTRACT,
            world_size=2,
            micro_batch=2,
            accumulation=2,
            epochs=3,
            train_windows=6,
            zero_stage=1,
            ema=False,
            parameter_dtype="bfloat16",
            attention_backend="flex",
            deterministic_algorithms=False,
            visual_features="online",
            augmentation=ROBOTWIN_AUGMENTATION,
            loader_workers=0,
            lr=5e-5,
            adam_betas=[0.9, 0.95],
            adam_eps=1e-8,
            activation_checkpointing=False,
            warmup_fraction=0.05,
            min_lr_ratio=0.01,
            save_every=5000,
            sampler="epoch_permutation_pad_to_global_batch",
            seed=42,
            weight_decay=0.01,
        )
        | change
    )


def test_recipe_admits_augmentation_only_with_online_bf16_features():
    validate_recipe(online_recipe())
    validate_recipe(online_recipe(augmentation="none"))
    for change in (
        dict(visual_features="cached"),
        dict(parameter_dtype="float32", attention_backend="sdpa_math", zero_stage=2),
        dict(augmentation="color"),
        dict(loader_workers=None),
    ):
        with pytest.raises(ValueError):
            validate_recipe(online_recipe(**change))


def fake_text(instruction):
    seed = sum(map(ord, instruction))
    context = torch.randn((1, 128, 4096), generator=torch.Generator().manual_seed(seed)).to(torch.bfloat16)
    return dict(context=context, context_mask=torch.ones((1, 128), dtype=torch.bool))


def test_online_batches_carry_rgb_text_and_resume_identically(data, tmp_path):
    prepared = tmp_path / "prepared"
    prepare(data["path"], prepared)
    root = write_text_features(prepared, tmp_path / "text", text_contract(prepared), fake_text)
    text = TextFeatures(root, prepared)
    recipe = online_recipe()
    full = OnlineWindowBatches(recipe, 1, 0, 3, prepared, text)
    resumed = OnlineWindowBatches(recipe, 1, 2, 3, prepared, text)
    try:
        assert len(full) == 6 and len(resumed) == 2
        first = full[0]
        assert first["sampler_cursor"].tolist() == [0, 0]
        assert first["video"].shape == (2, 3, 3, 9, 256, 256)
        assert torch.equal(first["context"][0], fake_text("pick marker")["context"][0])
        for a, b in zip((full[4], full[5]), (resumed[0], resumed[1])):
            assert torch.equal(a["video"], b["video"]) and a["sampler_cursor"].tolist() == b["sampler_cursor"].tolist()
        plain = OnlineWindowBatches(online_recipe(augmentation="none"), 1, 0, 3, prepared, text)
        assert not torch.equal(plain[0]["video"], first["video"])
        assert torch.equal(plain[0]["action"], first["action"])
    finally:
        for batches in (full, resumed):
            if batches.windows is not None:
                batches.windows.close()
    next((root / "text").iterdir()).write_bytes(b"changed")
    with pytest.raises(ValueError):
        TextFeatures(root, prepared)


def test_serving_uses_training_prompt_features(data, tmp_path):
    prepared = tmp_path / "prepared"
    prepare(data["path"], prepared)
    root = write_text_features(prepared, tmp_path / "text", text_contract(prepared), fake_text)
    backend = PhoenixBackend.__new__(PhoenixBackend)
    backend.model = SimpleNamespace(device="cpu")
    backend.text = load_prompt_features(root)
    inputs = backend.prompt_inputs("pick marker")
    expected = TextFeatures(root, prepared).sample_fields("pick marker")
    assert inputs["prompt"] is None
    assert torch.equal(inputs["context"][0], expected["context"])
    assert torch.equal(inputs["context_mask"][0], expected["context_mask"])
    with pytest.raises(KeyError):
        backend.prompt_inputs("unknown task")
    backend.text = None
    assert backend.prompt_inputs("pick marker") == {"prompt": PROMPT_TEMPLATE.format(task="pick marker")}
    next((root / "text").iterdir()).write_bytes(b"changed")
    with pytest.raises(ValueError):
        load_prompt_features(root)


def test_loader_workers_keep_sampler_order(data, tmp_path):
    prepared = tmp_path / "prepared"
    prepare(data["path"], prepared)
    text = TextFeatures(write_text_features(prepared, tmp_path / "text", text_contract(prepared), fake_text), prepared)
    recipe = online_recipe(loader_workers=2)
    batches = online_batches(recipe, 0, 1, 3, prepared, text)
    reference = OnlineWindowBatches(recipe, 0, 1, 3, prepared, text)
    try:
        for item in range(4):
            batch = next(batches)
            expected = reference[item]
            assert batch["sampler_cursor"].tolist() == expected["sampler_cursor"].tolist()
            assert torch.equal(batch["video"], expected["video"])
    finally:
        reference.windows.close()
