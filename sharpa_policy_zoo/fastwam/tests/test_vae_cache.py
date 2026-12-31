# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Exercise cache publication, reuse, data bindings and native input/gradient equivalence on CPU."""

import ast
import copy
import json
import numpy as np
import os
import shutil
import torch
from types import MethodType

import pytest

from sharpa_policy_zoo.fastwam.cache_inputs import LATENT_SHAPE, enable_cached_inputs
from sharpa_policy_zoo.fastwam.config import upstream_root
from sharpa_policy_zoo.fastwam.data import compute_stats
from sharpa_policy_zoo.fastwam.torch_data import D01Dataset
from sharpa_policy_zoo.fastwam.vae_cache import VAECache, WindowVideos, build_cache, file_hash


class EncoderFixture:
    def __init__(self):
        self.calls = 0

    def __call__(self, video):
        self.calls += 1
        values = video.mean((1, 3, 4))[:, ::4].to(torch.bfloat16)
        return values[:, None, :, None, None].expand(len(video), *LATENT_SHAPE).contiguous()


def test_pipelined_encoder_resumes_native_cache_without_rewriting_shards(inputs):
    from sharpa_policy_zoo.fastwam.vae_cache_pipeline import build_cache_pipelined

    assert not build_cache(**inputs, rank=0, world_size=2, encoder=EncoderFixture())["complete"]
    shard = inputs["root"] / "latents/shard_0000000.safetensors"
    original = (file_hash(shard), shard.stat().st_mtime_ns)
    report = build_cache_pipelined(**inputs, rank=1, world_size=2, encoder=EncoderFixture(), pin_memory=False)
    assert report["complete"]
    assert (file_hash(shard), shard.stat().st_mtime_ns) == original
    cached, rgb = dataset(inputs, cached=True), dataset(inputs)
    try:
        for row in [0, 17, 34, len(cached) - 1]:
            expected = EncoderFixture()(rgb[row]["video"][None])[0]
            torch.testing.assert_close(cached[row]["input_latents"], expected, atol=0, rtol=0)
        assert build_cache(**inputs, encoder=EncoderFixture())["complete"]
    finally:
        cached.close()
        rgb.close()


def test_pipelined_preparation_propagates_errors_and_closes_thread():
    import threading

    from sharpa_policy_zoo.fastwam.vae_cache_pipeline import prepared_batches

    class BrokenVideos:
        def __getitem__(self, row):
            if row == 2:
                raise RuntimeError("bad source frame")
            return {"video": torch.zeros(1)}

    with pytest.raises(RuntimeError, match="bad source frame"):
        list(prepared_batches(BrokenVideos(), [{"start": 0, "stop": 6}], 2, pin_memory=False))
    assert not any(thread.name.startswith("fastwam-vae-input") for thread in threading.enumerate())


def test_pipelined_coordinator_publishes_after_workers_finish(inputs):
    from sharpa_policy_zoo.fastwam.vae_cache import plan_shards
    from sharpa_policy_zoo.fastwam.vae_cache_pipeline import build_cache_pipelined, finalize_pipeline_cache

    for rank in range(2):
        report = build_cache_pipelined(
            **inputs, rank=rank, world_size=2, encoder=EncoderFixture(), pin_memory=False, finalize=False
        )
        assert not report["complete"]
    root = inputs["root"]
    assert not (root / "COMPLETE.json").exists()
    assert finalize_pipeline_cache(root, plan_shards(105, inputs["shard_size"]), file_hash(root / "contract.json"))
    assert build_cache(**inputs, encoder=EncoderFixture())["complete"]


def test_shared_json_writers_use_independent_temporary_paths(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    from sharpa_policy_zoo.fastwam.vae_cache_pipeline import write_json_unique

    target = tmp_path / "index.json"
    with ThreadPoolExecutor(max_workers=16) as pool:
        list(pool.map(lambda index: write_json_unique(target, {"writer": index}), range(64)))
    assert json.loads(target.read_text())["writer"] in range(64)
    assert not list(tmp_path.glob("*.pending"))


def test_frame_reuse_preserves_native_pixels_exactly():
    from types import SimpleNamespace

    from sharpa_policy_zoo.fastwam.spec import CAMERAS
    from sharpa_policy_zoo.fastwam.torch_data import pack_rgb_native

    rng = np.random.default_rng(42)
    images = {c["key"]: rng.integers(0, 256, (9, c["height"], c["width"], 3), dtype=np.uint8) for c in CAMERAS}
    episode = SimpleNamespace(image=lambda camera, row: images[camera][row])
    numeric = SimpleNamespace(episodes=[episode], window=lambda index: {"episode_index": 0, "image_rows": range(9)})
    actual = WindowVideos(numeric)[0]["video"]
    torch.testing.assert_close(actual, pack_rgb_native(images), atol=0, rtol=0)


@pytest.fixture
def inputs(mobile_dataset_manifest, tmp_path):
    stats = tmp_path / "stats.json"
    stats.write_text(json.dumps(compute_stats(mobile_dataset_manifest, track="mobile")))
    weights = tmp_path / "vae.pth"
    weights.write_bytes(b"CPU fixture identity; no actual model")
    return dict(
        manifest=mobile_dataset_manifest,
        stats=stats,
        root=tmp_path / "cache",
        weights=weights,
        batch_size=7,
        shard_size=17,
    )


def dataset(inputs, *, cached=False):
    return D01Dataset(
        inputs["manifest"],
        "train",
        inputs["stats"],
        track="mobile",
        text_mode="prompt",
        latent_cache_dir=inputs["root"] if cached else None,
    )


def test_completed_cache_skips_rgb_and_is_immutable(inputs, monkeypatch):
    encoder = EncoderFixture()
    assert build_cache(**inputs, encoder=encoder)["complete"]
    rgb, cached = dataset(inputs), dataset(inputs, cached=True)
    try:
        for index in (0, 34, len(rgb) - 1):
            expected = encoder(rgb[index]["video"][None])[0]
            result = cached[index]
            assert "video" not in result and result["input_latents"].dtype == torch.bfloat16
            torch.testing.assert_close(result["input_latents"], expected, atol=0, rtol=0)
            for key in ("action", "proprio", "image_is_pad", "action_is_pad"):
                torch.testing.assert_close(result[key], rgb[index][key], atol=0, rtol=0)
        for episode in cached.numeric.episodes:
            monkeypatch.setattr(episode, "image", lambda *args: pytest.fail("Cached training decoded RGB"))
        cached[0]
        result = cached[0]["input_latents"]
        result.fill_(999)
        assert cached[0]["input_latents"].max() < 2
        before = encoder.calls
        build_cache(**inputs, encoder=encoder)
        assert encoder.calls == before
        with pytest.raises(ValueError, match="binding"):
            VAECache(inputs["root"], cached.numeric, inputs["stats"], "different-run")
    finally:
        rgb.close()
        cached.close()


def test_partitioned_cache_publishes_only_after_all_ranks(inputs):
    assert not build_cache(**inputs, rank=0, world_size=2, encoder=EncoderFixture())["complete"]
    with pytest.raises(ValueError, match="Incomplete"):
        dataset(inputs, cached=True)
    assert build_cache(**inputs, rank=1, world_size=2, encoder=EncoderFixture())["complete"]
    cached = dataset(inputs, cached=True)
    try:
        assert len(cached) == 105
        assert cached[len(cached) - 1]["action_is_pad"].sum() == 31
    finally:
        cached.close()


def test_interrupted_encoding_reuses_completed_shards(inputs):
    class InterruptedEncoder(EncoderFixture):
        def __call__(self, video):
            if self.calls == 3:
                raise RuntimeError("interrupted")
            return super().__call__(video)

    with pytest.raises(RuntimeError, match="interrupted"):
        build_cache(**inputs, encoder=InterruptedEncoder())
    shard = inputs["root"] / "latents/shard_0000000.safetensors"
    original = (file_hash(shard), shard.stat().st_mtime_ns)
    assert not (inputs["root"] / "COMPLETE.json").exists()
    assert build_cache(**inputs, encoder=EncoderFixture())["complete"]
    assert (file_hash(shard), shard.stat().st_mtime_ns) == original


def test_storage_guard_runs_before_encoder_or_cache_publication(inputs):
    encoder = EncoderFixture()
    plan = build_cache(**inputs, encoder=encoder, plan_only=True)
    assert plan["estimated_bytes"] > 105 * 100000
    assert not inputs["root"].exists() and encoder.calls == 0
    with pytest.raises(ValueError, match="storage budget"):
        build_cache(**inputs, encoder=encoder, max_bytes=1)
    assert not inputs["root"].exists() and encoder.calls == 0


def test_training_config_binds_completed_cache_and_vae_weights(inputs, tmp_path):
    from sharpa_policy_zoo.fastwam.vae_cache import VAE_RELATIVE_PATH
    from sharpa_policy_zoo.fastwam.workflow import configure

    build_cache(**inputs, encoder=EncoderFixture())
    prepared = tmp_path / "prepared"
    prepared.mkdir()
    shutil.copyfile(inputs["manifest"], prepared / "manifest.json")
    shutil.copyfile(inputs["stats"], prepared / "norm_stats.json")
    weights_root = tmp_path / "weights"
    weights = weights_root / VAE_RELATIVE_PATH
    weights.parent.mkdir(parents=True)
    shutil.copyfile(inputs["weights"], weights)
    args = dict(
        data_dir=prepared,
        derived=tmp_path / "derived",
        weights_root=weights_root,
        output_dir=tmp_path / "run",
        vae_cache=inputs["root"],
    )
    config = configure(**args)
    assert config.data.train.latent_cache_sha256 == file_hash(inputs["root"] / "COMPLETE.json")
    assert config.data.train.latent_cache_dir == str(inputs["root"])
    assert "latent_cache_dir" not in config.data.val
    weights.write_bytes(b"different model")
    with pytest.raises(ValueError, match="weights differ"):
        configure(**args)


def test_changed_data_and_corrupt_shard_are_rejected(inputs):
    build_cache(**inputs, encoder=EncoderFixture())
    cached = dataset(inputs, cached=True)
    try:
        path = cached.numeric.episodes[0].path
        old = path.stat()
        os.utime(path, ns=(old.st_atime_ns, old.st_mtime_ns + 1000000))
        with pytest.raises(ValueError, match="differs from training"):
            VAECache(inputs["root"], cached.numeric, inputs["stats"])
        os.utime(path, ns=(old.st_atime_ns, old.st_mtime_ns))
        shard = inputs["root"] / cached.latent_cache.entries[0]["path"]
        with shard.open("r+b") as stream:
            stream.seek(-1, 2)
            original = stream.read(1)
            stream.seek(-1, 2)
            stream.write(bytes([original[0] ^ 1]))
        with pytest.raises(ValueError, match="changed VAE cache shard"):
            cached[0]
    finally:
        cached.close()


def test_random_sample_reads_do_not_scan_the_entire_shard(inputs, monkeypatch):
    from sharpa_policy_zoo.fastwam import vae_cache

    build_cache(**inputs, encoder=EncoderFixture())
    cached = dataset(inputs, cached=True)
    try:
        monkeypatch.setattr(vae_cache, "file_hash", lambda *args: pytest.fail("Random reads rehashed an entire shard"))
        assert cached[0]["input_latents"].shape == LATENT_SHAPE
        assert cached[len(cached) - 1]["input_latents"].shape == LATENT_SHAPE
    finally:
        cached.close()


def native_inputs():
    path = upstream_root() / "src/fastwam/models/wan22/fastwam.py"
    cls = next(n for n in ast.parse(path.read_text()).body if isinstance(n, ast.ClassDef) and n.name == "FastWAM")
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "build_inputs")
    namespace = {"torch": torch}
    module = ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[]))
    exec(compile(module, str(path), "exec"), namespace)
    return namespace["build_inputs"]


class ModelFixture(torch.nn.Module):
    def __init__(self, fuse):
        super().__init__()
        self.device, self.torch_dtype, self.proprio_dim = torch.device("cpu"), torch.bfloat16, 69
        self.proprio_encoder = torch.nn.Linear(69, 4).to(torch.bfloat16)
        self.video_expert = type("VideoFixture", (), {"fuse_vae_embedding_in_latents": fuse})()
        self.encoder = EncoderFixture()
        self.build_inputs = MethodType(native_inputs(), self)

    def _encode_video_latents(self, video, **kwargs):
        return self.encoder(video)

    def encode_prompt(self, prompts):
        batch = len(prompts)
        return torch.zeros(batch, 3, 4, dtype=torch.bfloat16), torch.ones(batch, 3, dtype=torch.bool)

    def _append_proprio_to_context(self, *, context, context_mask, proprio):
        return (
            torch.cat([context, self.proprio_encoder(proprio)[:, None]], 1),
            torch.cat([context_mask, torch.ones(len(proprio), 1, dtype=torch.bool)], 1),
        )


@pytest.mark.parametrize("fuse", [True, False])
def test_cached_inputs_and_proprio_gradients_match_pinned_native(inputs, fuse):
    build_cache(**inputs, encoder=EncoderFixture())
    rgb, cached = dataset(inputs), dataset(inputs, cached=True)
    try:
        online = ModelFixture(fuse)
        model = copy.deepcopy(online)
        enable_cached_inputs(model)
        raw_batch = next(iter(torch.utils.data.DataLoader(rgb, batch_size=2)))
        cached_batch = next(iter(torch.utils.data.DataLoader(cached, batch_size=2)))
        expected, actual = online.build_inputs(raw_batch), model.build_inputs(cached_batch)
        assert model.encoder.calls == 0 and online.encoder.calls == 1
        for key in expected:
            if isinstance(expected[key], torch.Tensor):
                torch.testing.assert_close(actual[key], expected[key], atol=0, rtol=0)
            else:
                assert actual[key] == expected[key]
        expected["context"].float().square().sum().backward()
        actual["context"].float().square().sum().backward()
        torch.testing.assert_close(
            model.proprio_encoder.weight.grad, online.proprio_encoder.weight.grad, atol=0, rtol=0
        )
        model.build_inputs(raw_batch)
        assert model.encoder.calls == 1, "Native validation still accepts RGB"
        invalid = {**cached_batch, "input_latents": cached_batch["input_latents"].float()}
        with pytest.raises(ValueError, match="BF16"):
            model.build_inputs(invalid)
        assert not torch.cuda.is_initialized()
    finally:
        rgb.close()
        cached.close()
