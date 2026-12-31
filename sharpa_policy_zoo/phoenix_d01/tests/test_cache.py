# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import json
import torch

import pytest
from phoenix_d01.cache import (
    LATENT_SHAPE,
    CachedDataset,
    begin_cache,
    cache_contract,
    finish_cache,
    plan_shards,
    write_shard,
)
from phoenix_d01.data import PhoenixDataset
from phoenix_d01.io import json_sha256
from phoenix_d01.normalization import D01Normalization
from phoenix_d01.pilot import verify_pilot
from phoenix_d01.prepare import prepare


def build_fixture_cache(data, tmp_path, *, pilot_windows=None):
    prep = tmp_path / "prepared"
    prepare(data["path"], prep)
    output = tmp_path / "features"
    contract = cache_contract(prep, shard_size=4, pilot_windows=pilot_windows)
    stage = begin_cache(prep, output, contract)
    (stage / "text").mkdir()
    torch.save(
        dict(
            context=torch.zeros((1, 128, 4096), dtype=torch.bfloat16),
            context_mask=torch.ones((1, 128), dtype=torch.bool),
        ),
        stage / "text" / (json_sha256("pick marker") + ".pt"),
    )
    for shard in plan_shards(contract):

        def values():
            for index in range(shard["start"], shard["start"] + shard["count"]):
                yield torch.full(LATENT_SHAPE, float(index), dtype=torch.bfloat16)

        write_shard(stage, contract, shard, values())
    finish_cache(stage, output, contract)
    numeric = PhoenixDataset(data["manifest"], "train", D01Normalization.load(prep / "normalization.json"))
    return output, numeric, contract


def test_cache_bitwise_roundtrip_and_numeric_path_never_decodes_rgb(data, tmp_path, monkeypatch):
    root, numeric, contract = build_fixture_cache(data, tmp_path)
    monkeypatch.setattr(numeric, "__getitem__", lambda *_: pytest.fail("RGB path used"))
    from sharpa_policy_protocol.dataset import EpisodeReader

    monkeypatch.setattr(EpisodeReader, "image", lambda *_: pytest.fail("JPEG decoded"))
    dataset = CachedDataset(root, numeric)
    try:
        assert len(dataset) == 34
        for i in [0, 5, 1, 4]:
            value = dataset[i]
            assert value["video_latents"].dtype == torch.bfloat16
            assert torch.equal(value["video_latents"], torch.full(LATENT_SHAPE, float(i), dtype=torch.bfloat16))
            assert value["context"].shape == (128, 4096)
            assert "video" not in value and "current_images" not in value
    finally:
        numeric.close()


def test_pilot_selection_keeps_source_label_indices(data, tmp_path):
    root, numeric, contract = build_fixture_cache(data, tmp_path, pilot_windows=2)
    dataset = CachedDataset(root, numeric)
    assert len(dataset) == 2 and contract["scope"] == "pilot"
    assert [dataset[i]["observation_row"] for i in range(2)] == [0, 33]
    numeric.close()


def test_corrupt_feature_and_old_core_cache_rejected(data, tmp_path):
    root, numeric, contract = build_fixture_cache(data, tmp_path)
    path = root / "train/000000000/visual.uint16"
    with path.open("r+b") as stream:
        stream.write(b"XX")
    with pytest.raises(ValueError, match="checksum"):
        CachedDataset(root, numeric)
    numeric.close()


def test_incomplete_shard_is_never_published_and_retry_preserves_it(data, tmp_path):
    prep = tmp_path / "prepared"
    prepare(data["path"], prep)
    out = tmp_path / "cache"
    contract = cache_contract(prep, shard_size=4)
    stage = begin_cache(prep, out, contract)
    shard = plan_shards(contract)[0]
    value = torch.zeros(LATENT_SHAPE, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="Incomplete"):
        write_shard(stage, contract, shard, [value])
    assert not (stage / shard["path"] / "COMPLETE.json").exists()
    write_shard(stage, contract, shard, [value] * shard["count"])
    assert (stage / shard["path"] / "COMPLETE.json").exists()
    assert list((stage / "quarantine").iterdir())


def test_cpu_fixture_cannot_satisfy_real_gpu_pilot_gate(data, tmp_path):
    root, numeric, _ = build_fixture_cache(data, tmp_path)
    report = tmp_path / "fixture-report.json"
    report.write_text(json.dumps(dict(schema="phoenix.d01.gpu_pilot.v1", passed=True, real_gpu=False)))
    with pytest.raises(ValueError, match="real-GPU"):
        verify_pilot(root, tmp_path, report)
    numeric.close()


def test_changed_source_is_rejected_before_cached_labels_are_used(data, tmp_path):
    root, numeric, _ = build_fixture_cache(data, tmp_path)
    import os

    p = data["manifest"].episode_path(data["manifest"].train[0])
    s = p.stat()
    os.utime(p, ns=(s.st_atime_ns, s.st_mtime_ns + 1000000))
    with pytest.raises(ValueError, match="H5 changed"):
        CachedDataset(root, numeric)
    numeric.close()


def test_prepared_index_avoids_h5_scan_and_preserves_actual_numeric_labels(data, tmp_path, monkeypatch):
    from phoenix_d01.indexed_data import IndexedPhoenixDataset

    from sharpa_policy_protocol.dataset import DatasetManifest

    prep = tmp_path / "indexed-prepared"
    prepare(data["path"], prep)
    with monkeypatch.context() as m:
        m.setattr(DatasetManifest, "reader", lambda *a, **k: pytest.fail("H5 opened during index construction"))
        indexed = IndexedPhoenixDataset(prep)
    reference = PhoenixDataset(data["manifest"], "train", D01Normalization.load(prep / "normalization.json"))
    try:
        assert indexed.counts == reference.counts and indexed.ends == reference.ends
        for i in [0, len(indexed) - 1]:
            actual, expected = indexed.numeric_sample(i), reference.numeric_sample(i)
            for key in ["action", "proprio", "action_dim_is_pad", "proprio_dim_is_pad"]:
                assert torch.equal(actual[key], expected[key])
            assert actual["observation_row"] == expected["observation_row"]
    finally:
        indexed.close()
        reference.close()


def test_frozen_encoder_backend_is_restored_even_when_encoding_fails():
    from phoenix_d01.cache import encoder_attention, encoder_sdpa_settings

    before = encoder_sdpa_settings()
    selected = {name: name == "math" for name in before}
    with pytest.raises(RuntimeError, match="encoder failed"):
        with encoder_attention(selected):
            assert encoder_sdpa_settings() == selected
            raise RuntimeError("encoder failed")
    assert encoder_sdpa_settings() == before
    assert not torch.cuda.is_initialized()
