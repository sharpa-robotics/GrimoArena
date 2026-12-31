# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Upstream RobotVideoDataset over synthetic D01 sessions: alignment, delta targets, canvas, memory, statistics."""

import json
import numpy as np
import os
import torch

import pytest

from sharpa_policy_protocol.spec import D01, MOBILE
from sharpa_policy_zoo.internw0_delta.contract import action_delta_mask, from_canonical, slot_index

from .conftest import CAMERA_CHANNEL, row_color

H = 32


def denormalize(dataset, normalized: torch.Tensor, field: str) -> np.ndarray:
    """Upstream inverse path: gather the 69 D01 values from 80 slots, then undo the z-score."""
    processor = dataset.lerobot_dataset.processor
    squeeze = normalized.ndim == 1
    values = normalized[None] if squeeze else normalized
    batch = {"action": values[None].float(), "state": values[None].float()}
    batch = processor.action_state_merger.backward(batch)
    batch = processor.normalizer.backward(batch)
    result = batch[field]["default"][0].numpy()
    return result[0] if squeeze else result


def sample_at(dataset, session: str, row: int) -> dict:
    episode = dataset.lerobot_dataset.sessions.index(session)
    index = int(dataset.lerobot_dataset.episode_data_index["from"][episode]) + row
    assert dataset.sample_location(index) == (session, row)
    return dataset[index]


def test_sample_count_and_split(train_dataset, d01_run):
    source = train_dataset.lerobot_dataset
    assert source.sessions == ["s_a", "s_b"]
    assert len(train_dataset) == (46 - 1) + (40 - 1)
    assert not set(source.sessions) & set(d01_run["manifest"].val)


@pytest.mark.parametrize("row", [0, 5, 20])
def test_targets_start_at_next_row_with_one_anchor(train_dataset, d01_run, row):
    states, actions = d01_run["episodes"]["s_a"]
    sample = sample_at(train_dataset, "s_a", row)
    assert sample["action"].shape == (H, 80)
    encoded = denormalize(train_dataset, sample["action"], "action")
    mask = action_delta_mask("mobile")
    restored = encoded.copy()
    restored[:, mask] += states[row][mask]  # same measured anchor for every step, no cumulative sum
    valid = ~sample["action_is_pad"].numpy()
    expected = actions[np.minimum(np.arange(row + 1, row + 1 + H), len(actions) - 1)]
    np.testing.assert_allclose(restored[valid], expected[valid], atol=2e-5)
    # Torso, neck and base stay absolute: the encoded values already equal the targets.
    np.testing.assert_allclose(encoded[valid][:, ~mask], expected[valid][:, ~mask], atol=2e-5)
    assert ~mask[58:].any() and mask[:58].all()


def test_episode_end_padding(train_dataset):
    sample = sample_at(train_dataset, "s_b", 38)  # last observation row with a future action
    is_pad = sample["action_is_pad"].numpy()
    assert not is_pad[0] and is_pad[1:].all()
    assert sample["image_is_pad"][1:].all()


def test_proprio_is_current_measured_state(train_dataset, d01_run):
    states, _ = d01_run["episodes"]["s_b"]
    sample = sample_at(train_dataset, "s_b", 7)
    current = denormalize(train_dataset, sample["proprio"][0], "state")
    np.testing.assert_allclose(current, states[7], atol=2e-5)
    assert sample["proprio_dim_is_pad"].sum() == 80 - 69
    assert sample["action_dim_is_pad"].tolist() == sample["proprio_dim_is_pad"].tolist()
    assert not sample["action_dim_is_pad"][slot_index("mobile")].any()


def _tile_means(video_frame: torch.Tensor) -> dict:
    """Mean of each camera's colour channel within its canvas tile, mapped back to [0, 255]."""
    pixels = (video_frame + 1) * 127.5
    return {
        "head": pixels[CAMERA_CHANNEL["cam_head"], 8:248, 8:248].mean().item(),
        "left": pixels[CAMERA_CHANNEL["cam_left_wrist"], 264:376, 8:120].mean().item(),
        "right": pixels[CAMERA_CHANNEL["cam_right_wrist"], 264:376, 136:248].mean().item(),
    }


def test_canvas_geometry_and_video_rows(train_dataset):
    sample = sample_at(train_dataset, "s_a", 3)
    video = sample["video"]
    assert video.shape == (3, 9, 384, 256)  # 384x256 canvas, 9 frames at stride 4
    for frame, row in enumerate(range(3, 3 + 33, 4)):
        means = _tile_means(video[:, frame])
        for value in means.values():
            assert abs(value - row_color(row)) < 3, (frame, row, means)
    # Head occupies the top 256 rows; the wrists split the bottom 128 rows into two 128x128 tiles.
    pixels = (video[:, 0] + 1) * 127.5
    assert pixels[CAMERA_CHANNEL["cam_left_wrist"], 264:376, 8:120].mean() > 25
    assert abs(pixels[CAMERA_CHANNEL["cam_left_wrist"], 8:248, 8:248].mean() - 30) < 3


@pytest.mark.parametrize("row,recent_row,recent_real", [(10, 0, False), (36, 4, True), (44, 12, True)])
def test_memory_anchor_and_recent_frames(train_dataset, row, recent_row, recent_real):
    sample = sample_at(train_dataset, "s_a", row)
    anchor = _tile_means(sample["memory_video_anchor"][:, 0])
    assert all(abs(v - row_color(0)) < 3 for v in anchor.values())
    recent = _tile_means(sample["memory_video_recent"][:, 0])
    assert all(abs(v - row_color(recent_row)) < 3 for v in recent.values())
    assert bool(sample["memory_video_recent_is_pad"][0]) is (not recent_real)


def test_vlm_views_are_current_raw_rows(train_dataset):
    sample = sample_at(train_dataset, "s_a", 9)
    views = sample["vlm_current_images"]
    assert views.shape == (3, 3, 480, 640) and views.dtype == torch.uint8
    for index, key in enumerate(("cam_head", "cam_left_wrist", "cam_right_wrist")):
        assert abs(views[index, CAMERA_CHANNEL[key]].float().mean().item() - row_color(9)) < 3


def test_cache_projections_share_sample_identity(train_dataset):
    index = 17
    full = train_dataset[index]
    latent_only = train_dataset.get_item_without_images(index)
    vlm_only = train_dataset.get_item_with_vlm_current_images(index)
    for projected in (latent_only, vlm_only):
        assert projected["sample_id"] == full["sample_id"] == index
        torch.testing.assert_close(projected["action"], full["action"])
        torch.testing.assert_close(projected["proprio"], full["proprio"])
        assert projected["prompt"] == full["prompt"]
    assert "video" not in latent_only and "vlm_current_images" not in latent_only
    torch.testing.assert_close(vlm_only["vlm_current_images"], full["vlm_current_images"])


def test_dataset_fingerprint_is_stable_and_bound_to_manifest(data_cfg, train_dataset, d01_run, tmp_path):
    from hydra.utils import instantiate
    from wam.cache.fingerprint import build_dataset_fingerprint

    def fingerprint(dataset):
        source = dataset.lerobot_dataset
        return build_dataset_fingerprint(
            dataset_dirs=dataset.dataset_dirs,
            dataset_length=len(dataset),
            episode_ranges=list(zip(dataset._episode_starts, dataset._episode_ends)),
            image_shape_meta=dataset.shape_meta["images"],
            global_sample_stride=source.global_sample_stride,
            val_set_proportion=source.val_set_proportion,
            is_training_set=source.is_training_set,
            episode_selection=source.episode_selection,
        )

    first = fingerprint(train_dataset)
    assert fingerprint(instantiate(data_cfg["train"])) == first
    # A different manifest (another split) writes a different identity and therefore another cache key.
    from sharpa_policy_zoo.internw0_delta.source import write_source_identity

    other = d01_run["manifest"]
    other_manifest = tmp_path / "manifest.json"
    type(other)(other.root, other.instruction, ["s_a"], ["s_b", "s_c"], other.instructions).save(other_manifest)
    write_source_identity(tmp_path / "source", other_manifest, None, "mobile", "arm_hand_delta_torso_base_absolute")
    from wam.cache.fingerprint import _dataset_source_inventory

    _dataset_source_inventory.cache_clear()
    assert _dataset_source_inventory(str(tmp_path / "source")) != _dataset_source_inventory(str(d01_run["source"]))


def test_changed_recording_invalidates_identity(d01_run, tmp_path):
    import shutil

    from sharpa_policy_protocol.dataset import DatasetManifest
    from sharpa_policy_zoo.internw0_delta.source import load_source_identity, write_source_identity

    root = tmp_path / "data"
    shutil.copytree(d01_run["manifest"].root, root)
    manifest = DatasetManifest(root, "pick", ["s_a"], [], {})
    manifest.save(tmp_path / "m.json")
    write_source_identity(
        tmp_path / "source", tmp_path / "m.json", None, "mobile", "arm_hand_delta_torso_base_absolute"
    )
    load_source_identity(tmp_path / "source")
    h5 = root / "s_a" / "s_a.h5"
    os.utime(h5, ns=(h5.stat().st_atime_ns, h5.stat().st_mtime_ns + 1_000_000))
    with pytest.raises(AssertionError, match="changed after"):
        load_source_identity(tmp_path / "source")


def test_statistics_use_training_sessions_only(d01_run):
    stats = json.loads(d01_run["stats"].read_text())
    provenance = stats["d01"]
    assert provenance["split"] == "train" and provenance["train_sessions"] == 2
    assert provenance["windows"] == 45 + 39
    s_a, s_b = (d01_run["episodes"][name] for name in ("s_a", "s_b"))
    train_states = np.concatenate([s_a[0][:-1], s_b[0][:-1]])
    np.testing.assert_allclose(stats["state"]["default"]["global_mean"], train_states.mean(0), atol=1e-5)
    np.testing.assert_allclose(stats["state"]["default"]["global_std"], train_states.std(0), atol=1e-5)
    # The val session would move the mean if it had been included.
    with_val = np.concatenate([train_states, d01_run["episodes"]["s_c"][0][:-1]])
    assert not np.allclose(stats["state"]["default"]["global_mean"], with_val.mean(0), atol=1e-5)
    # Action statistics are over encoded (delta) targets: one anchor per window, padding excluded.
    mask = action_delta_mask("mobile")
    encoded = []
    for states, actions in (s_a, s_b):
        for row in range(len(states) - 1):
            rows = np.arange(row + 1, min(row + 1 + H, len(states)))
            chunk = actions[rows].copy()
            chunk[:, mask] -= states[row][mask]
            encoded.append(chunk)
    encoded = np.concatenate(encoded)
    assert provenance["action_targets"] == len(encoded)
    np.testing.assert_allclose(stats["action"]["default"]["global_mean"], encoded.mean(0), atol=1e-5)


def test_val_dataset_uses_val_sessions_and_train_statistics(data_cfg, d01_run):
    from hydra.utils import instantiate

    val = instantiate(data_cfg["val"])
    assert val.lerobot_dataset.sessions == ["s_c"]
    assert len(val) == 37
    assert val.lerobot_dataset.processor.is_train is False


def test_statistics_from_another_manifest_are_rejected(data_cfg, d01_run, tmp_path):
    from hydra.utils import instantiate

    stats = json.loads(d01_run["stats"].read_text())
    stats["d01"]["manifest_signature"] = "0" * 64
    path = tmp_path / "stats.json"
    path.write_text(json.dumps(stats))
    with pytest.raises(Exception, match="manifest_signature"):
        instantiate({**data_cfg["train"], "pretrained_norm_stats": str(path)})


def test_color_jitter_applies_to_training_samples_only(jittered_train_dataset, train_dataset, data_cfg):
    """Training video and VLM views are jittered per draw; labels are untouched; validation and inference are not."""
    from hydra.utils import instantiate

    from sharpa_policy_zoo.internw0_delta.data import COLOR_JITTER
    from sharpa_policy_zoo.internw0_delta.inference import CanvasBuilder

    clean = train_dataset[30]
    torch.manual_seed(0)
    first, second = jittered_train_dataset[30], jittered_train_dataset[30]
    for key in ("video", "memory_video_anchor", "vlm_current_images"):
        assert first[key].shape == clean[key].shape and first[key].dtype == clean[key].dtype, key
        assert not torch.equal(first[key], clean[key]), key
        assert not torch.equal(first[key], second[key]), key
    for key in ("action", "proprio", "action_is_pad", "memory_video_recent_is_pad"):
        torch.testing.assert_close(first[key], clean[key], rtol=0, atol=0)
    assert first["prompt"] == clean["prompt"]
    assert first["video"].min() >= -1 and first["video"].max() <= 1
    # The validation set stays unaugmented even when handed the training jitter.
    val = instantiate({**data_cfg["val"], "image_color_jitter": dict(COLOR_JITTER)})
    torch.testing.assert_close(val[5]["video"], val[5]["video"], rtol=0, atol=0)
    torch.testing.assert_close(val[5]["vlm_current_images"], val[5]["vlm_current_images"], rtol=0, atol=0)
    # The inference canvas packer never jitters, whatever the exported training config says.
    assert CanvasBuilder(data_cfg["train"]).packer.image_color_jitter is None


def test_samples_are_deterministic(train_dataset):
    first, second = train_dataset[30], train_dataset[30]
    torch.testing.assert_close(first["video"], second["video"])
    torch.testing.assert_close(first["memory_video_recent"], second["memory_video_recent"])


def test_from_canonical_matches_upstream_gather(train_dataset):
    sample = sample_at(train_dataset, "s_a", 4)
    processor = train_dataset.lerobot_dataset.processor
    gathered = processor.action_state_merger.backward(
        {"action": sample["action"][None], "state": sample["action"][None]}
    )["action"]["default"][0]
    np.testing.assert_array_equal(gathered.numpy(), from_canonical(sample["action"].numpy(), "mobile"))
    assert MOBILE.dim(D01) == 69
