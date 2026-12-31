# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import copy
import json
import numpy as np
import torch

import pytest
from conftest import write_episode
from phoenix_d01.contract import decode_actions, delta_mask, encode_actions, window_count
from phoenix_d01.d01_policy import read_config
from phoenix_d01.data import PhoenixDataset
from phoenix_d01.io import verify
from phoenix_d01.normalization import (
    D01Normalization,
    JointQuantiles,
    action_label_count,
    action_labels,
    fit_normalization,
    validate_manifest,
)
from phoenix_d01.prepare import PREPARED_SCHEMA, prepare

from sharpa_policy_protocol.dataset import DatasetManifest

ROWS = 38  # fixture episode length; windows are rows t < 38 - 4


def test_mixed_actions_share_one_current_anchor():
    anchor = np.arange(69, dtype=np.float32)
    targets = np.tile(anchor, (32, 1)) + np.arange(32, dtype=np.float32)[:, None]
    encoded = encode_actions(targets, anchor)
    assert delta_mask().sum() == 58 and delta_mask()[:58].all()
    np.testing.assert_array_equal(encoded[:, :58], np.repeat(np.arange(32)[:, None], 58, axis=1))
    np.testing.assert_array_equal(encoded[:, 58:], targets[:, 58:])
    np.testing.assert_array_equal(decode_actions(encoded, anchor), targets)
    with pytest.raises(ValueError):
        decode_actions(encoded, np.zeros(66))
    with pytest.raises(ValueError):
        decode_actions(encoded[0], anchor)
    assert window_count(38) == 34 and window_count(4) == 0 and window_count(2) == 0


def clipped_targets(stats, targets, anchor):
    """Absolute targets after the label clamp: q01/q99 bound the mixed (delta/absolute) label."""
    return decode_actions(np.clip(encode_actions(targets, anchor), stats.q01, stats.q99), anchor)


def test_future_commands_statistics_and_train_only(data, tmp_path):
    norm = data["norm"]
    assert np.max(np.abs(norm.state.maximum)) < 10  # validation's +20 never enters fit
    assert np.max(np.abs(norm.action.maximum)) < 10  # initial 999999 boundary row is excluded
    norm.save(tmp_path / "norm.json")
    restored = D01Normalization.load(tmp_path / "norm.json")
    ds = PhoenixDataset(data["manifest"], "train", restored)
    try:
        assert len(ds) == ROWS - 4
        item = ds.numeric_sample(0)
        absolute = decode_actions(norm.action.decode(item["action"][:, :69].numpy()), data["states"][0])
        # q01/q99 map to -5/+5 and the forward clamp is +-5: labels outside [q01, q99] saturate there.
        expected = clipped_targets(norm.action, data["actions"][1:33], data["states"][0])
        np.testing.assert_allclose(absolute, expected, atol=5e-6)
        assert (np.abs(item["action"][:, :69].numpy()) <= 5).all()
        np.testing.assert_allclose(
            norm.state.decode(item["proprio"][:, :69].numpy()),
            np.clip(data["states"][:1], norm.state.q01, norm.state.q99),
            atol=2e-6,
        )
        assert item["action_mask"].sum() == 32 * 69
        assert not item["action"][:, 69:].any()
        assert item["action_dim_is_pad"].tolist() == [False] * 69 + [True] * 11
        assert absolute[0, -3:].tolist() == pytest.approx([0.4, -0.5, 0.6])
        assert not np.allclose(absolute[0, -3:], data["states"][1, -3:])  # base commands stay absolute
        assert not item["action_is_pad"].any() and not item["image_is_pad"].any()
        assert ds.numeric_sample(33)["observation_row"] == 33
        with pytest.raises(IndexError):
            ds[34]
    finally:
        ds.close()


def test_tail_windows_repeat_last_row_and_mark_padding(data):
    ds = PhoenixDataset(data["manifest"], "train", data["norm"])
    try:
        for row in (0, 5, 6, 20, 33):  # 38 rows: actions reach row 37, video rows t..t+32 step 4
            item = ds.numeric_sample(row)
            steps = np.arange(row + 1, row + 33)
            assert item["action_is_pad"].tolist() == (steps >= ROWS).tolist()
            assert item["image_is_pad"].tolist() == (np.arange(row, row + 33, 4) >= ROWS).tolist()
            assert torch.equal(item["video_mask"], ~item["image_is_pad"])
            assert not item["image_is_pad"][:2].any()  # frames t and t+4 are always real
            anchor = data["states"][row]
            absolute = decode_actions(data["norm"].action.decode(item["action"][:, :69].numpy()), anchor)
            expected = data["actions"][np.minimum(steps, ROWS - 1)]
            np.testing.assert_allclose(absolute, clipped_targets(data["norm"].action, expected, anchor), atol=5e-6)
        assert not ds.numeric_sample(5)["action_is_pad"].any() and ds.numeric_sample(6)["action_is_pad"][-1]
        last = ds.window(33)
        assert last["image_is_pad"].tolist() == [False, False] + [True] * 7
        for frame in range(2, 9):  # padded frames are the clamped last frame
            assert torch.equal(last["video"][:, :, frame], last["video"][:, :, 1])
    finally:
        ds.close()


def test_complete_rgb_window_has_correct_view_order(data):
    ds = PhoenixDataset(data["manifest"], "train", data["norm"])
    try:
        sample = ds[0]
        assert sample["video"].shape == (3, 3, 9, 256, 256)
        assert sample["current_images"].shape == (3, 3, 1, 256, 256)
        assert sample["video"][0, 0].mean() > sample["video"][0, 2].mean() + 1
        assert sample["video"][1, 1].mean() > sample["video"][1, 0].mean() + 1
        assert sample["video"][2, 2].mean() > sample["video"][2, 0].mean() + 1
    finally:
        ds.close()
    assert not torch.cuda.is_initialized()


def test_rgb_follows_official_resize_and_center_crop():
    from torchvision.transforms import InterpolationMode
    from torchvision.transforms.functional import center_crop, resize

    from phoenix_d01.data import preprocess_view, reduce_head

    from sharpa_policy_protocol.spec import CAM_HEAD, CAM_LEFT_WRIST

    rng = np.random.default_rng(3)
    head = rng.integers(0, 256, (480, 640, 3), dtype=np.uint8)
    wrist = rng.integers(0, 256, (480, 480, 3), dtype=np.uint8)
    assert reduce_head(head).shape == (360, 480, 3)
    for key, frame, source in ((CAM_HEAD, head, reduce_head(head)), (CAM_LEFT_WRIST, wrist, wrist)):
        x = torch.from_numpy(source.transpose(2, 0, 1).copy())[None].float() / 255
        x = resize(x, [240, 320], interpolation=InterpolationMode.BILINEAR, antialias=True)
        x = resize(x, [256, 341], interpolation=InterpolationMode.BICUBIC, antialias=True)  # 240x320 -> short side 256
        x = center_crop(x, [256, 256])
        assert torch.equal(preprocess_view([frame], key), (x * 2 - 1).clamp(-1, 1))


def test_train_only_empty_validation_and_nested_sessions(data):
    manifest = copy.deepcopy(data["manifest"])
    manifest.val = []
    norm, _ = fit_normalization(manifest)
    assert len(PhoenixDataset(manifest, "val", norm)) == 0
    manifest.train.append("../escape")
    with pytest.raises(ValueError):
        validate_manifest(manifest)


def test_manifest_end_rows_are_honored_and_bound_into_statistics(data):
    manifest = copy.deepcopy(data["manifest"])
    manifest.end_rows[manifest.train[0]] = 35
    norm, _ = fit_normalization(manifest)
    # 31 windows of a 35-row episode: offsets 1..4 keep all 31 labels, offset k > 4 keeps 35 - k.
    assert norm.state.count == 35 and norm.action.count == action_label_count(35) == 4 * 31 + sum(range(3, 31))
    dataset = PhoenixDataset(manifest, "train", norm)
    assert len(dataset) == 31
    assert dataset.numeric_sample(30)["action_is_pad"].tolist() == (np.arange(31, 63) >= 35).tolist()
    dataset.close()
    with pytest.raises(ValueError, match="another manifest"):
        norm.check_manifest(data["manifest"])


def test_prepare_binds_registry_and_counts(data, tmp_path):
    output = tmp_path / "prepared"
    info = prepare(data["path"], output)
    assert info["windows"] == dict(train=34, val=34)
    assert info["normalization_fit"] == dict(
        train_sessions=1, unique_train_trajectories=1, action_labels=action_label_count(ROWS)
    )
    assert verify(output, PREPARED_SCHEMA)["gpu_started"] is False
    config = read_config(output / "core.json")
    assert config["native_dim"] == 69 and config["execution_horizon"] == 32
    assert config["action_mode"] == "arm_hand_delta_torso_base_absolute"
    from phoenix_d01.checkpoint import file_sha256, validate_registry_transition

    validate_registry_transition(
        json.loads((output / "source_registry.json").read_text()),
        json.loads((output / "d01_registry.json").read_text()),
        manifest_sha=file_sha256(output / "manifest.json"),
        normalization_sha=file_sha256(output / "normalization.json"),
    )
    with pytest.raises(FileExistsError):
        prepare(data["path"], output)


@pytest.mark.parametrize(
    "key,value",
    [
        ("native_dim", 66),
        ("execution_horizon", 25),
        ("action_mode", "absolute_joint_positions_and_base_velocity"),
        ("window_policy", "tail_padded32"),
    ],
)
def test_legacy_or_absolute_model_contracts_rejected(data, tmp_path, key, value):
    root = tmp_path / "prepared"
    prepare(data["path"], root)
    config = json.loads((root / "core.json").read_text())
    config[key] = value
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="Incompatible"):
        read_config(path)


def test_action_labels_are_every_valid_window_label_with_its_own_anchor(data):
    states, actions = data["states"], data["actions"]
    labels = action_labels(states, actions)
    mine = [
        encode_actions(actions[t + k], states[t])
        for k in range(1, 33)
        for t in range(window_count(ROWS))
        if t + k < ROWS
    ]
    assert len(labels) == action_label_count(ROWS) == len(mine)
    np.testing.assert_array_equal(np.sort(labels, 0), np.sort(np.stack(mine), 0))
    assert not np.isin(999999, labels[:, 58:])  # the absolute initial boundary row 0 is never a label


def test_quantiles_use_train_labels_with_linear_interpolation(data):
    norm = data["norm"]
    states = data["states"].astype(np.float64)
    actions = action_labels(data["states"], data["actions"]).astype(np.float64)
    for stats, values in ((norm.state, states), (norm.action, actions)):
        assert stats.count == len(values)
        np.testing.assert_array_equal(stats.minimum, values.min(0))
        np.testing.assert_array_equal(stats.maximum, values.max(0))
        np.testing.assert_allclose(stats.q01, np.quantile(values, 0.01, axis=0, method="linear"), rtol=0, atol=1e-12)
        np.testing.assert_allclose(stats.q99, np.quantile(values, 0.99, axis=0, method="linear"), rtol=0, atol=1e-12)


def test_q01_q99_map_to_plus_minus_five_and_clamp():
    q01 = np.linspace(-1, 1, 69)
    q99 = q01 + 0.5
    q99[3] = q01[3] + 5e-5  # near-constant: unit slope centered at q01
    minimum, maximum = q01 - 1, q99 + 1
    minimum[7] = maximum[7] = q01[7] = q99[7] = 0.25  # constant axis
    stats = JointQuantiles(minimum, q01, q99, maximum, 10)
    np.testing.assert_allclose(stats.encode(q01)[[0, 1, 68]], -5, atol=1e-5)
    np.testing.assert_allclose(stats.encode(q99)[[0, 1, 68]], 5, atol=1e-5)
    np.testing.assert_allclose(stats.encode((q01 + q99) / 2)[[0, 1, 68]], 0, atol=1e-5)
    assert stats.encode(maximum + 10).max() == 5 and stats.encode(minimum - 10).min() == -5
    assert stats.encode(q01 + 3e-5)[3] == pytest.approx(3e-5, abs=1e-7)
    inside = np.random.default_rng(0).uniform(-4.9, 4.9, (16, 69)).astype(np.float32)
    decoded = stats.decode(inside)
    np.testing.assert_allclose(stats.encode(decoded)[:, np.arange(69) != 7], inside[:, np.arange(69) != 7], atol=2e-5)
    assert (decoded[:, 7] == np.float32(0.25)).all()


def test_replays_of_one_trajectory_count_once_and_never_cross_splits(tmp_path):
    root = tmp_path / "data"
    write_episode(root, "a", recording_id="rec-1")
    write_episode(root, "b", recording_id="rec-1")  # appearance variant of the same control trajectory
    write_episode(root, "c", offset=1)
    write_episode(root, "d", offset=1)  # no id: identical content is the same trajectory
    write_episode(root, "e", offset=2)
    manifest = DatasetManifest(root, "pick", ["a", "b", "c", "d"], ["e"], {})
    norm, index = fit_normalization(manifest)
    assert norm.fit_sessions == ["a", "c"] and norm.state.count == 2 * ROWS
    assert index["b"]["trajectory_session"] == "a" and index["d"]["trajectory_session"] == "c"
    once, _ = fit_normalization(DatasetManifest(root, "pick", ["a", "c"], ["e"], {}))
    np.testing.assert_array_equal(norm.action.q99, once.action.q99)
    with pytest.raises(ValueError, match="across train and val"):
        fit_normalization(DatasetManifest(root, "pick", ["a"], ["b"], {}))


def test_other_normalization_schemas_are_rejected(data, tmp_path):
    path = tmp_path / "norm.json"
    data["norm"].save(path)
    old = json.loads(path.read_text())
    for schema, method in (
        ("phoenix.d01.mobile69.normalization.v1", "minmax"),
        ("phoenix.d01.mobile69.normalization.v2", "zscore"),
        ("phoenix.d01.mobile69.normalization.v3", "q01q99"),
    ):
        path.write_text(json.dumps({**old, "schema": schema, "method": method}))
        with pytest.raises(ValueError, match="Unsupported Phoenix normalization schema"):
            D01Normalization.load(path)
