# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Slot layout, training recipe composition with upstream Hydra configs, CLIs and export metadata."""

import json
import numpy as np
import subprocess
import sys
import torch
import yaml
from pathlib import Path

import pytest

from sharpa_policy_protocol.spec import CORE, D01, MOBILE
from sharpa_policy_zoo.internw0_delta import contract
from sharpa_policy_zoo.internw0_delta.recipe import accumulation_steps, describe, upstream_overrides

from .conftest import UPSTREAM

REPO = Path(__file__).resolve().parents[3]


@pytest.mark.parametrize("track", ["core", "mobile"])
def test_slot_layout_round_trip(track):
    interface = contract.policy_interface(track)
    vector = np.random.default_rng(0).normal(size=(4, interface.dim(D01))).astype(np.float32)
    slots, is_pad = contract.to_canonical(vector, track)
    assert slots.shape == (4, 80) and (~is_pad).sum() == interface.dim(D01)
    np.testing.assert_array_equal(contract.from_canonical(slots, track), vector)
    assert np.all(slots[:, is_pad] == 0)
    # Upstream ConcatLeftAlign with the same slices scatters identically.
    from wam.datasets.lerobot.transforms.action_state_merger import ConcatLeftAlign

    merger = ConcatLeftAlign(80, 80, contract.slot_slices(track), contract.slot_slices(track))
    scattered, mask = merger._scatter(torch.from_numpy(vector), 80, contract.slot_slices(track))
    np.testing.assert_array_equal(scattered.numpy(), slots)
    np.testing.assert_array_equal(mask.numpy(), is_pad)


def test_mobile_slot_assignment():
    index = contract.slot_index("mobile")
    names = contract.vector_names("mobile")
    slot = dict(zip(names, index.tolist()))
    assert [slot[f"left_arm_joint_{i}"] for i in range(1, 8)] == list(range(0, 7))
    assert [slot[f"right_arm_joint_{i}"] for i in range(1, 8)] == list(range(40, 47))
    left_hand = [slot[n] for n in D01.part("left_ee_joint_state").joint_names]
    right_hand = [slot[n] for n in D01.part("right_ee_joint_state").joint_names]
    assert left_hand == list(range(7, 29)) and right_hand == list(range(47, 69))  # ee + gripper + hand slots
    assert [slot[f"lower_body_joint_{i}"] for i in range(1, 6)] == list(range(29, 34))
    assert [slot[f"neck_joint_{i}"] for i in range(1, 4)] == list(range(74, 77))
    assert [slot[n] for n in ("base_vx", "base_vy", "base_wz")] == [77, 78, 79]
    unused = sorted(set(range(80)) - set(index.tolist()))
    assert unused == list(range(34, 40)) + list(range(69, 74))  # reserved and lift slots stay padded
    assert contract.slot_index("core").tolist() == index[: CORE.dim(D01)].tolist()


def test_delta_encoding_uses_one_anchor():
    rng = np.random.default_rng(1)
    targets = rng.normal(size=(32, 69)).astype(np.float32)
    anchor = rng.normal(size=69).astype(np.float32)
    mode = contract.MIXED_ACTION_MODE
    encoded = contract.encode_actions(targets, anchor, "mobile", mode)
    mask = contract.action_delta_mask("mobile")
    assert mask.sum() == 58 and mask[:58].all()
    np.testing.assert_allclose(encoded[:, mask], targets[:, mask] - anchor[mask])
    np.testing.assert_array_equal(encoded[:, ~mask], targets[:, ~mask])
    np.testing.assert_allclose(contract.decode_actions(encoded, anchor, "mobile", mode), targets, atol=1e-6)
    np.testing.assert_array_equal(contract.encode_actions(targets, anchor, "mobile", "absolute"), targets)


def test_geometry_in_d01_steps():
    g = contract.GEOMETRY
    assert (g.action_horizon, g.video_frames, g.execute_steps, g.memory_recent_frame_offset) == (32, 9, 10, 32)
    assert g.head_tile == (256, 256) and g.wrist_tile == (128, 128)
    assert (g.canvas_height, g.canvas_width) == (384, 256)


def test_weight_environment_is_absolute(tmp_path, monkeypatch):
    from sharpa_policy_zoo.internw0_delta.recipe import weight_environment

    monkeypatch.chdir(tmp_path)
    environment = weight_environment(Path("weights"))
    assert environment["WAM_CHECKPOINT_ROOT"] == str(tmp_path / "weights")
    assert environment["WAM_PRETRAIN_CHECKPOINT"] == str(tmp_path / "weights" / "pretrain.pt")


def test_batch_and_schedule():
    assert accumulation_steps(32) == 1 and accumulation_steps(8) == 4
    assert accumulation_steps(32, global_batch=1024) == 4
    with pytest.raises(AssertionError):
        accumulation_steps(24)
    # The released checkpoint: 2,585,500 training windows, global batch 256.
    plan = describe(32, 2_585_500)
    assert plan["steps_per_epoch"] == 10100 and plan["total_steps"] == 50500 and plan["epochs"] == 5


def compose(d01_run, *extra):
    from hydra import compose as hydra_compose
    from hydra import initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra
    from wam.utils.config_resolvers import register_default_resolvers

    register_default_resolvers()
    GlobalHydra.instance().clear()
    overrides = upstream_overrides(
        hydra_dir=d01_run["hydra"],
        out=d01_run["tmp"] / "out",
        world_size=32,
        resume="/weights/pretrain.pt",
        extra=list(extra),
    )
    with initialize_config_dir(config_dir=str(UPSTREAM / "configs"), version_base="1.3"):
        return hydra_compose(config_name="train", overrides=overrides)


def test_upstream_config_composes_and_validates(d01_run):
    from hydra.utils import instantiate
    from wam.cache.config import VaeCacheConfig
    from wam.training.config_validation import validate_training_config

    cfg = compose(d01_run)
    validate_training_config(cfg)
    assert cfg.batch_size == 8 and cfg.gradient_accumulation_steps == 1 and cfg.save_every == 2020
    assert cfg.learning_rate == 5e-5 and cfg.lr_scheduler_type == "cosine" and cfg.weight_decay == 0.01
    assert cfg.num_epochs == 5 and cfg.mixed_precision == "bf16" and cfg.seed == 42
    assert cfg.model.understanding.enabled and not cfg.model.understanding.train_vlm
    assert cfg.model.proprio_dim == 80 and cfg.model.action_dit_config.action_dim == 80
    assert cfg.model.future_delta.num_frames == 33 and cfg.model.future_delta.video_size == [384, 256]
    assert cfg.model.loss.lambda_video == 0.5 and cfg.model.loss.lambda_action == 1.0
    assert cfg.resume == "/weights/pretrain.pt" and cfg.model.skip_dit_load_from_pretrain
    assert VaeCacheConfig.from_config(cfg).mode.value == "off"
    dataset = instantiate(cfg.data.train)
    assert len(dataset) == 84 and dataset.apply_color_jitter_to_vlm
    assert dataset.image_color_jitter == {"brightness": 0.3, "contrast": 0.3, "saturation": 0.3, "gamma": 0.15}
    val = instantiate(cfg.data.val)
    assert val.image_color_jitter is None and val._sample_color_jitter_params() is None


def test_task_matches_upstream_robodojo_except_epochs_and_batch():
    """Upstream configs/task/robodojo.yaml is kept except epochs 10 -> 5 and global batch 1024 -> 256."""
    from sharpa_policy_zoo.internw0_delta.recipe import GLOBAL_BATCH, TASK

    upstream = yaml.safe_load((UPSTREAM / "configs" / "task" / "robodojo.yaml").read_text())
    upstream.pop("defaults")
    assert upstream.pop("num_epochs") == 10 and TASK["num_epochs"] == 5
    # Upstream reaches 1024 on 32 GPUs with accumulation 4; the D01 recipe uses 256, checkpointing every 2020 steps.
    assert upstream.pop("gradient_accumulation_steps") == accumulation_steps(32, global_batch=1024)
    assert GLOBAL_BATCH == 256 and accumulation_steps(32) == 1
    assert upstream.pop("save_every") == 2500 and TASK["save_every"] == 2020
    assert upstream.pop("resume").startswith("${oc.env:WAM_PRETRAIN_CHECKPOINT")
    assert upstream.pop("video_latent_cache") == "off"
    for key, value in upstream.pop("model").items():
        if isinstance(value, dict):
            assert value.items() <= TASK["model"][key].items(), key
        else:
            assert TASK["model"][key] == value, key
    for key, value in upstream.items():
        assert TASK[key] == value, key


def test_color_jitter_matches_upstream_and_rules_out_encoder_caches(d01_run, data_cfg):
    from wam.training.config_validation import validate_training_config

    upstream = yaml.safe_load((UPSTREAM / "configs" / "data" / "robodojo.yaml").read_text())
    assert data_cfg["train"]["image_color_jitter"] == upstream["train"]["image_color_jitter"]
    assert "image_color_jitter" not in data_cfg["val"] and "image_color_jitter" not in upstream["val"]
    # Upstream refuses frozen VAE/VLM caches while the jitter is on, which is why encoders run online.
    with pytest.raises(ValueError, match="image_color_jitter"):
        validate_training_config(compose(d01_run, "video_latent_cache=read"))


def run_cli(*args):
    env = {"PYTHONPATH": str(REPO), "CUDA_VISIBLE_DEVICES": "", "PATH": "/usr/bin:/bin"}
    return subprocess.run([sys.executable, *args], cwd=REPO, env=env, capture_output=True, text=True, timeout=120)


@pytest.mark.parametrize("module", ["prepare", "train", "stats", "export_checkpoint", "policy_model", "recipe"])
def test_cli_help_does_not_build_a_model(module):
    if module == "recipe":
        result = run_cli("-m", f"sharpa_policy_zoo.internw0_delta.{module}")
        assert json.loads(result.stdout)["total_steps"] == 50500
        return
    result = run_cli("-m", f"sharpa_policy_zoo.internw0_delta.{module}", "--help")
    assert result.returncode == 0, result.stderr
    assert "usage" in result.stdout
    assert "torch" not in result.stderr


def test_train_dry_run_reports_invocation(d01_run):
    result = run_cli(
        "-m",
        "sharpa_policy_zoo.internw0_delta.train",
        "--prepared",
        str(d01_run["tmp"] / "prepared"),
        "--weights-root",
        "/weights",
        "--out",
        str(d01_run["tmp"] / "out"),
        "--world-size",
        "8",
        "--dry-run",
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout.split("\nscripts/train.py")[0])
    assert "gradient_accumulation_steps=4" in payload["overrides"]
    assert "resume=/weights/pretrain.pt" in payload["overrides"]
    assert payload["environment"]["ACCELERATE_USE_DEEPSPEED"] == "true"
    assert "video_latent_cache=off" in payload["overrides"]


def test_export_and_metadata_check(d01_run, tmp_path):
    from sharpa_policy_zoo.internw0_delta.export_checkpoint import export
    from sharpa_policy_zoo.internw0_delta.inference import load_export
    from sharpa_policy_zoo.internw0_delta.policy_model import check_export_spec

    run = tmp_path / "run"
    weights = run / "checkpoints" / "weights"
    weights.mkdir(parents=True)
    torch.save({"step": 7}, weights / "slot_0.pt")
    torch.save({"step": 9}, weights / "slot_1.pt")
    slots = [{"slot": 0, "step": 7, "path": "slot_0.pt"}, {"slot": 1, "step": 9, "path": "slot_1.pt"}]
    (weights / "weights_manifest.json").write_text(json.dumps({"slots": slots}))
    data = yaml.safe_load((d01_run["hydra"] / "data" / "d01.yaml").read_text())
    (run / "config.yaml").write_text(yaml.safe_dump({"data": data, "model": {}}))
    out = export(run)
    spec = load_export(out)
    assert spec["step"] == 9 and spec["track"] == "mobile" and spec["geometry"]["execute_steps"] == 10
    check_export_spec(spec)
    assert {p.name for p in out.iterdir()} == {
        "weights.pt",
        "statistics.json",
        "config.yaml",
        "d01_config.json",
        "EXPORT_COMPLETE",
    }
    bad = dict(spec, joint_names=list(reversed(spec["joint_names"])))
    with pytest.raises(AssertionError):
        check_export_spec(bad)
    assert export(run, tmp_path / "older", step=7).joinpath("EXPORT_COMPLETE").read_text().strip() == "7"
    assert MOBILE.dim(D01) == 69


def test_released_export_carries_no_step(d01_run, tmp_path):
    from sharpa_policy_zoo.internw0_delta.export_checkpoint import export_spec
    from sharpa_policy_zoo.internw0_delta.inference import RELEASE_MARKER, load_export
    from sharpa_policy_zoo.internw0_delta.policy_model import check_export_spec

    data = yaml.safe_load((d01_run["hydra"] / "data" / "d01.yaml").read_text())
    release = tmp_path / "release"
    release.mkdir()
    torch.save({}, release / "weights.pt")
    spec = export_spec({"data": data}, Path(data["train"]["pretrained_norm_stats"]), release / "weights.pt", None)
    (release / "d01_config.json").write_text(json.dumps(spec))
    (release / "EXPORT_COMPLETE").write_text(f"{RELEASE_MARKER}\n")
    loaded = load_export(release)
    assert "step" not in loaded and loaded["track"] == "mobile"
    check_export_spec(loaded)
    (release / "d01_config.json").write_text(json.dumps(dict(spec, step=9)))
    with pytest.raises(AssertionError):
        load_export(release)
