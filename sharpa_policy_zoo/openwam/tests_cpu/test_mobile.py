# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""CPU integration checks using synthetic H5, features and tiny projection fixtures.

No OpenWAM architecture, encoder, checkpoint or CUDA device is constructed or loaded.
"""

import h5py
import json
import numpy as np
import torch
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf
from safetensors.torch import save_file

from sharpa_policy_protocol.codec import encode_jpeg
from sharpa_policy_protocol.dataset import _PART_PATHS, DatasetManifest, EpisodeReader
from sharpa_policy_protocol.frames import action_matrix_from_frames, make_obs_frame
from sharpa_policy_protocol.spec import CORE, D01, MOBILE, SCHEMA_VERSION
from sharpa_policy_zoo.openwam.cache.cache_data import WindowClips, prepare_dataset
from sharpa_policy_zoo.openwam.cache.cached_dataset import CachedOpenWAMDataset
from sharpa_policy_zoo.openwam.contract import normalization_contract, validate_bounds
from sharpa_policy_zoo.openwam.data import DEFAULT_CONFIG_PATH, DataConfig, OpenWAMDataset, joint_tensor
from sharpa_policy_zoo.openwam.preprocess import encode_shard, make_index, save_tensors, sha256, write_json


def write_episode(root, session, rows, offset=0):
    folder = root / session
    folder.mkdir(parents=True)
    write_json(
        folder / "meta.json",
        dict(
            status="complete",
            native_metadata={"finalized": True},
            task={"id": "T21", "name": "Push the chair under the table."},
            success=True,
        ),
    )
    state = np.arange(rows * 69, dtype=np.float32).reshape(rows, 69) / 1000 + offset
    action = state + np.linspace(0.3, 0.9, 69, dtype=np.float32)
    # Measured base velocity and commanded velocity are deliberately different.
    state[:, -3:] = np.arange(rows)[:, None] * np.array([0.01, -0.02, 0.03]) + offset
    action[:, -3:] = np.arange(rows)[:, None] * np.array([0.04, -0.03, 0.02]) + [0.4, -0.5, 0.6] + offset
    with h5py.File(folder / "recording.hdf5", "w") as file:
        file.attrs["complete"] = 1
        file.attrs["metadata_json"] = json.dumps(
            dict(
                format="sharpa-sim-episode",
                state_parts={
                    group: {"joint_names": list(D01.part(key).joint_names)}
                    for key, (group, _) in _PART_PATHS.items()
                    if group is not None
                },
            )
        )
        for kind, values in (("state", state), ("action", action)):
            for key, (_, path) in _PART_PATHS.items():
                file.create_dataset(f"{kind}/{path}", data=MOBILE.split(values, D01)[key])
                file.create_dataset(f"validity/{kind}/{path}", data=np.ones(rows, dtype=bool))
        for stream, height, width, color in (
            ("binocular", 480, 1280, [210, 20, 5]),
            ("wrist_left", 480, 480, [20, 180, 20]),
            ("wrist_right", 480, 480, [20, 20, 180]),
        ):
            pixels = np.full((height, width, 3), color, np.uint8)
            if stream == "binocular":
                pixels[:, width // 2 :] = [0, 0, 230]
            encoded = encode_jpeg(pixels)
            file.create_dataset(f"observation/cameras/{stream}/data", data=np.frombuffer(encoded * rows, np.uint8))
            file.create_dataset(f"observation/cameras/{stream}/len", data=np.arange(1, rows + 1) * len(encoded))
    return state, action


class SyntheticEncoder:
    def encode_video(self, clips):
        # Small deterministic frozen features, not output from a real VAE.
        latent = torch.arange(len(clips) * 48 * 3 * 24 * 20, dtype=torch.float32)
        latent = latent.reshape(len(clips), 48, 3, 24, 20).to(torch.bfloat16)
        return dict(input_latents=latent, first_frame_latents=latent[:, :, :1].clone())


@pytest.fixture
def prepared(tmp_path):
    root = tmp_path / "data"
    state, action = write_episode(root, "day/T21/train", 40)
    write_episode(root, "day/T21/val", 8, offset=100)
    manifest = DatasetManifest(root, "push the chair", ["day/T21/train"], ["day/T21/val"], {})
    config = DataConfig(track="mobile", color_jitter=0, action_mode="absolute")
    cache = tmp_path / "cache"
    cache.mkdir()
    sessions = prepare_dataset(manifest, cache, config)
    manifest.save(cache / "manifest.json")
    args = SimpleNamespace(seed=42, smoke=True, shard_size=128)
    index = make_index(sessions, config, args)
    contract = dict(
        schema=1,
        data_config=asdict(config),
        seed=42,
        smoke=True,
        sources={s: {"prompt": e["prompt"]} for s, e in sessions.items()},
    )
    write_json(cache / "contract.json", contract)
    for session, entry in index["sessions"].items():
        reader = EpisodeReader(manifest.episode_path(session), interface=MOBILE)
        try:
            clips = WindowClips(reader, session, entry["split"], 42, config)
            for shard in entry["shards"]:
                encode_shard(SyntheticEncoder(), clips, entry, shard["start_rows"], config, 2, cache / shard["path"])
        finally:
            reader.close()
        save_tensors(cache / entry["text"], dict(context=torch.zeros(1, 4, 8), seq_lens=torch.tensor([4])))
    write_json(cache / "index.json", index)
    write_json(
        cache / "COMPLETE.json",
        dict(
            schema=1,
            windows={"train": 2, "val": 2},
            contract_sha256=sha256(cache / "contract.json"),
            normalization_sha256=sha256(cache / "normalization.json"),
            index_sha256=sha256(cache / "index.json"),
        ),
    )
    return SimpleNamespace(root=root, manifest=manifest, config=config, cache=cache, state=state, action=action)


def test_mobile_contract_and_committed_configs():
    assert DataConfig.load(DEFAULT_CONFIG_PATH).interface == MOBILE
    assert MOBILE.dim(D01) == 69 and CORE.dim(D01) == 66
    stats = normalization_contract("mobile")
    assert stats["joint_names"][-3:] == ["base_vx", "base_vy", "base_wz"]
    assert stats["units"][-3:] == ["m/s", "m/s", "rad/s"]
    assert DataConfig.load(DEFAULT_CONFIG_PATH.with_name("core.json")).interface == CORE
    assert not torch.cuda.is_initialized()


def test_mobile_h5_future_commands_and_images(prepared):
    ds = OpenWAMDataset(prepared.manifest, "train", augment=False, config=prepared.config)
    try:
        sample = ds[0]
        np.testing.assert_array_equal(sample["proprio"], prepared.state[:1])
        np.testing.assert_array_equal(sample["action"], prepared.action[1:33])
        assert sample["video"][0].size == (320, 384) and len(sample["video"]) == 9
        head = np.asarray(sample["video"][0])[:256]
        assert head[..., 0].mean() > head[..., 2].mean() + 150
        tail = ds[len(ds) - 1]
        assert tail["action_mask"][:, 0].sum() == 1 and tail["video_mask"].sum() == 1
        np.testing.assert_array_equal(tail["action"][:, -3:], np.tile(prepared.action[-1, -3:], (32, 1)))
    finally:
        ds.close()


@pytest.mark.parametrize("damage", ["missing", "invalid", "nan"])
def test_mobile_rejects_unusable_chassis(tmp_path, damage):
    write_episode(tmp_path, "episode", 3)
    path = tmp_path / "episode/recording.hdf5"
    with h5py.File(path, "a") as file:
        if damage == "missing":
            del file["action/chassis/vel"]
        elif damage == "invalid":
            file["validity/action/chassis/vel"][1] = False
        else:
            file["state/chassis/vel"][1, 0] = np.nan
    with pytest.raises((KeyError, AssertionError, ValueError)):
        manifest = DatasetManifest(tmp_path, "fixture", ["episode"], [], {})
        OpenWAMDataset(manifest, "train", config=DataConfig(track="mobile"))


def test_train_only_ranges_and_cached_roundtrip(prepared, monkeypatch):
    stats = json.loads((prepared.cache / "normalization.json").read_text())
    np.testing.assert_array_equal(stats["state"]["maximum"], prepared.state.max(axis=0))
    np.testing.assert_array_equal(stats["action"]["minimum"], prepared.action[1:].min(axis=0))
    ranges = validate_bounds(stats, "mobile")
    monkeypatch.setattr(h5py, "File", lambda *a, **k: pytest.fail("cached training opened source H5"))
    cached = CachedOpenWAMDataset(prepared.cache, "train")
    sample = cached[0]
    np.testing.assert_array_equal(sample["action"], joint_tensor(prepared.action[1:33], ranges["action"], "mobile"))
    lo, hi = ranges["action"]
    decoded = (sample["action"].numpy() + 1) * 0.5 * (hi - lo) + lo
    np.testing.assert_allclose(decoded[:, -3:], prepared.action[1:33, -3:], atol=2e-7)
    assert sample["proprio"].shape == (1, 69) and sample["action_mask"].shape == (32, 69)


@pytest.mark.parametrize("name", ["normalization", "index", "contract"])
def test_cache_metadata_tampering_rejected(prepared, name):
    path = prepared.cache / f"{name}.json"
    path.write_text(path.read_text() + " ")
    with pytest.raises(ValueError, match="hash mismatch"):
        CachedOpenWAMDataset(prepared.cache, "train")


@pytest.mark.parametrize("field,value", [("track", "core"), ("units", "rad")])
def test_core_statistics_cannot_be_used_for_mobile(prepared, field, value):
    stats = json.loads((prepared.cache / "normalization.json").read_text())
    stats[field] = value
    with pytest.raises(ValueError, match="normalization"):
        validate_bounds(stats, "mobile")


def test_cached_batch_uses_69_axes_and_native_padding(prepared):
    from torch.utils.data import default_collate

    from sharpa_policy_zoo.openwam.cache.cached_inputs import prepare_cached_inputs

    dataset = CachedOpenWAMDataset(prepared.cache, "train")
    batch = default_collate([dataset[0], dataset[1]])
    model = SimpleNamespace(
        device="cpu",
        dtype=torch.float32,
        video_backbone=SimpleNamespace(temporal_compression=4, vae=SimpleNamespace(upsampling_factor=16)),
        _use_gradient_checkpointing=True,
        _use_gradient_checkpointing_offload=False,
        _max_timestep_boundary=1,
        _min_timestep_boundary=0,
    )
    inputs = prepare_cached_inputs(model, batch, "mobile")
    assert inputs["actions"].shape == (2, 32, 69) and inputs["proprio"].shape == (2, 69)
    assert inputs["height"] == 384 and inputs["width"] == 320
    assert inputs["video_is_pad"].tolist() == [[False, False], [True, True]]
    assert inputs["action_is_pad"][1, 0].sum() == 0
    assert inputs["action_is_pad"][1, 1:].all()
    with pytest.raises(ValueError, match="66"):
        prepare_cached_inputs(model, batch, "core")


def test_failed_demonstration_is_rejected(prepared):
    path = prepared.root / "day/T21/train/meta.json"
    meta = json.loads(path.read_text())
    meta["success"] = False
    write_json(path, meta)
    with pytest.raises(ValueError, match="failed demonstration"):
        OpenWAMDataset(prepared.manifest, "train", config=prepared.config)


def test_manifest_path_escape_and_alias_rejected(prepared):
    with pytest.raises(ValueError, match="Invalid session"):
        from sharpa_policy_zoo.openwam.data import checked_episode

        checked_episode(prepared.manifest, "../elsewhere")
    (prepared.root / "alias").symlink_to(prepared.root / "day/T21/train", target_is_directory=True)
    prepared.manifest.val = ["alias"]
    with pytest.raises(AssertionError, match="Aliased"):
        OpenWAMDataset(prepared.manifest, "train", config=prepared.config)


class TinyProjectionFixture(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.action_backbone = torch.nn.Module()
        self.action_backbone.action_encoder = torch.nn.Linear(dim, 4)
        self.action_backbone.action_decoder = torch.nn.Linear(4, dim)
        self.proprio_encoder = torch.nn.Linear(dim, 8)
        self.unrelated = torch.nn.Linear(2, 2)

    def set_dtype_device(self, dtype, device):
        assert torch.device(device).type == "cpu"
        self.to(dtype=dtype, device=device)

    def freeze_modules(self, names):
        pass

    def init_training_schedulers(self, steps):
        pass

    def set_training_runtime(self, **kwargs):
        pass


def foundation_config(dim):
    return OmegaConf.create(
        dict(
            model=dict(
                architecture=dict(
                    action_dim=dim,
                    state_dim=dim,
                    framework="dual_system",
                    variant="joint_self_attn",
                    use_proprioception=True,
                ),
                video_backbone=dict(name="wan22_ti2v_5b"),
                freeze=[],
            )
        )
    )


def test_only_four_foundation_axes_are_reinitialized(tmp_path, monkeypatch):
    from openwam.train.utils.ckpt_model_loader import merge_ckpt_model_cfg

    from sharpa_policy_zoo.openwam import d01_policy as module

    source = TinyProjectionFixture(80)
    cfg = foundation_config(80)
    OmegaConf.save(cfg, tmp_path / "config.yaml")
    save_file(source.state_dict(), tmp_path / "checkpoint_step_1.safetensors")

    def tiny_loader(path, *, weights_required, override_cfg):
        assert not weights_required
        merge_ckpt_model_cfg(cfg, override_cfg, str(path))
        return None, TinyProjectionFixture(69), cfg

    monkeypatch.setattr(module, "build_architecture_from_ckpt_dir", tiny_loader)
    model, resolved, report = module.build_d01_policy(tmp_path, device="cpu", dtype=torch.float32, track="mobile")
    assert resolved.model.architecture.action_dim == resolved.model.architecture.state_dim == 69
    changed = set(report["reinitialized"])
    assert changed == {
        "action_backbone.action_encoder.weight",
        "action_backbone.action_decoder.weight",
        "action_backbone.action_decoder.bias",
        "proprio_encoder.weight",
    }
    for key, value in model.state_dict().items():
        if key not in changed:
            assert torch.equal(value, source.state_dict()[key]), key
    bad_state = source.state_dict()
    bad_state["unrelated.weight"] = bad_state["unrelated.weight"][:1]
    save_file(bad_state, tmp_path / "checkpoint_step_1.safetensors")
    with pytest.raises(ValueError, match="unrelated.weight"):
        module.build_d01_policy(tmp_path, device="cpu", dtype=torch.float32, track="mobile")
    assert not torch.cuda.is_initialized()


def test_export_and_mobile_inference_contract(prepared, tmp_path, monkeypatch):
    from sharpa_policy_zoo.openwam import policy_model as module
    from sharpa_policy_zoo.openwam.export_checkpoint import export_final

    weights = tmp_path / "weights"
    (weights / "tokenizer").mkdir(parents=True)
    (weights / "tokenizer/test.json").write_text("{}")
    final = tmp_path / "final"
    cfg = foundation_config(69)
    export_final(final, cfg, TinyProjectionFixture(69).state_dict(), weights, prepared.cache, 20)
    with pytest.raises(ValueError, match="dimensions"):
        export_final(tmp_path / "bad-final", foundation_config(66), {}, weights, prepared.cache, 20)
    spec = json.loads((final / "d01_config.json").read_text())
    assert spec["track"] == "mobile" and spec["version"] == 2
    assert spec["units"][-3:] == ["m/s", "m/s", "rad/s"]

    class GeneratorFixture(TinyProjectionFixture):
        def __init__(self):
            torch.nn.Module.__init__(self)
            self.action_backbone = SimpleNamespace(shift_action=1)
            self.video_backbone = SimpleNamespace(shift_video=1)
            self.video_scheduler = self.action_scheduler = object()

        def generate(self, **kwargs):
            assert kwargs["proprio"].shape == (1, 69)
            return {"actions": np.tile(kwargs["proprio"].numpy()[0] / 2, (32, 1))}

    monkeypatch.setattr(module, "make_schedule", lambda *a, **k: object())
    monkeypatch.setattr(module, "build_architecture_from_ckpt_dir", lambda *a, **k: (None, GeneratorFixture(), cfg))
    policy = module.OpenWAMPolicyModel(final, device="cpu")
    hello = dict(schema_version=SCHEMA_VERSION, embodiment=D01.name, track="mobile", num_envs=2, control_hz=30)
    assert policy.hello(hello)["track"] == "mobile"
    with pytest.raises(AssertionError, match="unsupported"):
        policy.hello(dict(hello, track="core"))
    images = {camera.key: np.zeros((camera.height, camera.width, 3), dtype=np.uint8) for camera in D01.cameras}
    frame = make_obs_frame(0, "Push the chair under the table.", images, MOBILE.split(prepared.state[5], D01))
    policy.update_obs([frame, dict(frame, env_idx=1)])
    before = policy.get_action([1, 0])
    result = action_matrix_from_frames(before[1], MOBILE, D01)
    assert result.shape == (32, 69) and np.isfinite(result).all()
    lo_s, hi_s = policy.policy.ranges["state"]
    lo_a, hi_a = policy.policy.ranges["action"]
    normalized = 2 * (prepared.state[5] - lo_s) / (hi_s - lo_s) - 1
    expected = (normalized / 2 + 1) * 0.5 * (hi_a - lo_a) + lo_a
    np.testing.assert_allclose(result[0, -3:], expected[-3:], atol=1e-6)
    with pytest.raises(KeyError):
        policy.update_obs([dict(frame, env_idx=0), dict(frame, env_idx=1, state={})])
    with pytest.raises(ValueError, match="environment ids"):
        policy.reset([-1])
    policy.reset([1])
    with pytest.raises(ValueError, match="observation"):
        policy.get_action([1])
    np.testing.assert_array_equal(action_matrix_from_frames(policy.get_action([0])[0], MOBILE, D01), result)
    for invalid in (np.zeros((32, 66)), np.full((32, 69), np.nan), np.full((32, 69), np.inf)):
        monkeypatch.setattr(policy.policy.model, "generate", lambda **kwargs: {"actions": invalid})
        with pytest.raises(ValueError, match="prediction"):
            policy.get_action([0])
    assert not torch.cuda.is_initialized()


def test_training_config_resume_preserves_track_and_schedule(prepared, tmp_path, monkeypatch):
    import sys

    from sharpa_policy_zoo.openwam import train

    config = tmp_path / "mobile.json"
    write_json(config, dict(**asdict(prepared.config), training={"epochs": 5, "batch_size": 2, "grad_accum": 2}))
    run = tmp_path / "run"
    run.mkdir()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train",
            "--config",
            str(config),
            "--cache-dir",
            str(prepared.cache),
            "--weights-dir",
            str(tmp_path / "weights"),
            "--run-dir",
            str(run),
            "--train-only",
        ],
    )
    args = train.parse_args()
    cfg = train.run_settings(args, world=2)
    assert cfg["track"] == "mobile" and cfg["train_only"] and cfg["epochs"] == 5
    write_json(run / "train_config.json", cfg)
    args.resume = True
    assert train.run_settings(args, world=2) == cfg
    args.epochs = 6
    with pytest.raises(ValueError, match="Resume requires"):
        train.run_settings(args, world=2)


@pytest.mark.parametrize("damage", [False, True])
def test_epoch_checkpoint_commit_restore_and_failure(tmp_path, monkeypatch, damage):
    from sharpa_policy_zoo.openwam import train

    monkeypatch.setattr(train.dist, "broadcast_object_list", lambda *a, **k: None)
    monkeypatch.setattr(train.dist, "barrier", lambda: None)
    monkeypatch.setattr(torch.cuda, "get_rng_state", lambda: torch.tensor([1], dtype=torch.uint8))
    monkeypatch.setattr(torch.cuda, "set_rng_state", lambda state: None)

    class CPUCheckpointFixture:
        fail = False

        def __init__(self):
            self.model = torch.nn.Linear(69, 2)
            self.optimizer = torch.optim.SGD(self.model.parameters(), lr=0.01, momentum=0.9)
            self.model(torch.ones(1, 69)).sum().backward()
            self.optimizer.step()

        def save_checkpoint(self, folder, tag, client_state, save_latest):
            path = Path(folder) / tag
            path.mkdir()
            torch.save(
                dict(model=self.model.state_dict(), optimizer=self.optimizer.state_dict(), client=client_state),
                path / "state.pt",
            )
            if self.fail:
                raise RuntimeError("synthetic interrupted save")

        def load_checkpoint(self, folder, tag):
            stored = torch.load(Path(folder) / tag / "state.pt", weights_only=False)
            self.model.load_state_dict(stored["model"])
            self.optimizer.load_state_dict(stored["optimizer"])
            return folder, dict(stored["client"], ds_version="0.18.9", ds_config={"zero_optimization": {"stage": 2}})

    engine = CPUCheckpointFixture()
    cfg = {"cache_contract_sha256": "fixture-contract"}
    before = {key: value.clone() for key, value in engine.model.state_dict().items()}
    cpu_rng = torch.get_rng_state()
    train.save_epoch(engine, tmp_path, 1, 20, 0, cfg)
    first = train.latest_checkpoint(tmp_path)
    if damage:
        engine.fail = True
        with pytest.raises(RuntimeError, match="interrupted save"):
            train.save_epoch(engine, tmp_path, 2, 40, 0, cfg)
        assert train.latest_checkpoint(tmp_path) == first
    with torch.no_grad():
        for parameter in engine.model.parameters():
            parameter.zero_()
    torch.manual_seed(1234)
    assert train.restore(engine, tmp_path, 0, cfg) == (1, 20)
    assert torch.equal(torch.get_rng_state(), cpu_rng)
    for key, value in engine.model.state_dict().items():
        assert torch.equal(value, before[key])
    assert engine.optimizer.state_dict()["state"]
    if not damage:
        train.save_epoch(engine, tmp_path, 2, 40, 0, cfg)
        second = train.latest_checkpoint(tmp_path)
        assert first.exists() and second.name == "step_40"
        train.save_epoch(engine, tmp_path, 3, 60, 0, cfg)
        assert first.exists() and not second.exists() and train.latest_checkpoint(tmp_path).name == "step_60"
    assert not torch.cuda.is_initialized()


def test_zero2_checkpoint_export_on_cpu_checks_input_hashes(prepared, tmp_path):
    from safetensors.torch import load_file

    from sharpa_policy_zoo.openwam.export_checkpoint import export_checkpoint

    weights = tmp_path / "foundation"
    (weights / "tokenizer").mkdir(parents=True)
    (weights / "tokenizer/test.json").write_text("{}")
    OmegaConf.save(foundation_config(80), weights / "config.yaml")
    save_file(TinyProjectionFixture(80).state_dict(), weights / "checkpoint_step_1.safetensors")
    contract_path = prepared.cache / "contract.json"
    contract = json.loads(contract_path.read_text())
    contract["weights"] = {str(p.relative_to(weights)): sha256(p) for p in weights.rglob("*") if p.is_file()}
    write_json(contract_path, contract)
    complete = json.loads((prepared.cache / "COMPLETE.json").read_text())
    complete["contract_sha256"] = sha256(contract_path)
    write_json(prepared.cache / "COMPLETE.json", complete)
    run = tmp_path / "run"
    checkpoint = run / "checkpoints/step_20"
    (checkpoint / "engine").mkdir(parents=True)
    marker = dict(epoch=1, step=20, cache_contract_sha256=sha256(contract_path))
    write_json(checkpoint / "COMPLETE.json", marker)
    native = TinyProjectionFixture(69).state_dict()
    module = {f"architecture.{name}": tensor for name, tensor in native.items()}
    # Synthetic metadata follows the exact ZeRO-2 file layout consumed by the exporter.
    torch.save(
        dict(
            ds_config={"zero_optimization": {"stage": 2}},
            mp_world_size=1,
            param_shapes=[{k: v.shape for k, v in module.items()}],
            buffer_names=[],
            module=module,
            **marker,
        ),
        checkpoint / "engine/mp_rank_00_model_states.pt",
    )
    write_json(
        run / "train_config.json",
        dict(
            cache_dir=str(prepared.cache),
            weights_dir=str(weights),
            cache_contract_sha256=sha256(contract_path),
            normalization_sha256=sha256(prepared.cache / "normalization.json"),
        ),
    )
    final = export_checkpoint(run, 20, tmp_path / "export")
    restored = load_file(final / "checkpoint_step_20.safetensors")
    assert restored.keys() == native.keys()
    assert all(torch.equal(restored[k], native[k]) for k in native)
    with (prepared.cache / "normalization.json").open("a") as file:
        file.write(" ")
    with pytest.raises(ValueError, match="Changed run asset"):
        export_checkpoint(run, 20, tmp_path / "bad-export")


@pytest.mark.parametrize("module", ["train", "preprocess", "export_checkpoint", "policy_model"])
def test_cli_help_does_not_initialize_cuda(module):
    import os
    import subprocess
    import sys

    name = f"sharpa_policy_zoo.openwam.{module}"
    script = (
        "import runpy,sys,torch; sys.argv=[sys.argv[1],'--help']\n"
        "try: runpy.run_module(sys.argv[0],run_name='__main__')\n"
        "except SystemExit as e: assert e.code == 0\n"
        "assert not torch.cuda.is_initialized(); print('CPU_HELP_OK')\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script, name],
        text=True,
        capture_output=True,
        env=dict(os.environ, CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1"),
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert "CPU_HELP_OK" in result.stdout


def test_checkpoint_engine_reads_mapped_tensors(tmp_path):
    from sharpa_policy_zoo.openwam.checkpoint_io import configure_checkpoint_io

    path = tmp_path / "state.pt"
    torch.save({"value": torch.arange(69)}, path)
    checkpoint = SimpleNamespace(name="TorchCheckpointEngine", zipfile_serialization=True)
    configure_checkpoint_io(SimpleNamespace(checkpoint_engine=checkpoint))
    assert torch.equal(checkpoint.load(path, map_location="cpu")["value"], torch.arange(69))


def test_official_normalization_constants_and_tiny_ranges():
    values = np.zeros((2, 69), np.float32)
    lo = np.zeros(69, np.float32)
    hi = np.ones(69, np.float32)
    hi[:2] = [0, 1e-8]
    values[:, 1] = 1e-8
    normalized = joint_tensor(values, (lo, hi), "mobile").numpy()
    np.testing.assert_array_equal(normalized[:, 0], [-1, -1])
    np.testing.assert_allclose(normalized[:, 1], [-0.98, -0.98], atol=1e-6)
    legacy = joint_tensor(values, (lo, hi), "mobile", normalization_version=1).numpy()
    assert np.all(legacy[:, 0] == 0) and np.all(legacy[:, 1] == 1)


def test_five_epoch_schedule_clamps_and_resumes():
    from openwam.train.utils.training_utils import build_cosine_scheduler

    from sharpa_policy_zoo.openwam.training_control import ClampedScheduler

    cfg = OmegaConf.create(dict(training=dict(learning_rate=1e-4, warmup_ratio=0.05, lr_min_ratio=0.01)))
    reference_opt = torch.optim.AdamW([torch.nn.Parameter(torch.ones(1))], lr=1e-4)
    actual_opt = torch.optim.AdamW([torch.nn.Parameter(torch.ones(1))], lr=1e-4)
    reference = build_cosine_scheduler(reference_opt, total_opt_steps=100, cfg=cfg)
    actual = ClampedScheduler(build_cosine_scheduler(actual_opt, total_opt_steps=100, cfg=cfg), actual_opt, 100, 1e-6)
    for step in range(120):
        reference_opt.step()
        actual_opt.step()
        reference.step()
        actual.step()
        if step < 99:
            assert actual.get_last_lr() == reference.get_last_lr()
        else:
            assert actual.get_last_lr() == [1e-6]
    state = actual.state_dict()
    other_opt = torch.optim.AdamW([torch.nn.Parameter(torch.ones(1))], lr=1e-4)
    other = ClampedScheduler(build_cosine_scheduler(other_opt, total_opt_steps=100, cfg=cfg), other_opt, 100, 1e-6)
    other.load_state_dict(state)
    other_opt.step()
    other.step()
    assert other.steps == 121 and other.get_last_lr() == [1e-6]


def test_resume_batch_offset_reads_only_uncommitted_indices():
    from torch.utils.data import BatchSampler, SequentialSampler

    from sharpa_policy_zoo.openwam.training_control import OffsetBatchSampler

    sampler = OffsetBatchSampler(BatchSampler(SequentialSampler(range(41)), 16, drop_last=False))
    sampler.offset = 2
    assert len(sampler) == 1 and list(sampler) == [list(range(32, 41))]


def test_cached_context_uses_official_truncation(prepared, monkeypatch):
    from torch.utils.data import default_collate

    from sharpa_policy_zoo.openwam.cache.cached_inputs import prepare_cached_inputs

    monkeypatch.setenv("OPENWAM_CONTEXT_TRUNC", "1")
    ds = CachedOpenWAMDataset(prepared.cache, "train")
    batch = default_collate([ds[0]])
    batch["context"] = torch.zeros(1, 512, 8)
    batch["seq_lens"] = torch.tensor([10])
    model = SimpleNamespace(
        device="cpu",
        dtype=torch.float32,
        video_backbone=SimpleNamespace(temporal_compression=4, vae=SimpleNamespace(upsampling_factor=16)),
        _use_gradient_checkpointing=True,
        _use_gradient_checkpointing_offload=False,
        _max_timestep_boundary=1,
        _min_timestep_boundary=0,
    )
    assert prepare_cached_inputs(model, batch, "mobile")["context"].shape == (1, 63, 8)


def test_online_dataset_bounds_open_h5_files(prepared):
    ds = OpenWAMDataset(prepared.manifest, "train", config=prepared.config, augment=False)
    original = ds.readers[0]
    # Distinct reader objects share one valid fixture file; exercise >8 sessions cheaply.
    ds.readers = [EpisodeReader(original.path, interface=MOBILE) for _ in range(12)]
    ds.prompts = ["fixture"] * 12
    ds.sessions = [f"fixture-{i}" for i in range(12)]
    ds.window_ends = [original.num_samples * (i + 1) for i in range(12)]
    for i in range(12):
        ds[i * original.num_samples]
        assert sum(reader._file is not None for reader in ds.readers) <= 8
    assert ds.readers[0]._file is None and ds.readers[-1]._file is not None
    first = ds[0]
    np.testing.assert_array_equal(first["action"], prepared.action[1:33])
    ds.close()
    assert not ds._open_readers and all(reader._file is None for reader in ds.readers)


def test_default_configs_follow_robodojo_augmentation():
    for name in ("mobile.json", "core.json"):
        path = DEFAULT_CONFIG_PATH.with_name(name)
        assert DataConfig.load(path).color_jitter == 0.2
        assert json.loads(path.read_text())["training"]["online_video"] is True
