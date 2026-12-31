# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Deform3 tactile tokens: encoder shapes, zero-initialized lift and context appending."""

import os
import torch
import types
from pathlib import Path

import pytest

from sharpa_policy_zoo.openwam import tactile
from sharpa_policy_zoo.openwam.tests_cpu.test_mobile import prepared  # noqa: F401


def _maps(batch=2):
    maps = torch.empty((batch, 10, 60, 60, 3), dtype=torch.uint8)
    maps[...] = torch.tensor([128, 128, 64], dtype=torch.uint8)
    maps[0, 6, 20:30, 20:30] = torch.tensor([140, 120, 100], dtype=torch.uint8)
    return maps


class _Architecture(torch.nn.Module):
    context_dim = 32

    def __init__(self):
        super().__init__()
        self.proprio_encoder = torch.nn.Linear(3, 32)

    def _append_proprio_context_token(self, pipeline_inputs, proprio):
        updated = dict(pipeline_inputs)
        context = updated["context"]
        token = self.proprio_encoder(proprio)[:, None]
        updated["context"] = torch.cat([context, token], 1)
        updated["context_mask"] = torch.cat([updated["context_mask"], torch.ones(len(context), 1, dtype=torch.bool)], 1)
        return updated


def test_no_contact_maps_to_zero_input():
    x = tactile.normalize_deform3(_maps())
    assert x.shape == (2, 10, 3, 60, 60)
    assert x[1].abs().max() == 0 and x[0, 6].abs().max() > 0


def test_cnn_matches_the_aligned_design():
    cnn = tactile.TactileCNN()
    assert sum(p.numel() for p in cnn.parameters()) == 770688
    assert cnn(_maps()).shape == (2, 10, 256)


def test_attached_tokens_start_at_zero_and_follow_the_proprio_token():
    architecture = _Architecture()
    tactile.attach_tactile(architecture, "cnn")
    inputs = dict(context=torch.randn(2, 5, 32), context_mask=torch.ones(2, 5, dtype=torch.bool))
    updated = architecture._append_proprio_context_token(dict(inputs, _tactile_deform3=_maps()), torch.randn(2, 3))
    assert updated["context"].shape == (2, 16, 32) and updated["context_mask"].all()
    assert updated["context"][:, 6:].abs().max() == 0
    assert "_tactile_deform3" not in updated
    assert any(name.startswith("tactile_context.") for name in architecture.state_dict())
    with pytest.raises(ValueError, match="requires _tactile_deform3"):
        architecture._append_proprio_context_token(dict(inputs), torch.randn(2, 3))
    architecture.tactile_deform3_current = _maps(1)
    updated = architecture._append_proprio_context_token(dict(inputs), torch.randn(2, 3))
    assert updated["context"].shape == (2, 16, 32)
    assert tactile.tactile_spec(architecture)["encoder"] == "cnn"


REPO = Path(__file__).resolve().parents[3]
LINGBOT_SOURCE = os.environ.get("OPENWAM_LINGBOT_SOURCE")
LINGBOT_BUNDLE = os.environ.get("OPENWAM_LINGBOT_BUNDLE")
TACTILE_H5 = os.environ.get("OPENWAM_TACTILE_H5")
needs_lingbot = pytest.mark.skipif(
    not (LINGBOT_SOURCE and LINGBOT_BUNDLE),
    reason="set OPENWAM_LINGBOT_SOURCE (lingbot-touch checkout) and OPENWAM_LINGBOT_BUNDLE (Tiny weights)",
)


def test_deform3_decoding_inverts_the_tacmap_code():
    mm = torch.tensor([[0.0, 0.0, 0.0], [0.5, -0.5, 1.3]])
    codes = (torch.sign(mm) * (mm.abs() / 0.00022).sqrt()).round() + torch.tensor(tactile.ZERO_CODE)
    decoded = tactile.decode_deform3_mm(codes.clamp(0, 255).to(torch.uint8))
    assert decoded[0].abs().max() == 0
    assert torch.allclose(decoded[1], mm[1], rtol=0.03)


def test_geometry_asset_matches_the_repository_calibration():
    """The pi0.5 normals, valid mask and site kinds equal a rebuild from this checkout's calibration maps."""
    import json
    import numpy as np

    config = json.loads((REPO / "sharpa_d01/tactile/tactile_config.json").read_text())
    assert tuple(site["map_kind"] for site in config["sites"].values()) == tactile.SITE_KINDS
    step = config["resolution_step"]
    directory = REPO / "sharpa_d01/tactile/calibration"
    with np.load(Path(tactile.__file__).parent / "assets/deform3_geometry_v1.npz") as asset:
        kinds = [str(k) for k in asset["kinds"]]
        for kind in ("TH", "4F"):
            normal = np.load(directory / f"tactileSensor_map_{kind}_normal.npy")[::step, ::step].astype(np.float32)
            clearance = np.load(directory / f"tactileSensor_map_{kind}_clearance.npy")[::step, ::step]
            length = np.linalg.norm(normal, axis=-1)
            valid = (length > 1e-8) & (clearance > 0)
            inward = np.zeros_like(normal)
            inward[valid] = -normal[valid] / length[valid, None]
            index = kinds.index(kind)
            assert np.array_equal(asset["valid"][index], valid)
            assert np.allclose(asset["normals"][index], inward, atol=1e-6)
        assert np.round(asset["normal_gain"], 4).tolist() == [0.2301, 0.2861]


def _attached(kind, seed=42):
    architecture = _Architecture()
    tactile.attach_tactile(architecture, kind, seed=seed, lingbot_source=LINGBOT_SOURCE, lingbot_bundle=LINGBOT_BUNDLE)
    return architecture.tactile_context


@needs_lingbot
def test_b2_starts_equal_to_b1_and_trains_only_its_readout():
    b1, b2 = _attached("cnn"), _attached("cnn_lingbot")
    shared = b1.state_dict()
    extra = b2.state_dict().keys() - shared.keys()
    assert extra and all(key.startswith("lingbot.") for key in extra)
    assert all(torch.equal(shared[key], b2.state_dict()[key]) for key in shared)
    assert sum(p.numel() for p in b2.lingbot.parameters()) == 1_057_792
    assert not any("encoder" in key or "_input" in key for key in extra)
    maps = _maps()
    with torch.no_grad():
        assert b2.lingbot(maps).abs().max() == 0
        assert torch.equal(b1.encoder(maps), b2.encoder(maps, residual=b2.lingbot(maps)))
    b2.proj.weight.data.normal_()
    b2(maps).square().sum().backward()
    assert b2.lingbot.out.weight.grad.abs().max() > 0
    assert all(p.grad is None or p.requires_grad for p in b2.parameters())
    assert tactile.tactile_spec(types.SimpleNamespace(tactile_context=b2))["lingbot_gain"] == 1.0
    b2.to(torch.bfloat16)  # as DeepSpeed bf16 does: the readout casts, LingBot's input path stays float32
    assert b2(maps).dtype == torch.bfloat16 and b2.lingbot.input.normals.dtype == torch.float32


@needs_lingbot
def test_lingbot_input_follows_lingbots_reference_sampler():
    import numpy as np

    from data_interfaces.pretraining_sampling import prepare_pretraining_reference_input

    from sharpa_policy_zoo.openwam import lingbot_residual

    lingbot_input = lingbot_residual.LingBotInput(LINGBOT_SOURCE)
    codes = _maps()
    codes[1, 2, 10:40, 15:45] = torch.tensor([128, 128, 120], dtype=torch.uint8)
    signal = lingbot_input(codes)
    assert signal.shape == (4, 2, 5, 200, 3) and torch.equal(signal[:, 0], signal[:, 1])
    assert signal[..., :2].abs().max() == 0 and signal[..., 2].max() > 0
    gray = lingbot_input.gray(codes).double().numpy()
    rows = lingbot_residual.back_projection_rows()
    for side in (0, 1):
        g240 = np.einsum("ri,bfij,cj->bfrc", rows, gray[:, side * 5 : side * 5 + 5], rows)
        if side == 0:
            g240 = g240[..., ::-1, :]
        reference = prepare_pretraining_reference_input(
            torch.from_numpy(np.ascontiguousarray(g240[:, None])).float(),
            layout_id=lingbot_residual.LINGBOT_LAYOUT,
            num_points=lingbot_residual.LINGBOT_POINTS,
        )
        mine = signal[side * 2 : side * 2 + 2, :1]
        assert (mine - reference.signal.float()).abs().max() < 1e-4


@pytest.mark.skipif(not TACTILE_H5, reason="set OPENWAM_TACTILE_H5 to a recording.hdf5 of the dataset")
@needs_lingbot
def test_rebuilt_depth_and_gray_match_the_simulator():
    import h5py
    import numpy as np

    from sharpa_policy_zoo.openwam import lingbot_residual

    lingbot_input = lingbot_residual.LingBotInput(LINGBOT_SOURCE)
    with h5py.File(TACTILE_H5, "r") as file:
        group = file["simulation/trajectory/demo_0/physics/tactile"]
        image = group["image"]
        rows = np.flatnonzero(image[:].reshape(len(image), -1).max(1) > 0)[:300]
        codes = torch.from_numpy(group["deform3"][rows])
        depth_ref = torch.from_numpy(group["normal_distance_m"][rows] * 1000.0)
        gray_ref = torch.from_numpy(image[rows].astype(np.float32))
    depth = lingbot_input.depth_mm(codes)
    touched = depth_ref > 0
    corr = np.corrcoef(depth[touched].numpy(), depth_ref[touched].numpy())[0, 1]
    exact = (lingbot_input.gray(codes) == gray_ref).float().mean()
    z_corr = np.corrcoef(tactile.decode_deform3_mm(codes)[..., 2][touched].abs().numpy(), depth_ref[touched].numpy())[
        0, 1
    ]
    print(f"depth corr {corr:.4f}, gray exact {exact:.4f}, |Z| vs depth corr {z_corr:.3f}")
    assert corr > 0.99 and exact > 0.99


def test_tactile_export_serves_mobile_tactile_frames(prepared, tmp_path, monkeypatch):  # noqa: F811
    """A deform3 export validates and serves mobile_tactile frames, whose tactile_deform3 the mobile track rejects."""
    import numpy as np
    from types import SimpleNamespace

    from sharpa_policy_protocol.frames import action_matrix_from_frames, make_obs_frame, validate_obs_frame
    from sharpa_policy_protocol.spec import D01, MOBILE, MOBILE_TACTILE, SCHEMA_VERSION
    from sharpa_policy_zoo.openwam import d01_policy
    from sharpa_policy_zoo.openwam import policy_model as module
    from sharpa_policy_zoo.openwam.export_checkpoint import export_final
    from sharpa_policy_zoo.openwam.tests_cpu.test_mobile import TinyProjectionFixture, foundation_config

    weights = tmp_path / "weights"
    (weights / "tokenizer").mkdir(parents=True)
    (weights / "tokenizer/test.json").write_text("{}")
    cfg = foundation_config(69)
    spec = dict(encoder="cnn", input="deform3", token_dim=tactile.TOKEN_DIM, tokens=tactile.NUM_FINGERTIPS)
    final = tmp_path / "final"
    export_final(final, cfg, TinyProjectionFixture(69).state_dict(), weights, prepared.cache, 20, tactile=spec)
    seen = []

    class GeneratorFixture(TinyProjectionFixture):
        def __init__(self):
            torch.nn.Module.__init__(self)
            self.action_backbone = SimpleNamespace(shift_action=1)
            self.video_backbone = SimpleNamespace(shift_video=1)
            self.video_scheduler = self.action_scheduler = object()
            self.tactile_context = torch.nn.Linear(1, 1)
            self.tactile_deform3_current = None

        def generate(self, **kwargs):
            seen.append(self.tactile_deform3_current.clone())
            return {"actions": np.zeros((32, 69), dtype=np.float32)}

    def build(weights_path, *, device, track, tactile):
        assert track == "mobile" and tactile["encoder"] == "cnn"
        return GeneratorFixture(), cfg, {"reinitialized": []}

    monkeypatch.setattr(module, "make_schedule", lambda *a, **k: object())
    monkeypatch.setattr(d01_policy, "build_d01_policy", build)
    policy = module.OpenWAMPolicyModel(final, device="cpu")
    assert policy.supported_tracks == ("mobile_tactile",) and policy.policy.interface is MOBILE_TACTILE
    hello = dict(schema_version=SCHEMA_VERSION, embodiment=D01.name, track="mobile_tactile", num_envs=1, control_hz=30)
    assert policy.hello(hello)["track"] == "mobile_tactile"

    images = {camera.key: np.zeros((camera.height, camera.width, 3), dtype=np.uint8) for camera in D01.cameras}
    readings = {sensor.key: np.zeros(sensor.dim, dtype=np.float32) for sensor in D01.tactile}
    maps = {key: np.full((60, 60, 3), (128, 128, 64), dtype=np.uint8) for key in MOBILE_TACTILE.tactile_keys}
    maps[MOBILE_TACTILE.tactile_keys[6]][20:30, 20:30] = (140, 120, 100)
    frame = make_obs_frame(0, "push the chair", images, MOBILE.split(prepared.state[5], D01), readings, maps)
    with pytest.raises(AssertionError, match="tactile"):
        validate_obs_frame(frame, MOBILE, D01)
    assert policy.tactile_inputs == ("deform3",)
    policy.update_obs([frame])
    chunk = policy.get_action([0])[0]
    assert action_matrix_from_frames(chunk, MOBILE_TACTILE, D01).shape == (32, 69)
    assert seen[0].shape == (1, 10, 60, 60, 3) and seen[0].dtype == torch.uint8
    assert torch.equal(seen[0][0, 6, 25, 25], torch.tensor([140, 120, 100], dtype=torch.uint8))
    assert policy.policy.model.tactile_deform3_current is None

    no_maps = make_obs_frame(0, "push the chair", images, MOBILE.split(prepared.state[5], D01), readings)
    with pytest.raises(AssertionError, match="tactile_deform3"):
        policy.update_obs([no_maps])
