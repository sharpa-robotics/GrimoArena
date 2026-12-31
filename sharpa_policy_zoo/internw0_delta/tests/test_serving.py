# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Policy server with the real upstream session on a stub model: canvas/memory parity, replan, websockets."""

import numpy as np
import threading
import torch
from types import SimpleNamespace

import pytest

from sharpa_policy_protocol.spec import D01, MOBILE, SCHEMA_VERSION
from sharpa_policy_zoo.internw0_delta.contract import GEOMETRY, decode_actions, policy_interface
from sharpa_policy_zoo.internw0_delta.export_checkpoint import NUM_INFERENCE_STEPS
from sharpa_policy_zoo.internw0_delta.policy_model import InternW0PolicyModel

from .test_data import sample_at


def export_spec():
    from sharpa_policy_zoo.internw0_delta.contract import vector_names, vector_units

    return dict(
        step=1,
        embodiment=D01.name,
        track="mobile",
        action_mode="arm_hand_delta_torso_base_absolute",
        joint_names=vector_names("mobile"),
        units=vector_units("mobile"),
        cameras=list(MOBILE.camera_keys),
        control_hz=D01.control_hz,
        geometry=GEOMETRY.__dict__,
        num_inference_steps=NUM_INFERENCE_STEPS,
    )


class Recorder:
    """Replaces upstream infer_online_action_chunk; returns normalized zeros (the training mean)."""

    def __init__(self):
        self.calls = []

    def __call__(self, model, **kwargs):
        self.calls.append(kwargs)
        assert kwargs["action_horizon"] == 32 and kwargs["num_inference_steps"] == NUM_INFERENCE_STEPS
        return {"action": torch.zeros(1, kwargs["action_horizon"], 80)}


@pytest.fixture
def backend(data_cfg, d01_run, monkeypatch):
    import eval.robotwin.policy as upstream_policy
    from hydra.utils import instantiate
    from wam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json

    from sharpa_policy_zoo.internw0_delta.inference import InternW0Backend

    processor = instantiate(data_cfg["train"]["processor"]).eval()
    processor.set_normalizer_from_stats(load_dataset_stats_from_json(str(d01_run["stats"])))
    model = SimpleNamespace(
        memory_video_anchor_frames=1,
        memory_video_recent_frames=1,
        action_expert=SimpleNamespace(action_dim=80),
        device=torch.device("cpu"),
        torch_dtype=torch.float32,
    )
    runtime = upstream_policy.RobotWinSharedRuntime(
        model=model,
        processor=processor,
        checkpoint_path="stub",
        dataset_stats_path=d01_run["stats"],
        device="cpu",
        model_dtype=torch.float32,
        action_dim_is_pad=upstream_policy._static_dimension_is_pad(processor, "action"),
    )
    recorder = Recorder()
    monkeypatch.setattr(upstream_policy, "infer_online_action_chunk", recorder)
    result = InternW0Backend(runtime, data_cfg["train"], export_spec())
    result.recorder = recorder
    result.processor = processor
    return result


def connect(model, num_envs):
    model.hello(
        dict(schema_version=SCHEMA_VERSION, embodiment=D01.name, track="mobile", num_envs=num_envs, control_hz=30.0)
    )
    return model


def training_mean_targets(stats_processor, state):
    """Absolute targets the server must return when the model predicts the normalized mean (zeros)."""
    mean = stats_processor.normalizer.normalizers["action"]["default"]
    encoded = np.asarray(mean.stats["mean"] if "mean" in mean.stats else mean.get_stats()["mean"], np.float32)
    return decode_actions(np.repeat(encoded[None], 10, 0), state, "mobile", "arm_hand_delta_torso_base_absolute")


def test_live_inputs_match_training_samples(backend, train_dataset, d01_run):
    """Replay s_a through the server: canvas, proprio and memory frames equal the unjittered training sample.

    The backend is built from the training data config, color jitter included, so this also shows that serving
    does not jitter.
    """
    reader = d01_run["manifest"].reader("s_a", interface=MOBILE)
    model = connect(InternW0PolicyModel(backend.spec, backend), 1)
    model.reset([0])
    replans = []
    queue = 0
    for row in range(44):
        model.update_obs([reader.obs_frame(row, "pick up the cube", env_idx=0)])
        if queue == 0:
            chunk = model.get_action([0])[0]
            assert len(chunk) == GEOMETRY.execute_steps == 10
            replans.append((row, chunk))
            queue = len(chunk)
        queue -= 1
    assert [row for row, _ in replans] == [0, 10, 20, 30, 40]
    for (row, chunk), call in zip(replans, backend.recorder.calls):
        sample = sample_at(train_dataset, "s_a", row)
        torch.testing.assert_close(call["input_image"][0], sample["video"][:, 0], rtol=0, atol=0)
        torch.testing.assert_close(call["proprio"][0], sample["proprio"][0], rtol=0, atol=1e-6)
        memory = call["memory_inputs"]
        torch.testing.assert_close(memory["memory_video_anchor"], sample["memory_video_anchor"], rtol=0, atol=0)
        assert bool(memory["memory_video_recent_is_pad"][0]) == bool(sample["memory_video_recent_is_pad"][0])
        if row >= 32:
            torch.testing.assert_close(memory["memory_video_recent"], sample["memory_video_recent"], rtol=0, atol=0)
        torch.testing.assert_close(call["vlm_current_images"], sample["vlm_current_images"], rtol=0, atol=0)
        # The 10 returned targets are absolute: the predicted deltas plus the measured state of this row.
        returned = np.stack([MOBILE.concat(frame, D01) for frame in chunk])
        np.testing.assert_allclose(returned, training_mean_targets(backend.processor, reader.states[row]), atol=1e-5)


def test_environments_have_independent_memory(backend, d01_run):
    readers = {name: d01_run["manifest"].reader(name, interface=MOBILE) for name in ("s_a", "s_b")}
    model = connect(InternW0PolicyModel(backend.spec, backend), 2)
    model.reset([0, 1])
    for row in range(3):
        model.update_obs([readers["s_a"].obs_frame(row, "a", 0), readers["s_b"].obs_frame(row + 20, "b", 1)])
        if row == 0:
            chunks = model.get_action([1, 0])
            assert [len(c) for c in chunks] == [10, 10]
    first_b, first_a = backend.recorder.calls
    assert not torch.equal(
        first_a["memory_inputs"]["memory_video_anchor"], first_b["memory_inputs"]["memory_video_anchor"]
    )
    # Resetting env 1 keeps env 0's episode; env 1 starts a new anchor from its next observation.
    model.reset([1])
    model.update_obs([readers["s_b"].obs_frame(5, "b", 1)])
    model.get_action([1])
    assert model._sessions[0].step_count == 2 and model._sessions[1].step_count == 0
    torch.testing.assert_close(
        backend.recorder.calls[-1]["memory_inputs"]["memory_video_anchor"][:, 0],
        backend.recorder.calls[-1]["input_image"][0],
        rtol=0,
        atol=0,
    )


def test_invalid_batch_changes_no_state(backend, d01_run):
    reader = d01_run["manifest"].reader("s_a", interface=MOBILE)
    model = connect(InternW0PolicyModel(backend.spec, backend), 2)
    model.reset([0, 1])
    good = reader.obs_frame(0, "pick", 0)
    bad = reader.obs_frame(1, "", 1)
    with pytest.raises(AssertionError):
        model.update_obs([good, bad])
    assert not model._latest
    with pytest.raises(AssertionError):
        model.get_action([0])


def test_websocket_round_trip_with_two_clients(backend, d01_run):
    from sharpa_policy_protocol.client import PolicyClient
    from sharpa_policy_zoo.internw0_delta.server import SessionPolicyServer

    server = SessionPolicyServer(InternW0PolicyModel(backend.spec, backend, "test/1"), "127.0.0.1", 0)
    from websockets.sync.server import serve

    with serve(server._handle_connection, "127.0.0.1", 0, max_size=None, compression=None) as ws:
        thread = threading.Thread(target=ws.serve_forever, daemon=True)
        thread.start()
        port = ws.socket.getsockname()[1]
        reader = d01_run["manifest"].reader("s_a", interface=MOBILE)
        clients = [PolicyClient("127.0.0.1", port), PolicyClient("127.0.0.1", port)]
        infos = [client.hello(D01.name, "mobile", n, 30.0) for client, n in zip(clients, (1, 3))]
        assert all(info["action_horizon"] == 10 and info["policy_name"] == "internw0_delta" for info in infos)
        clients[0].reset([0])
        clients[1].reset([0, 1, 2])
        clients[0].update_obs([reader.obs_frame(0, "pick", 0)])
        clients[1].update_obs([reader.obs_frame(r, "pick", e) for e, r in ((2, 5), (0, 6))])
        first = clients[0].get_action([0])
        second = clients[1].get_action([2, 0])
        assert len(first) == 1 and len(second) == 2 and all(len(chunk) == 10 for chunk in first + second)
        with pytest.raises(Exception):
            clients[1].get_action([1])  # env 1 of the second client has no observation yet
        for client in clients:
            client.close()
        ws.shutdown()
    assert policy_interface("mobile").dim(D01) == 69


def test_small_flex_tiles_only_below_the_default_shared_memory(monkeypatch):
    """GPUs with 99 KB of shared memory (RTX 4090) get smaller FlexAttention tiles; A800 and CPU keep the defaults."""
    import wam.model.modules.mot.mixture_of_transformers as mot

    from sharpa_policy_zoo.internw0_delta import inference

    calls = []
    monkeypatch.setattr(mot, "_wam_flex_attention", lambda *args: calls.append(args) or "attention")
    assert not inference.fit_flex_tiles_to_device("cpu")
    a800 = SimpleNamespace(major=8, minor=0, shared_memory_per_block_optin=163 * 1024)
    rtx4090 = SimpleNamespace(major=8, minor=9, shared_memory_per_block_optin=99 * 1024)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: a800)
    assert not inference.fit_flex_tiles_to_device("cuda:0")
    assert not getattr(mot._wam_flex_attention, "small_tiles", False)

    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: rtx4090)
    assert inference.fit_flex_tiles_to_device("cuda:0") and inference.fit_flex_tiles_to_device("cuda:0")
    assert mot._wam_flex_attention("q", "k", "v", "mask", {"ROWS_GUARANTEED_SAFE": True}, None, None) == "attention"
    (call,) = calls
    assert call[:4] == ("q", "k", "v", "mask") and call[5:] == (None, None)
    assert call[4] == {**inference.SMALL_FLEX_TILES, "ROWS_GUARANTEED_SAFE": True, "num_stages": 1}
