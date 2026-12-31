# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Check the public mobile interface against synthetic recorded commands."""

import json
import numpy as np

from sharpa_policy_protocol.dataset import EpisodeReader
from sharpa_policy_protocol.spec import D01, MOBILE
from sharpa_policy_zoo.fastwam.data import NumericDataset
from sharpa_policy_zoo.fastwam.policy import FastWAMPolicyModel, PolicyAdapter
from sharpa_policy_zoo.fastwam.session_server import SessionPolicyServer
from sharpa_policy_zoo.fastwam.spec import CAMERAS, action_frames, decode_actions


def test_shared_reader_and_future_chunk(mobile_dataset_manifest):
    payload = json.loads(mobile_dataset_manifest.read_text())
    dataset = NumericDataset(mobile_dataset_manifest, "train", track="mobile")
    try:
        episode = dataset.episodes[0]
        reader = EpisodeReader(episode.path, interface=MOBILE)
        try:
            sample = dataset.window(2)
            np.testing.assert_array_equal(sample["anchor"], reader.states[2])
            absolute = decode_actions(sample["action"], sample["anchor"], "mobile")
            np.testing.assert_allclose(absolute, reader.actions[3:35], atol=1e-6)
            np.testing.assert_array_equal(sample["action"][:, 58:], reader.actions[3:35, 58:])
            assert payload["val"] and MOBILE.dim(D01) == 69
        finally:
            reader.close()
    finally:
        dataset.close()


def test_mobile_commands_reach_public_joint_adapter_and_chassis_separately():
    import torch
    from types import SimpleNamespace

    from sharpa_d01.evaluation.d01_interface_adapter import CAMERA_SOURCES, D01InterfaceAdapter
    from sharpa_d01.evaluation.tests.test_d01_interface_adapter import _env

    env = _env(2)
    base = env.unwrapped
    robot = base.scene["robot"]

    measured = torch.tensor([[0.1, -0.2, 0.3], [0.4, -0.5, 0.6]])
    robot.data.root_link_lin_vel_b = SimpleNamespace(torch=torch.cat([measured[:, :2], torch.zeros(2, 1)], 1))
    robot.data.root_link_ang_vel_b = SimpleNamespace(torch=torch.cat([torch.zeros(2, 2), measured[:, 2:]], 1))
    commands = []
    base.d01_chassis = SimpleNamespace(submit=lambda values: commands.append(values.clone()))
    adapter = D01InterfaceAdapter(env, MOBILE)
    joint_positions = robot.data.default_joint_pos.torch
    cameras = {}
    for key, source in CAMERA_SOURCES.items():
        camera = D01.camera(key)
        cameras[source] = torch.zeros(2, camera.height, camera.width, 3, dtype=torch.uint8)
    observations = adapter.obs_frames(
        {"proprio": torch.cat([joint_positions, joint_positions * 0], 1), "cameras": cameras}, "push chair"
    )
    np.testing.assert_array_equal(np.stack([f["state"]["base_velocity"] for f in observations]), measured.numpy())
    targets = [f["state"] for f in observations]
    desired = np.array([[-0.7, 0.8, -0.9], [-1.0, 1.1, -1.2]], np.float32)
    for frame, velocity in zip(targets, desired):
        frame["base_velocity"] = velocity
    actions = adapter.actions_to_tensor(targets)
    assert actions.shape == (2, 79)
    np.testing.assert_array_equal(commands[0].numpy(), desired)
    np.testing.assert_array_equal(
        actions[:, adapter._action_columns].numpy(), np.stack([MOBILE.concat(f, D01)[:66] for f in targets])
    )


def test_each_chunk_uses_one_anchor_and_absolute_torso_base():
    from sharpa_policy_zoo.fastwam.data import Normalization

    norm = Normalization({
        "track": "mobile",
        "action_mode": "arm_hand_delta_torso_base_absolute",
        "std_reg": 1e-8,
        "state": {"mean": [0] * 69, "std": [1] * 69},
        "action": {"mean": [0] * 69, "std": [1] * 69},
    })

    class Backend:
        def predict(self, frame, state):
            result = np.full((32, 69), 0.25, np.float32)
            result[1, :58] = 0.5
            return result

    model = FastWAMPolicyModel(PolicyAdapter(norm, Backend()))
    server = SessionPolicyServer(model)
    try:
        sessions = [server.session_server(), server.session_server()]
        for session in sessions:
            session.dispatch(
                "hello",
                {
                    "schema_version": "sharpa.v1",
                    "embodiment": D01.name,
                    "track": "mobile",
                    "num_envs": 2,
                    "control_hz": 30,
                },
            )
        frame = {
            "schema_version": "sharpa.v1",
            "env_idx": 1,
            "instruction": "push the chair",
            "state": action_frames(np.full((1, 69), 10, np.float32), "mobile")[0],
            "vision": {c["key"]: {"color": np.zeros((c["height"], c["width"], 3), np.uint8)} for c in CAMERAS},
        }
        sessions[0].dispatch("update_obs", {"frames": [frame]})
        chunks = sessions[0].dispatch("get_action", {"env_ids": [1]})
        result = np.stack([MOBILE.concat(f, D01) for f in chunks[0]])
        np.testing.assert_allclose(result[0, :58], 10.25, atol=1e-6)
        np.testing.assert_allclose(result[1, :58], 10.5, atol=1e-6)
        np.testing.assert_allclose(result[:, 58:], 0.25, atol=1e-6)
        assert not sessions[1].model.adapter.latest
        sessions[0].dispatch("reset", {"env_ids": [0]})
        assert 1 in sessions[0].model.adapter.latest
        sessions[0].dispatch("reset", {"env_ids": [1]})
        assert not sessions[0].model.adapter.latest
    finally:
        server.executor.shutdown()
