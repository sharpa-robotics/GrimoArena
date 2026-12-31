# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Exercise both WAM session servers through the public websocket client on CPU."""

import numpy as np
import threading
from types import SimpleNamespace

import pytest
from websockets.sync.server import serve

from sharpa_policy_protocol import codec
from sharpa_policy_protocol.client import PolicyClient
from sharpa_policy_protocol.frames import action_matrix_from_frames, make_obs_frame, obs_state_vector
from sharpa_policy_protocol.model import PolicyModel
from sharpa_policy_protocol.spec import D01, MOBILE


def observation(env_id, value):
    images = {c.key: np.zeros((c.height, c.width, 3), np.uint8) for c in D01.cameras}
    return make_obs_frame(env_id, "push the chair", images, MOBILE.split(np.full(69, value, np.float32), D01))


def service(policy_name, threads):
    if policy_name == "fastwam":
        from sharpa_policy_zoo.fastwam.data import Normalization
        from sharpa_policy_zoo.fastwam.policy import FastWAMPolicyModel, PolicyAdapter
        from sharpa_policy_zoo.fastwam.session_server import SessionPolicyServer

        class Backend:
            def predict(self, frame, state):
                threads.append(threading.get_ident())
                return np.zeros((32, 69), np.float32)

        stats = {
            "track": "mobile",
            "action_mode": "arm_hand_delta_torso_base_absolute",
            "std_reg": 1e-8,
            "state": {"mean": [0] * 69, "std": [1] * 69},
            "action": {"mean": [0] * 69, "std": [1] * 69},
        }
        model = FastWAMPolicyModel(PolicyAdapter(Normalization(stats), Backend()))
    else:
        from sharpa_policy_zoo.openwam.policy_model import OpenWAMPolicyModel
        from sharpa_policy_zoo.openwam.server import SessionPolicyServer

        def predict(frame, **kwargs):
            threads.append(threading.get_ident())
            actions = np.tile(obs_state_vector(frame, MOBILE, D01), (32, 1))
            actions[:, 58:] = 0
            return actions

        model = OpenWAMPolicyModel.__new__(OpenWAMPolicyModel)
        PolicyModel.__init__(model)
        model.policy = SimpleNamespace(spec={"track": "mobile", "action_horizon": 32}, predict=predict)
        model.supported_tracks = ("mobile",)
        model.seed, model._latest, model.version = 42, {}, "fixture"
    return SessionPolicyServer(model)


@pytest.mark.parametrize("policy_name", ["fastwam", "openwam"])
def test_two_clients_keep_independent_handshakes_observations_and_resets(policy_name):
    calls = []
    server = service(policy_name, calls)
    clients = []
    try:
        with serve(server._handle_connection, "127.0.0.1", 0, max_size=None, compression=None) as socket_server:
            thread = threading.Thread(target=socket_server.serve_forever, daemon=True)
            thread.start()
            port = socket_server.socket.getsockname()[1]
            clients = [PolicyClient("127.0.0.1", port, connect_timeout_s=1, jpeg_quality=None) for _ in range(2)]
            first, second = clients
            assert first.hello(D01.name, "mobile", 2, 30)["action_horizon"] == 32
            assert second.hello(D01.name, "mobile", 1, 30)["cameras"] == list(MOBILE.camera_keys)
            first.update_obs([observation(0, 3), observation(1, 4)])
            second.update_obs([observation(0, 9)])
            actions = [action_matrix_from_frames(c, MOBILE, D01) for c in first.get_action([1, 0])]
            np.testing.assert_array_equal(actions[0][:, :58], 4)
            np.testing.assert_array_equal(actions[1][:, :58], 3)
            np.testing.assert_array_equal(action_matrix_from_frames(second.get_action([0])[0], MOBILE, D01)[:, :58], 9)
            invalid = observation(0, 99)
            invalid["instruction"] = ""
            with pytest.raises(RuntimeError, match="instruction"):
                first.update_obs([observation(1, 99), invalid])
            np.testing.assert_array_equal(action_matrix_from_frames(first.get_action([1])[0], MOBILE, D01)[:, :58], 4)
            second.reset([0])
            with pytest.raises(RuntimeError, match="observation"):
                second.get_action([0])
            first.reset([0])
            # A retried request must return its cached response without another inference.
            first._next_id += 1
            payload = codec.pack({"id": first._next_id, "method": "get_action", "params": {"env_ids": [1]}})
            count = len(calls)
            replies = []
            for _ in range(2):
                first._connection.send(payload)
                replies.append(first._connection.recv(timeout=5))
            assert replies[0] == replies[1] and len(calls) == count + 1
            assert len(set(calls)) == 1, "Shared inference must remain on one executor thread"
            for client in clients:
                client.close()
            clients.clear()
            socket_server.shutdown()
            thread.join(timeout=5)
            assert not thread.is_alive()
    finally:
        for client in clients:
            client.close()
        server.executor.shutdown()
