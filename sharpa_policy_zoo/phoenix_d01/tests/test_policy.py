# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import threading
import torch

import pytest
from phoenix_d01.normalization import D01Normalization, JointQuantiles
from phoenix_d01.policy import PhoenixPolicyModel, PolicyAdapter
from phoenix_d01.server import SessionPolicyServer
from websockets.sync.server import serve

from sharpa_policy_protocol import codec
from sharpa_policy_protocol.client import PolicyClient
from sharpa_policy_protocol.frames import action_matrix_from_frames, make_obs_frame
from sharpa_policy_protocol.spec import D01, MOBILE


def observation(env_id, state_value):
    images = {c.key: np.zeros((c.height, c.width, 3), np.uint8) for c in D01.cameras}
    return make_obs_frame(env_id, "pick marker", images, MOBILE.split(np.full(69, state_value, np.float32), D01))


def model_fixture(calls):
    class Backend:
        def predict(self, images, proprio, instruction):
            calls.append(threading.get_ident())
            assert images.shape == (1, 3, 3, 256, 256) and proprio.shape == (1, 80)
            assert not proprio[:, 69:].any()
            return np.zeros((32, 80), np.float32)

    # q01 = -5 and q99 = 5 make the normalization the identity on [-5, 5].
    scale = JointQuantiles(np.full(69, -6.0), np.full(69, -5.0), np.full(69, 5.0), np.full(69, 6.0), 1)
    norm = D01Normalization(scale, scale, "fixture", [], [])
    return PhoenixPolicyModel(PolicyAdapter(norm, Backend()))


def test_atomic_observations_reset_order_and_same_anchor():
    model = model_fixture([])
    model.hello(dict(schema_version="sharpa.v1", embodiment=D01.name, track="mobile", num_envs=2, control_hz=30))
    frames = [observation(0, 3), observation(1, 4)]
    model.update_obs(frames)
    frames[0]["state"][MOBILE.part_keys[0]][:] = 99  # caller mutation must not change the retained anchor
    first, second = (action_matrix_from_frames(c, MOBILE, D01) for c in model.get_action([1, 0]))
    # Mixed labels: the zero prediction is "stay" on arm/hand (current state) and absolute 0 on torso/base.
    np.testing.assert_array_equal(first[:, :58], 4)
    np.testing.assert_array_equal(second[:, :58], 3)
    np.testing.assert_array_equal(first[:, 58:], 0)
    np.testing.assert_array_equal(second[:, 58:], 0)
    invalid = observation(0, 10)
    invalid["instruction"] = ""
    with pytest.raises(ValueError):
        model.update_obs([observation(1, 99), invalid])
    np.testing.assert_array_equal(action_matrix_from_frames(model.get_action([1])[0], MOBILE, D01)[:, :58], 4)
    model.reset([0])
    with pytest.raises(ValueError, match="observation"):
        model.get_action([0])
    assert model.get_action([1])
    for ids in [[1, 1], [-1], [True], [2]]:
        with pytest.raises(ValueError):
            model.get_action(ids)


def test_real_websocket_two_clients_reset_and_idempotent_request():
    calls = []
    service = SessionPolicyServer(model_fixture(calls))
    clients = []
    try:
        with serve(service._handle_connection, "127.0.0.1", 0, max_size=None, compression=None) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            port = server.socket.getsockname()[1]
            clients = [PolicyClient("127.0.0.1", port, connect_timeout_s=1, jpeg_quality=None) for _ in range(2)]
            a, b = clients
            assert a.hello(D01.name, "mobile", 2, 30)["obs_history"] is True
            assert b.hello(D01.name, "mobile", 1, 30)["action_horizon"] == 32
            a.update_obs([observation(0, 2), observation(1, 3)])
            b.update_obs([observation(0, 8)])
            np.testing.assert_array_equal(action_matrix_from_frames(a.get_action([1])[0], MOBILE, D01)[:, :58], 3)
            np.testing.assert_array_equal(action_matrix_from_frames(b.get_action([0])[0], MOBILE, D01)[:, :58], 8)
            b.reset([0])
            with pytest.raises(RuntimeError):
                b.get_action([0])
            a._next_id += 1
            request = codec.pack(dict(id=a._next_id, method="get_action", params=dict(env_ids=[0])))
            count = len(calls)
            replies = []
            for _ in range(2):
                a._connection.send(request)
                replies.append(a._connection.recv(timeout=5))
            assert replies[0] == replies[1] and len(calls) == count + 1
            assert len(set(calls)) == 1
            for client in clients:
                client.close()
            clients.clear()
            server.shutdown()
            thread.join(timeout=5)
            assert not thread.is_alive()
    finally:
        for client in clients:
            client.close()
        service.executor.shutdown()
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize("fault", ["nan", "padding", "shape"])
def test_invalid_backend_output_never_reaches_action_frames(fault):
    model = model_fixture([])

    def bad(*args):
        result = np.zeros((32, 80), np.float32)
        if fault == "nan":
            result[0, 0] = np.nan
        elif fault == "padding":
            result[0, 69] = 1
        else:
            return result[:, :66]
        return result

    model.adapter.backend.predict = bad
    model.hello(dict(schema_version="sharpa.v1", embodiment=D01.name, track="mobile", num_envs=1, control_hz=30))
    model.update_obs([observation(0, 1)])
    with pytest.raises(ValueError, match="Backend"):
        model.get_action([0])
