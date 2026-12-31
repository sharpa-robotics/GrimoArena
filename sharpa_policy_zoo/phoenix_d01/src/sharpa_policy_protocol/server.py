# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Websocket server that exposes one PolicyModel to benchmark clients."""

from __future__ import annotations

import logging
import threading
import traceback

from websockets.sync.server import ServerConnection, serve

from sharpa_policy_protocol import codec
from sharpa_policy_protocol.frames import action_matrix_from_frames, validate_obs_frame
from sharpa_policy_protocol.model import PolicyModel

logger = logging.getLogger(__name__)


class PolicyServer:
    """Serve requests ``hello``, ``reset``, ``update_obs`` and ``get_action`` for one model.

    Requests are handled one at a time. A repeated request id on the same connection returns the cached
    reply instead of running the method twice, so a client may resend after a dropped reply.
    """

    def __init__(self, model: PolicyModel, host: str = "0.0.0.0", port: int = 8000):
        self.model = model
        self.host = host
        self.port = port
        self._lock = threading.Lock()

    def serve_forever(self) -> None:
        """Listen until the process is stopped; the model must already be loaded."""
        logger.info("Serving %s on %s:%d", self.model.name, self.host, self.port)
        with serve(self._handle_connection, self.host, self.port, max_size=None, compression=None) as server:
            server.serve_forever()

    def _handle_connection(self, connection: ServerConnection) -> None:
        last_id = None
        last_reply = None
        for payload in connection:
            request = codec.unpack(payload)
            if request["id"] == last_id:
                connection.send(last_reply)
                continue
            try:
                with self._lock:
                    result = self.dispatch(request["method"], request.get("params", {}))
                reply = {"id": request["id"], "result": result}
            except Exception as exc:
                # The client only receives the message; the traceback stays in the server log.
                logger.error("%s failed:\n%s", request["method"], traceback.format_exc())
                reply = {"id": request["id"], "error": f"{type(exc).__name__}: {exc}"}
            last_id = request["id"]
            last_reply = codec.pack(reply)
            connection.send(last_reply)

    def dispatch(self, method: str, params: dict):
        """Run one request against the model and return its result.

        Args:
            method: One of ``hello``, ``reset``, ``update_obs`` and ``get_action``.
            params: Method parameters as sent by ``PolicyClient``.

        Returns:
            The handshake reply, None, or the action chunks for ``get_action``.
        """
        model = self.model
        if method == "hello":
            return model.hello(params)
        assert model.interface is not None, "The client must send hello first"
        if method == "reset":
            model.reset([int(env_id) for env_id in params["env_ids"]])
            return None
        if method == "update_obs":
            frames = [codec.obs_frame_from_wire(frame) for frame in params["frames"]]
            for frame in frames:
                validate_obs_frame(frame, model.interface, model.embodiment)
            model.update_obs(frames)
            return None
        if method == "get_action":
            env_ids = [int(env_id) for env_id in params["env_ids"]]
            chunks = model.get_action(env_ids)
            assert len(chunks) == len(env_ids), f"{model.name} returned {len(chunks)} chunks for {len(env_ids)} envs"
            for chunk in chunks:
                assert len(chunk) == model.action_horizon, f"{model.name} returned {len(chunk)} frames"
                action_matrix_from_frames(chunk, model.interface, model.embodiment)
            return chunks
        raise ValueError(f"Unknown method {method!r}")
