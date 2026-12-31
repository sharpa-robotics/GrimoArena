# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Synchronous websocket client used by the benchmark environment to talk to a PolicyServer."""

from __future__ import annotations

import time

from websockets.exceptions import InvalidHandshake
from websockets.sync.client import ClientConnection, connect

from sharpa_policy_protocol import codec
from sharpa_policy_protocol.model import DecisionBudgetExpired
from sharpa_policy_protocol.spec import SCHEMA_VERSION


class PolicyClient:
    """Call a PolicyServer; every method blocks until the server replies."""

    def __init__(
        self,
        host: str = "localhost",
        port: int = 8000,
        connect_timeout_s: float = 900.0,
        request_timeout_s: float | None = 120.0,
        jpeg_quality: int | None = 95,
    ):
        """Connect, retrying while the server is still loading its model.

        Args:
            host: Server host name or address.
            port: Server port.
            connect_timeout_s: Total time to keep retrying the first connection.
            request_timeout_s: Time to wait for each reply.
            jpeg_quality: JPEG quality for images on the wire, or None to send raw arrays.
        """
        self.uri = f"ws://{host}:{port}"
        self.request_timeout_s = request_timeout_s
        self.jpeg_quality = jpeg_quality
        self._next_id = 0
        self._connection = self._connect(connect_timeout_s)

    def _connect(self, timeout_s: float) -> ClientConnection:
        deadline = time.monotonic() + timeout_s
        while True:
            try:
                return connect(self.uri, max_size=None, compression=None, open_timeout=30)
            except (OSError, InvalidHandshake, TimeoutError):
                if time.monotonic() > deadline:
                    raise
                time.sleep(2.0)

    def _call(self, method: str, params: dict):
        self._next_id += 1
        self._connection.send(codec.pack({"id": self._next_id, "method": method, "params": params}))
        reply = codec.unpack(self._connection.recv(timeout=self.request_timeout_s))
        assert reply["id"] == self._next_id, f"Reply {reply['id']} does not match request {self._next_id}"
        if reply.get("budget_expired") is True:
            raise DecisionBudgetExpired
        if "error" in reply:
            raise RuntimeError(f"Policy server {method} failed: {reply['error']}")
        return reply["result"]

    def hello(self, embodiment: str, track: str, num_envs: int, control_hz: float) -> dict:
        """Negotiate the embodiment and track; returns the server's handshake reply."""
        return self._call(
            "hello",
            {
                "schema_version": SCHEMA_VERSION,
                "embodiment": embodiment,
                "track": track,
                "num_envs": num_envs,
                "control_hz": control_hz,
            },
        )

    def reset(self, env_ids: list[int]) -> None:
        self._call("reset", {"env_ids": list(env_ids)})

    def update_obs(self, frames: list[dict]) -> None:
        self._call("update_obs", {"frames": [codec.obs_frame_to_wire(frame, self.jpeg_quality) for frame in frames]})

    def get_action(self, env_ids: list[int]) -> list[list[dict]]:
        """Return one chunk of ActionFrames per listed environment, in the order of ``env_ids``."""
        return self._call("get_action", {"env_ids": list(env_ids)})

    def get_action_chunk(self, env_id: int, observation_step: int) -> list[dict]:
        """Request one complete variable-length decision from a chunk-producing agent."""
        return self._call("get_action_chunk", {"env_id": env_id, "observation_step": observation_step})

    def close(self) -> None:
        self._connection.close()
