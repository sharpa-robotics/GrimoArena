# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Policy server with separate environment state per connection and one shared inference thread."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from sharpa_policy_protocol.server import PolicyServer


class _ConnectionServer(PolicyServer):
    def __init__(self, model, executor, lock):
        super().__init__(model)
        self._executor = executor
        self._lock = lock

    def dispatch(self, method, params):
        return self._executor.submit(super().dispatch, method, params).result()


class SessionPolicyServer(PolicyServer):
    """Each websocket connection gets ``model.new_connection()``; requests run on one thread in arrival order."""

    def __init__(self, model, host: str = "127.0.0.1", port: int = 8000):
        super().__init__(model, host=host, port=port)
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="internw0-inference")

    def _handle_connection(self, connection):
        server = _ConnectionServer(self.model.new_connection(), self._executor, self._lock)
        return server._handle_connection(connection)
