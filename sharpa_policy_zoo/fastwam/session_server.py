# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Isolate protocol state per simulator connection while sharing one locked backend."""

from concurrent.futures import ThreadPoolExecutor

from sharpa_policy_protocol.server import PolicyServer

from .policy import PolicyAdapter, as_benchmark_policy


class InferenceSession(PolicyServer):
    """Keep compiled CUDA graph execution on one thread across websocket sessions."""

    def __init__(self, model, executor):
        super().__init__(model)
        self.executor = executor

    def dispatch(self, method, params):
        return self.executor.submit(super().dispatch, method, params).result()


class SessionPolicyServer(PolicyServer):
    def __init__(self, model, host="127.0.0.1", port=8000):
        super().__init__(model, host=host, port=port)
        # A mutex serializes calls but doesn't keep CUDA graph TLS on one thread.
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="fastwam-inference")

    def session_server(self):
        source = self.model.adapter
        model = as_benchmark_policy(
            PolicyAdapter(
                source.normalization,
                source.backend,
                horizon=source.horizon,
                execute_steps=source.execute_steps,
                track=source.track,
                version=source.version,
            )
        )
        session = InferenceSession(model, self.executor)
        session._lock = self._lock
        return session

    def _handle_connection(self, connection):
        return self.session_server()._handle_connection(connection)
