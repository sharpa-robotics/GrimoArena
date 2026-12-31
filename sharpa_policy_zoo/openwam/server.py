# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Serve independent protocol sessions through a shared, thread-affine OpenWAM backend."""

import copy
from concurrent.futures import ThreadPoolExecutor

from sharpa_policy_protocol.server import PolicyServer


class InferenceSession(PolicyServer):
    def __init__(self, model, executor):
        super().__init__(model)
        self.executor = executor

    def dispatch(self, method, params):
        return self.executor.submit(super().dispatch, method, params).result()


class SessionPolicyServer(PolicyServer):
    def __init__(self, model, host="127.0.0.1", port=8000):
        super().__init__(model, host=host, port=port)
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="openwam-inference")

    def session_server(self):
        model = copy.copy(self.model)
        model._latest = {}
        model.embodiment = model.interface = None
        model.num_envs = 0
        session = InferenceSession(model, self.executor)
        session._lock = self._lock
        return session

    def _handle_connection(self, connection):
        return self.session_server()._handle_connection(connection)
