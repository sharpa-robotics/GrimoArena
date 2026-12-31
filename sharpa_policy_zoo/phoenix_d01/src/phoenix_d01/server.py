# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Independent websocket clients share one serialized Phoenix inference backend."""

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
    def __init__(self, model, host="127.0.0.1", port=23520):
        super().__init__(model, host=host, port=port)
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="phoenix-inference")

    def _handle_connection(self, connection):
        model = copy.copy(self.model)
        model._latest = {}
        model.embodiment = model.interface = None
        model.num_envs = 0
        session = InferenceSession(model, self.executor)
        session._lock = self._lock
        return session._handle_connection(connection)


def main():
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, required=True)
    parser.add_argument("--upstream-root", type=Path, required=True)
    parser.add_argument(
        "--text-features",
        type=Path,
        help="Prompt features from precompute --text-only; serves their instructions without loading T5",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=23520)
    parser.add_argument("--denoise-steps", type=int, default=10)
    args = parser.parse_args()
    from phoenix_d01.inference import PhoenixBackend
    from phoenix_d01.normalization import D01Normalization
    from phoenix_d01.policy import PhoenixPolicyModel, PolicyAdapter

    backend = PhoenixBackend(
        args.export,
        args.upstream_root,
        args.device,
        denoise_steps=args.denoise_steps,
        text_features=args.text_features,
    )
    model = PhoenixPolicyModel(
        PolicyAdapter(D01Normalization.load(args.export / "normalization.json"), backend),
        version=f"step-{backend.metadata['step']}" if "step" in backend.metadata else "release",
    )
    server = SessionPolicyServer(model, args.host, args.port)
    try:
        server.serve_forever()
    finally:
        server.executor.shutdown(wait=True)


if __name__ == "__main__":
    main()
