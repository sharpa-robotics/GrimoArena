# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Serve a frozen RAX main(ctx) controller through its upstream stdio runtime."""

import json
import logging
import sys

from sharpa_bench.agents.model import AgentProgramModel, Episode


class RaxEpisode(Episode):
    """Translate the pinned RAX runtime's native MCP exchange."""

    _warned_steps = False

    def operation(self, message):
        method = message["method"]
        if method == "logs/write":
            return None
        ident = message["id"]
        if method == "initialize":
            self.write({
                "jsonrpc": "2.0",
                "id": ident,
                "result": {
                    "protocolVersion": "2025-06-18",
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "sharpa_arena", "version": "1"},
                },
            })
            return None
        if method != "tools/call":
            raise ValueError(f"Unexpected RAX method {method}")
        params = message["params"]
        name = params["name"].removeprefix("d01_")
        args = params.get("arguments", {})
        if name == "step" and not self._warned_steps:
            steps = args.get("steps", 1)
            if type(steps) is not int or steps != 1:
                logging.getLogger(__name__).warning(
                    "Ignoring d01_step steps=%r in controller.py. Each call executes one control step. "
                    "Use a loop for multiple steps. Multi-step calls are supported only in interactive development.",
                    steps,
                )
                self._warned_steps = True
        return ident, name, args

    def reply(self, ident, value):
        self.write(
            {"jsonrpc": "2.0", "id": ident, "result": {"content": [{"type": "text", "text": json.dumps(value)}]}}
        )

    def observation(self, frame):
        return {"encoding": "sharpa-msgpack-base64", "frame": super().observation(frame)}


class RaxPolicy(AgentProgramModel):
    name = "rax"
    episode_type = RaxEpisode
    entrypoint = "controller.py"

    def worker_command(self):
        sdk = self.upstream / "auto_research_agent/api/runtime.py"
        return [
            "--ro-bind",
            str(sdk),
            "/runtime.py",
            "--",
            sys.executable,
            "-I",
            "-u",
            "/runtime.py",
            "formal",
            "/program",
            self.entrypoint,
        ]


if __name__ == "__main__":
    RaxPolicy.serve()
