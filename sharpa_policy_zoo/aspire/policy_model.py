# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Serve a frozen ASPIRE program with the upstream capability registry and executor."""

import json
import os
import sys
import time
from pathlib import Path

from sharpa_bench.agents.artifact import STEREO_TRACKS
from sharpa_bench.agents.model import AgentProgramModel, Episode


class AspireEpisode(Episode):
    def method_tool(self, name, args, frame, interface):
        if name == "probe_complete" and os.environ.get("ARENA_ASPIRE_PROBE"):
            # Only the development launcher sets the output path. Never send an extra action.
            from PIL import Image

            path = Path(os.environ["ARENA_ASPIRE_PROBE"])
            report = args["report"]
            report["steps"] = self.step
            Image.fromarray(frame["vision"]["cam_head"]["color"]).save(path.parent / "head.jpg")
            pending = path.with_suffix(".tmp")
            pending.write_text(json.dumps(report, allow_nan=False))
            pending.replace(path)
            # The trial supervisor closes the simulator and policy when it sees the atomic receipt.
            time.sleep(30)
            raise TimeoutError("Probe supervisor did not close the episode")
        if name != "segment_text" or interface.track not in STEREO_TRACKS:
            return super().method_tool(name, args, frame, interface)
        return self.segment_text(frame, **args)

    def segment_text(self, frame, camera_name, text):
        from sharpa_bench.agents.sam3 import segment_text

        return segment_text(frame, camera_name, text)


class AspirePolicy(AgentProgramModel):
    episode_type = AspireEpisode
    name = "aspire"
    entrypoint = "code.py"

    def worker_command(self):
        return [
            "--ro-bind",
            str(self.upstream / "src/cap_harness"),
            "/method/cap_harness",
            "--ro-bind",
            str(Path(__file__).with_name("worker.py")),
            "/worker.py",
            "--",
            sys.executable,
            "-I",
            "-u",
            "/worker.py",
            self.supported_tracks[0],
            *(["--probe"] if os.environ.get("ARENA_ASPIRE_PROBE") else []),
            *(["--motion"] if os.environ.get("ARENA_CUROBO_HOME") else []),
        ]


if __name__ == "__main__":
    AspirePolicy.serve()
