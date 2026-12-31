# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Capture the initial development observation offered to a policy by Arena."""

import argparse
import json
import numpy as np
from pathlib import Path

from PIL import Image

from sharpa_bench.agents.artifact import AGENT_TRACKS, STEREO_TRACKS
from sharpa_policy_protocol.model import PolicyModel
from sharpa_policy_protocol.server import PolicyServer
from sharpa_policy_protocol.spec import BASE, CAM_HEAD


class InitialObservation(PolicyModel):
    name = "development_observation"
    supported_tracks = AGENT_TRACKS
    tactile_inputs = ("force", "deform3")
    action_horizon = 1

    def __init__(self, directory):
        super().__init__()
        self.directory = directory
        self.frames = {}

    def reset(self, env_ids):
        for i in env_ids:
            self.frames.pop(i, None)

    def update_obs(self, frames):
        if self.interface.track in STEREO_TRACKS:
            from sharpa_bench.agents.motion import check_public_frame

            for frame in frames:
                check_public_frame(frame, track=self.interface.track)
        for frame in frames:
            self.frames[frame["env_idx"]] = frame
            if not (self.directory / "head.jpg").exists():
                head = frame["vision"][CAM_HEAD]
                Image.fromarray(head["color"]).save(self.directory / "head.jpg")
                info = {
                    "instruction": frame["instruction"],
                    "state": {k: v.tolist() for k, v in frame["state"].items()},
                }
                if "tactile" in frame:
                    info["tactile"] = {k: v.tolist() for k, v in frame["tactile"].items()}
                if "stereo_calibration" in frame:
                    right = frame["vision"]["cam_head_right"]["color"]
                    Image.fromarray(right).save(self.directory / "head_right.jpg")
                    info["stereo_calibration"] = {k: v.tolist() for k, v in frame["stereo_calibration"].items()}
                (self.directory / "observation.json").write_text(json.dumps(info))

    def get_action(self, env_ids):
        actions = []
        for env_id in env_ids:
            held = dict(self.frames[env_id]["state"])
            if BASE in held:
                held[BASE] = np.zeros_like(held[BASE])
            actions.append([held])
        return actions


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", required=True, type=int)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    PolicyServer(InitialObservation(args.out), "127.0.0.1", args.port).serve_forever()
