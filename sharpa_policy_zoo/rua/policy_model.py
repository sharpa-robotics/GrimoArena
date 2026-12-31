# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Online joint-space RUA policy. The authenticated model client communicates over stdio."""

import argparse
import base64
import json
import numpy as np
from collections import deque
from uuid import uuid4

from sharpa_bench.agents.artifact import STEREO_TRACKS
from sharpa_bench.agents.motion import check_public_frame
from sharpa_policy_protocol.frames import action_matrix_from_frames
from sharpa_policy_protocol.model import DecisionBudgetExpired, PolicyModel
from sharpa_policy_protocol.server import PolicyServer
from sharpa_policy_protocol.spec import TACTILE_FINGERS
from sharpa_policy_zoo.rua.transport import validate_chunk


def encode(image, extension=".png"):
    import cv2

    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    ok, data = cv2.imencode(extension, image)
    if not ok:
        raise ValueError("Image encoding failed")
    return base64.b64encode(data).decode()


def add_deformation_maps(request, frame):
    """Pack ten XYZ maps into one lossless PNG, preserving the public sensor order."""
    from sharpa_d01.tactile.config import DEFORM3_MM_PER_CODE_SQUARED, DEFORM3_ZERO_CODE

    rows = [[f"{side}_{finger}" for finger in TACTILE_FINGERS] for side in ("left", "right")]
    maps = frame["tactile_deform3"]
    atlas = np.vstack([np.hstack([maps[key] for key in row]) for row in rows])
    request["images"]["tactile_deform3"] = encode(atlas)
    request["tactile_deform3_tiles"] = rows
    request["tactile_format"] = (
        "tactile[finger] = [Fx,Fy,Fz,0,0,0] in sensor-local newtons. "
        "tactile_deform3 PNG tiles are 60x60 XYZ maps in the listed row and column order. "
        f"q = RGB - {list(DEFORM3_ZERO_CODE)}, displacement_mm = q * abs(q) * {DEFORM3_MM_PER_CODE_SQUARED}."
    )


def exchange(message):
    print(json.dumps(message, allow_nan=False), flush=True)
    return json.loads(input())


class PausedBudget:
    """One single-environment episode. Charge active model turns and completed control ticks."""

    def __init__(self, limit_s, hz):
        self.limit_s = limit_s
        self.hz = hz
        self.model_s = 0.0
        self.expired = False

    def remaining(self, step):
        return self.limit_s - self.model_s - step / self.hz

    def require_tick(self, step):
        # Check before requesting a new decision and before emitting each queued frame.
        if self.expired or self.model_s + (step + 1) / self.hz >= self.limit_s:
            self.expired = True
            raise DecisionBudgetExpired

    def charge(self, step, reply):
        seconds = reply["model_seconds"]
        if type(seconds) not in (int, float) or not 0 <= seconds <= self.remaining(step):
            raise ValueError("Invalid model duration")
        self.model_s += seconds
        if reply.get("budget_exhausted"):
            self.expired = True
            raise DecisionBudgetExpired
        self.require_tick(step)
        return reply["chunk"]


class Episode:
    def __init__(self):
        self.session = uuid4().hex
        self.queue = deque()
        self.step = 0

    def decide(self, frame, policy):
        request = {
            "step": self.step,
            "instruction": frame["instruction"],
            "state": {k: v.tolist() for k, v in frame["state"].items()},
            "images": {k: encode(v["color"], ".jpg") for k, v in frame["vision"].items()},
            "calibration": {k: np.asarray(v).tolist() for k, v in frame["stereo_calibration"].items()},
        }
        if policy.interface.tactile_keys:
            request["tactile"] = {k: v.tolist() for k, v in frame["tactile"].items()}
            add_deformation_maps(request, frame)
        if self.step == 0:
            request["parts"] = {k: policy.embodiment.part(k).joint_names for k in policy.interface.part_keys}
            request["cameras"] = list(frame["vision"])
            request["hz"] = policy.embodiment.control_hz
        if policy.budget is not None:
            request["remaining_budget_s"] = policy.budget.remaining(self.step)
        reply = policy.ask({"session": self.session, "env": frame["env_idx"], **request})
        if policy.budget is not None:
            reply = policy.budget.charge(self.step, reply)
        actions = validate_chunk(reply)
        rows = [{key: np.asarray(values, dtype=np.float32) for key, values in row.items()} for row in actions]
        action_matrix_from_frames(rows, policy.interface, policy.embodiment)
        self.queue.extend(rows)


class RuaPolicy(PolicyModel):
    name = "rua"
    version = "3"
    supported_tracks = STEREO_TRACKS
    tactile_inputs = ("force", "deform3")
    # Arena consumes one tick per RPC. The remaining model frames stay in the episode queue.
    action_horizon = 1
    obs_history = False

    def __init__(self, ask=exchange, *, budget=None):
        super().__init__()
        self.ask = ask
        self.budget = budget
        self.configure()

    def configure(self):
        self.episodes = {}
        self.frames = {}

    def reset(self, env_ids):
        for idx in env_ids:
            self.episodes.pop(idx, None)
            self.frames.pop(idx, None)

    def update_obs(self, frames):
        for frame in frames:
            check_public_frame(frame, track=self.interface.track)
            self.frames[frame["env_idx"]] = frame

    def get_action_chunk(self, env_id, observation_step):
        """Transfer the complete validated chunk to Arena, including its first frame."""
        if self.budget is not None:
            raise ValueError("Paused budgets require tick-by-tick playback")
        if env_id not in self.episodes:
            self.episodes[env_id] = Episode()
        episode = self.episodes[env_id]
        if episode.queue or observation_step < episode.step:
            raise ValueError("Cannot change playback mode or rewind a running episode")
        episode.step = observation_step
        episode.decide(self.frames.pop(env_id), self)
        chunk = list(episode.queue)
        episode.queue.clear()
        episode.step += len(chunk)
        return chunk

    def get_action(self, env_ids):
        chunks = []
        for idx in env_ids:
            frame = self.frames.pop(idx)
            if idx not in self.episodes:
                self.episodes[idx] = Episode()
            episode = self.episodes[idx]
            if self.budget is not None:
                if self.num_envs != 1:
                    raise ValueError("Paused budgets require a single environment")
                self.budget.require_tick(episode.step)
            if not episode.queue:
                episode.decide(frame, self)
            chunks.append([episode.queue.popleft()])
            episode.step += 1
        return chunks


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    PolicyServer(RuaPolicy(), "127.0.0.1", args.port).serve_forever()
