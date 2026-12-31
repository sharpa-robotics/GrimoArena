# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""An Arena policy that lets the RAX researcher drive one public development episode."""

import base64
import io
import json
import numpy as np
import os
import signal
import subprocess
import sys
import threading
import time
import yaml
from pathlib import Path

from PIL import Image

from projects.grimo.evaluation.grimo_eval import _run, scene_paths
from sharpa_bench.agents.artifact import AGENT_TRACKS, STEREO_TRACKS
from sharpa_bench.agents.trial import development_scene
from sharpa_policy_protocol.frames import action_matrix_from_frames
from sharpa_policy_protocol.model import PolicyModel
from sharpa_policy_protocol.server import PolicyServer
from sharpa_policy_protocol.spec import TACTILE_FINGERS


class DevelopmentEpisode(PolicyModel):
    name = "rax_interactive"
    supported_tracks = AGENT_TRACKS
    tactile_inputs = ("force", "deform3")
    action_horizon = 1

    def __init__(self, spec):
        super().__init__()
        self.spec = spec
        self.changed = threading.Condition()
        self.frame = self.target = self.process = self.listener = None
        self.step = -1
        self.remaining = 0
        self.last_observation = None
        self.closed = False

    def reset(self, env_ids):
        with self.changed:
            self.target = self.frame = None
            self.remaining = 0
            self.step = -1

    def update_obs(self, frames):
        if self.spec["track"] in STEREO_TRACKS:
            from sharpa_bench.agents.motion import check_public_frame

            for frame in frames:
                check_public_frame(frame, track=self.spec["track"])
        with self.changed:
            (self.frame,) = frames
            self.step += 1
            self.last_observation = self.step, self.frame
            self.changed.notify_all()

    def get_action(self, env_ids):
        with self.changed:
            self.changed.wait_for(lambda: self.closed or self.remaining)
            if self.closed:
                # close() has already reaped Arena; release its outstanding request.
                held = dict(self.frame["state"])
                if "base_velocity" in held:
                    held["base_velocity"] = [0, 0, 0]
                return [[held]]
            self.remaining -= 1
            return [[self.target]]

    def wait_frame(self, target, timeout):
        deadline = time.monotonic() + timeout
        with self.changed:
            while self.step < target:
                if self.process.poll() is not None:
                    if self.process.returncode:
                        raise RuntimeError(f"Arena exited with {self.process.returncode}; see {self.folder}/arena.log")
                    return False
                left = deadline - time.monotonic()
                if left <= 0:
                    raise TimeoutError("Arena did not deliver the requested development frame")
                self.changed.wait(min(0.25, left))
        return True

    def start(self, *, formal, seed):
        if formal:
            raise ValueError("Interactive control is restricted to development")
        self.folder = Path(self.spec["root"]) / f"interactive-{seed}"
        self.folder.mkdir()
        scene_file = scene_paths()[self.spec["task"]]
        local_scene = development_scene(scene_file, seed, self.folder)
        self.listener = PolicyServer(self, "127.0.0.1", 0).listen()
        port = self.listener.socket.getsockname()[1]
        threading.Thread(target=self.listener.serve_forever, daemon=True).start()
        cfg = _run(
            local_scene,
            self.spec["track"],
            "127.0.0.1",
            port,
            1,
            1,
            str(self.folder / "media"),
            self.spec.get("robot_config") or "",
        )
        cfg["environment_builder"].update(record_trajectories=True, export_partial_trajectories=True)
        cfg["policy"]["request_timeout_s"] = max(120, (self.spec.get("budget_hours") or 12) * 3600)
        config = self.folder / "experiment.yaml"
        config.write_text(yaml.safe_dump({"runs": {self.spec["task"]: cfg}}))
        with (self.folder / "arena.log").open("w") as log:
            self.process = subprocess.Popen(
                [
                    sys.executable,
                    "-u",
                    "-m",
                    "sharpa_d01.experiment_runner",
                    "--experiment_config",
                    str(config),
                    "--output_dir",
                    str(self.folder / "results"),
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        if not self.wait_frame(0, 900):
            raise RuntimeError("Arena exited before its first observation")
        return {"step_id": self.step}, []

    def evaluate(self):
        for path in (self.folder / "results").glob("*/episode_results_rebuild*.jsonl"):
            for line in path.read_text().splitlines():
                row = json.loads(line)
                if type(row.get("success")) is bool:
                    return {
                        "task_complete": row["success"],
                        "episode_ended": True,
                        "terminated_by": row.get("terminated_by"),
                    }
        return {"episode_ended": False, "score_status": "awaiting_arena_episode_result"}

    def call(self, name, args):
        with self.changed:
            if self.frame is None and name in (
                "d01_step",
                "d01_forward_kinematics",
                "d01_solve_ik",
                "d01_check_collision",
                "d01_plan_motion",
            ):
                raise ValueError("Episode has ended")
            if self.last_observation is None:
                raise ValueError("No Arena observation has arrived")
            step_id, frame = self.last_observation
        value = {"step_id": step_id, "instruction": frame["instruction"]}
        if name == "d01_get_robot_state":
            value["state"] = {k: v.tolist() for k, v in frame["state"].items()}
            if "tactile" in frame:
                value["tactile"] = {k: v.tolist() for k, v in frame["tactile"].items()}
        elif name == "d01_get_observation":
            cameras = ["cam_head"]
            if "stereo_calibration" in frame:
                cameras.append("cam_head_right")
                value["stereo_calibration"] = {k: v.tolist() for k, v in frame["stereo_calibration"].items()}
            value["camera_order"] = cameras
            content = []
            for camera in cameras:
                photo = io.BytesIO()
                Image.fromarray(frame["vision"][camera]["color"]).save(photo, format="JPEG")
                content.append(
                    {"type": "image", "mimeType": "image/jpeg", "data": base64.b64encode(photo.getvalue()).decode()}
                )
            if "tactile_deform3" in frame:
                rows = [[f"{side}_{finger}" for finger in TACTILE_FINGERS] for side in ("left", "right")]
                maps = frame["tactile_deform3"]
                atlas = np.vstack([np.hstack([maps[key] for key in row]) for row in rows])
                png = io.BytesIO()
                Image.fromarray(atlas).save(png, format="PNG")
                content.append(
                    {"type": "image", "mimeType": "image/png", "data": base64.b64encode(png.getvalue()).decode()}
                )
                value["tactile_deform3_tiles"] = rows
            return value, content
        elif name == "d01_faststereo" and self.spec["track"] in STEREO_TRACKS:
            from sharpa_bench.agents.faststereo import sample_depth

            value.update(sample_depth(frame, args["pixels_xy"]))
        elif (
            self.spec["track"] in STEREO_TRACKS
            and os.environ.get("ARENA_CUROBO_HOME")
            and name in ("d01_forward_kinematics", "d01_solve_ik", "d01_check_collision", "d01_plan_motion")
        ):
            from sharpa_bench.agents.motion import query

            value.update(query(name.removeprefix("d01_"), frame, args))
        elif name == "d01_step":
            targets = args["targets"]
            steps = args.get("steps", 1)
            if type(steps) is not int or not 1 <= steps <= 120:
                raise ValueError("steps must be between 1 and 120")
            if set(targets) != set(self.interface.part_keys):
                raise ValueError("Expected full action for this track")
            action_matrix_from_frames([targets], self.interface, self.embodiment)
            with self.changed:
                target_step = self.step + steps
                self.target, self.remaining = targets, steps
                self.changed.notify_all()
            if not self.wait_frame(target_step, 120):
                value.update(self.evaluate())
            value["step_id"] = self.step
        else:
            raise ValueError(name)
        return value, []

    def close(self):
        if self.process and self.process.poll() is None:
            os.killpg(self.process.pid, signal.SIGTERM)
            try:
                self.process.wait(timeout=60)
            except subprocess.TimeoutExpired:
                os.killpg(self.process.pid, signal.SIGKILL)
                self.process.wait()
        with self.changed:
            self.closed = True
            self.changed.notify_all()
        if self.listener:
            self.listener.shutdown()
        if self.last_observation is not None:
            step_id, frame = self.last_observation
            report = self.evaluate()
            record = {
                "mode": "interactive",
                "steps": step_id,
                "directory": str(self.folder),
                "terminated_by": report.get("terminated_by") or ["research_session_closed"],
                "success": report.get("task_complete"),
            }
            (self.folder / "trial.json").write_text(json.dumps(record, indent=2))
            Image.fromarray(frame["vision"]["cam_head"]["color"]).save(self.folder / "head.jpg")
