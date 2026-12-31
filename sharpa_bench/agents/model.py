# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Run an episode-long robot program against Arena's batched, step-driven policy API."""

import argparse
import hashlib
import json
import logging
import os
import select
import subprocess
import sys
import time
from pathlib import Path

from sharpa_bench.agents.artifact import AGENT_TRACKS, STEREO_TRACKS
from sharpa_bench.agents.motion import TOOLS
from sharpa_policy_protocol.frames import action_matrix_from_frames
from sharpa_policy_protocol.model import PolicyModel
from sharpa_policy_protocol.server import PolicyServer
from sharpa_policy_protocol.spec import BASE

logger = logging.getLogger(__name__)


class ProgramStopped(RuntimeError):
    """The program ended its episode: it exited, sent an invalid request or took too long for its next action."""


class Episode:
    """Suspend one isolated program at each action until its next Arena frame arrives."""

    def __init__(self, command):
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)
        os.set_blocking(self.process.stdin.fileno(), False)
        self.pending_step = None
        self.buffer = bytearray()
        self.step = 0
        self.targets = None
        self.started = False
        """Whether the program has sent a request, which shows that its sandbox and runtime work."""

    def close(self):
        if self.process.poll() is None:
            self.process.kill()
        self.process.wait(timeout=5)
        self.process.stdin.close()
        self.process.stdout.close()

    def reply(self, ident, value):
        self.write({"id": ident, "result": value})

    def write(self, message):
        data = json.dumps(message, allow_nan=False).encode()
        # A raw pipe write is allowed to be short, including on large camera replies.
        view = memoryview(data + b"\n")
        deadline = time.monotonic() + 30
        while view:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not select.select([], [self.process.stdin], [], remaining)[1]:
                raise ProgramStopped("Agent stopped reading its tool result")
            try:
                count = os.write(self.process.stdin.fileno(), view[:65536])
            except BrokenPipeError as exc:
                raise ProgramStopped("Agent program exited before the episode ended") from exc
            view = view[count:]

    def request(self, deadline):
        while b"\n" not in self.buffer:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not select.select([self.process.stdout], [], [], remaining)[0]:
                raise ProgramStopped("Agent program did not produce its next action")
            block = os.read(self.process.stdout.fileno(), 65536)
            if not block:
                raise ProgramStopped(f"Agent program exited before the episode ended (code {self.process.poll()})")
            self.buffer.extend(block)
            if len(self.buffer) > 1024 * 1024:
                raise ProgramStopped("Oversized agent request")
        line, _, self.buffer = self.buffer.partition(b"\n")
        try:
            return json.loads(line)
        except ValueError as exc:
            raise ProgramStopped("Agent program sent an invalid request") from exc

    def action(self, frame, interface, embodiment):
        if self.pending_step is not None:
            self.reply(self.pending_step, {"step": self.step})
            self.pending_step = None
        deadline = time.monotonic() + 90
        while True:
            message = self.request(deadline)
            request = self.operation(message)
            if request is None:
                continue
            ident, name, args = request
            self.started = True
            if name == "step":
                try:
                    targets = args["targets"]
                    if set(targets) != set(interface.part_keys):
                        raise ValueError("step requires every action part of the negotiated track")
                    action_matrix_from_frames([targets], interface, embodiment)
                except Exception as exc:
                    raise ProgramStopped(f"Invalid step targets: {exc}") from exc
                self.step += 1
                self.targets = targets
                self.pending_step = ident
                return targets
            if name == "get_robot_state":
                result = {
                    "step": self.step,
                    "instruction": frame["instruction"],
                    "state": {key: value.tolist() for key, value in frame["state"].items()},
                }
                if "tactile" in frame:
                    result["tactile"] = {k: v.tolist() for k, v in frame["tactile"].items()}
            elif name == "faststereo" and interface.track in STEREO_TRACKS:
                from sharpa_bench.agents.faststereo import check_pixels, sample_depth

                try:
                    check_pixels(frame, args["pixels_xy"])
                except Exception as exc:
                    raise ProgramStopped(f"Invalid faststereo pixels: {exc}") from exc
                result = sample_depth(frame, args["pixels_xy"])
                deadline = time.monotonic() + 90
            elif interface.track in STEREO_TRACKS and os.environ.get("ARENA_CUROBO_HOME") and name in TOOLS:
                from sharpa_bench.agents.motion import query

                result = query(name, frame, args)
                deadline = time.monotonic() + 90
            elif name == "get_observation":
                result = self.observation(frame)
            else:
                result = self.method_tool(name, args, frame, interface)
                deadline = time.monotonic() + 90
            self.reply(ident, result)

    def method_tool(self, name, args, frame, interface):
        raise ProgramStopped(f"Unknown Arena tool {name!r}")

    def operation(self, message):
        return message["id"], message["name"], message["arguments"]

    def observation(self, frame):
        import base64

        from sharpa_policy_protocol import codec

        return base64.b64encode(codec.pack(frame)).decode()


class AgentProgramModel(PolicyModel):
    supported_tracks = AGENT_TRACKS
    tactile_inputs = ("force", "deform3")
    action_horizon = 1
    obs_history = False
    episode_type = Episode

    def __init__(self, artifact, upstream, hold_after_stop=False):
        """Load a frozen program.

        Args:
            artifact: Directory with ``artifact.json`` and the program.
            upstream: Checkout of the method's upstream repository.
            hold_after_stop: When a program stops by itself, hold the robot's last targets with the base at rest until
                the episode ends, so that the episode is scored. Otherwise the request fails.
        """
        super().__init__()
        self.hold_after_stop = hold_after_stop
        self.held_targets = {}
        self.artifact = Path(artifact).resolve(strict=True)
        self.upstream = Path(upstream).resolve(strict=True)
        self.episodes = {}
        self.frames = {}
        manifest = json.loads((self.artifact / "artifact.json").read_text())
        self.supported_tracks = (manifest["track"],)
        if manifest["method"] != self.name or manifest["track"] not in type(self).supported_tracks:
            raise ValueError("Artifact method or track mismatch")
        self.version = manifest["sha256"]
        self.program = self.artifact / self.entrypoint
        if hashlib.sha256(self.program.read_bytes()).hexdigest() != self.version:
            raise ValueError("Frozen program digest mismatch")

    def configure(self):
        self.reset(list(self.episodes))
        self.frames.clear()

    def reset(self, env_ids):
        for env_id in env_ids:
            episode = self.episodes.pop(env_id, None)
            if episode is not None:
                episode.close()
            self.frames.pop(env_id, None)
            self.held_targets.pop(env_id, None)

    def update_obs(self, frames):
        if self.interface.track in STEREO_TRACKS:
            from sharpa_bench.agents.motion import check_public_frame

            for frame in frames:
                check_public_frame(frame, track=self.interface.track)
        for frame in frames:
            self.frames[frame["env_idx"]] = frame

    def get_action(self, env_ids):
        chunks = []
        for env_id in env_ids:
            frame = self.frames.pop(env_id)
            if env_id in self.held_targets:
                chunks.append([self.held_targets[env_id]])
                continue
            if env_id not in self.episodes:
                self.episodes[env_id] = self.episode_type(self.command())
            episode = self.episodes[env_id]
            try:
                chunks.append([episode.action(frame, self.interface, self.embodiment)])
            except ProgramStopped as exc:
                self.reset([env_id])
                if not self.hold_after_stop or not episode.started:
                    raise
                logger.warning(
                    "env %d: the program stopped after %d steps (%s); the robot holds its last targets until the"
                    " episode ends",
                    env_id,
                    episode.step,
                    exc,
                )
                self.held_targets[env_id] = self.hold_targets(episode, frame)
                chunks.append([self.held_targets[env_id]])
            except BaseException:
                self.reset([env_id])
                raise
        return chunks

    def hold_targets(self, episode, frame):
        """Return the last joint targets of a program, or the measured joints before its first step, and a still base."""
        targets = episode.targets or {key: frame["state"][key].tolist() for key in self.interface.part_keys}
        if BASE in targets:
            targets = {**targets, BASE: [0.0] * len(targets[BASE])}
        return targets

    def command(self):
        # Mount the interpreter and method libraries, never the checkout, scene, scores or operator home.
        command = [
            "bwrap",
            "--unshare-all",
            "--die-with-parent",
            "--new-session",
            "--cap-drop",
            "ALL",
            "--clearenv",
            "--setenv",
            "OPENBLAS_NUM_THREADS",
            "1",
            "--dir",
            "/proc",
            "--dev",
            "/dev",
            "--tmpfs",
            "/tmp",
            "--chdir",
            "/tmp",
        ]
        for directory in ("/usr", "/lib", "/lib64", sys.base_prefix, sys.prefix):
            if Path(directory).exists():
                # Resolve deployment symlinks before bwrap drops privileges. Preserve the interpreter path inside.
                source = str(Path(directory).resolve(strict=True)) if directory == sys.prefix else directory
                command.extend(["--ro-bind", source, directory])
        python = Path(sys.executable)
        if python.is_symlink():
            target = python.readlink()
            if target.is_absolute() and target.parent.parent != Path(sys.base_prefix):
                command.extend(["--ro-bind", sys.base_prefix, str(target.parent.parent)])
        command.extend(["--ro-bind", str(self.program), "/program/" + self.entrypoint])
        return command + self.worker_command()

    @classmethod
    def serve(cls):
        parser = argparse.ArgumentParser()
        parser.add_argument("--artifact", type=Path, required=True)
        parser.add_argument("--upstream", type=Path, required=True)
        parser.add_argument("--port", type=int, default=8000)
        parser.add_argument("--host", default="127.0.0.1")
        parser.add_argument(
            "--hold_after_stop",
            action="store_true",
            help="Hold the last targets until the episode ends when the program stops by itself, instead of failing",
        )
        args = parser.parse_args()
        model = cls(args.artifact, args.upstream, args.hold_after_stop)
        try:
            PolicyServer(model, args.host, args.port).serve_forever()
        finally:
            model.reset(list(model.episodes))
