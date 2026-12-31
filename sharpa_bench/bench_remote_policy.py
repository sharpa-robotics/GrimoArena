# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Arena policy that evaluates any benchmark PolicyServer through the shared protocol."""

from __future__ import annotations

import gymnasium as gym
import json
import math
import numpy as np
import time
import torch
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

from isaaclab_arena.assets.register import register_policy
from isaaclab_arena.policy.policy_base import PolicyBase, PolicyBudgetExpired, PolicyCfg
from sharpa_policy_protocol.model import DecisionBudgetExpired
from sharpa_policy_protocol.spec import BASE


@dataclass
class BenchRemotePolicyCfg(PolicyCfg):
    """Connection and interface settings for ``BenchRemotePolicy``."""

    host: str = "localhost"
    port: int = 8000
    track: str = "core"
    """Benchmark track requested in the handshake."""

    instruction: str = ""
    """Instruction sent with every ObsFrame; empty uses the task's language instruction."""

    connect_timeout_s: float = 900.0
    """Time to keep retrying the first connection while the server loads its model."""

    request_timeout_s: float | None = 120.0
    dynamic_latency: bool = False
    """Measure each agent decision independently. Mutually exclusive with a positive fixed latency."""
    inference_latency_s: float = 0.0
    """Simulated time from an observation to the first action of the chunk inferred from it, rounded up to whole
    control steps. The simulation keeps running meanwhile, and the robot holds its last joint targets with zero base
    velocity; before an episode's first chunk it holds its start pose. 0 pauses the simulation instead."""

    jpeg_quality: int = 95
    """JPEG quality of images on the wire; 0 sends raw arrays."""

    output_dir: str = ""
    """Directory for a video, a poster and an object trajectory per environment episode; empty disables them."""

    episode_stems: list[str] = field(default_factory=list)
    """Paths below ``output_dir``, without suffix, for each environment's first counted episode, such as
    ``T21/A/007``; empty uses ``env<id>_episode<n>``. Later episodes of an environment append ``_episode<n>``."""

    video_cameras: list[str] = field(default_factory=lambda: ["cam_head"])
    """Benchmark cameras in the video, side by side."""

    video_size: list[int] = field(default_factory=lambda: [320, 240])
    """Width and height of each camera's view in the video."""

    video_fps: float = 15.0
    """Video frame rate; the control rate divided by a whole number of steps."""

    video_crf: int = 28
    """H.264 constant rate factor of the video; higher is smaller."""

    tracked_objects: list[str] = field(default_factory=list)
    """Rigid objects whose positions relative to the environment origin are saved every step."""


def inference_hold_steps(latency_s: float, control_hz: float) -> int:
    """Return the whole control steps that pass during an inference of ``latency_s`` seconds, rounded up."""
    assert latency_s >= 0, f"Inference latency must not be negative, got {latency_s}"
    return math.ceil(latency_s * control_hz - 1e-6)


@dataclass
class DecisionClock:
    """Keep per-environment simulation steps and rounding credit for a sequential controller."""

    step: int = 0
    credit: float = 0.0

    def holds(self, seconds: float, hz: float, streaming: bool) -> int:
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError("Expected a finite non-negative decision duration")
        if not streaming or not self.step:
            return inference_hold_steps(seconds, hz)
        # A step-driven program can prepare its next target within the previous tick.
        # Carry only the fractional excess already charged, never bank idle time.
        excess = max(0.0, seconds * hz - 1.0)
        remaining = excess - self.credit
        count = max(0, math.ceil(remaining - 1e-6))
        self.credit = count - remaining
        return count


class RolloutRecorder:
    """Write each environment episode's camera views to an mp4 and its last frame to a JPEG poster, and its tracked
    object positions and the steps on which each of the scene task's final success conditions held to JSON.
    When the environment records state traces (sharpa_d01.evaluation.state_trace), the episode's trace goes to
    ``<stem>.states.npz``.

    The mp4 is H.264 in yuv420p with its index at the front, so browsers can play it while it downloads.
    """

    def __init__(
        self,
        output_dir: Path,
        num_envs: int,
        control_hz: float,
        tracked_objects: list[str],
        episode_stems: list[str] = (),
        cameras: list[str] = ("cam_head",),
        size: tuple[int, int] = (320, 240),
        fps: float = 15.0,
        crf: int = 28,
    ):
        assert not episode_stems or len(episode_stems) == num_envs, "Give one episode stem per environment"
        self.output_dir = output_dir
        self.stride = round(control_hz / fps)
        assert self.stride >= 1 and abs(control_hz / self.stride - fps) < 1e-3, f"{fps} fps must divide {control_hz} Hz"
        self.fps = control_hz / self.stride
        self.cameras = tuple(cameras)
        self.size = tuple(size)
        self.crf = crf
        self.tracked_objects = tracked_objects
        self.episode_stems = list(episode_stems)
        self.episodes = [0] * num_envs
        self.writers: list = [None] * num_envs
        self.steps = [0] * num_envs
        self.last_frames: list[dict | None] = [None] * num_envs
        self.positions: list[dict[str, list]] = [{} for _ in range(num_envs)]
        self.conditions: list[tuple[str, object]] | None = None
        """Label and predicate of each final success condition, built on the first step."""
        self.condition_steps: list[list[list[bool]]] = [[] for _ in range(num_envs)]
        self.state_traces = None
        """The environment's StateTraceRecorder, when it has one."""
        output_dir.mkdir(parents=True, exist_ok=True)

    def _stem(self, env_id: int) -> Path:
        episode = self.episodes[env_id]
        if not self.episode_stems:
            return self.output_dir / f"env{env_id}_episode{episode:03d}"
        stem = self.episode_stems[env_id]
        return self.output_dir / (stem if episode == 0 else f"{stem}_episode{episode:03d}")

    def _view(self, frame: dict) -> np.ndarray:
        """Return the frame's cameras resized to ``size`` and placed side by side."""
        from PIL import Image

        views = []
        for key in self.cameras:
            image = Image.fromarray(frame["vision"][key]["color"])
            views.append(np.asarray(image.resize(self.size, Image.Resampling.BOX)))
        return np.concatenate(views, axis=1)

    def add_step(self, env: gym.Env, frames: list[dict]) -> None:
        import imageio.v2 as imageio

        base = env.unwrapped
        self.state_traces = getattr(base, "d01_state_trace", None)
        # Only counted episodes are written; spare ones only keep a spent environment in a valid state.
        active = base.active_episode_mask.tolist()
        frames = [frame for frame in frames if active[frame["env_idx"]]]
        for frame in frames:
            env_id = frame["env_idx"]
            step = self.steps[env_id]
            self.steps[env_id] += 1
            self.last_frames[env_id] = frame
            if step % self.stride:
                continue
            view = self._view(frame)
            if self.writers[env_id] is None:
                path = self._stem(env_id).with_suffix(".mp4")
                path.parent.mkdir(parents=True, exist_ok=True)
                self.writers[env_id] = imageio.get_writer(
                    path,
                    fps=self.fps,
                    codec="libx264",
                    quality=None,
                    pixelformat="yuv420p",
                    macro_block_size=1,
                    ffmpeg_params=["-crf", str(self.crf), "-movflags", "+faststart"],
                )
            self.writers[env_id].append_data(view)
        if self.conditions is None:
            self.conditions = _success_conditions(base)
        if self.conditions:
            held = torch.stack([predicate(base).reshape(-1) for _, predicate in self.conditions], dim=1).cpu().tolist()
            for frame in frames:
                self.condition_steps[frame["env_idx"]].append(held[frame["env_idx"]])
        origins = base.scene.env_origins
        origins = origins.torch if hasattr(origins, "torch") else origins
        for name in self.tracked_objects:
            positions = base.scene[name].data.root_pos_w
            positions = positions.torch if hasattr(positions, "torch") else positions
            t_E = (positions - origins).detach().cpu().numpy()
            for frame in frames:
                env_id = frame["env_idx"]
                self.positions[env_id].setdefault(name, []).append(t_E[env_id].tolist())

    def end_episode(self, env_id: int) -> None:
        if self.writers[env_id] is None and not self.positions[env_id] and not self.condition_steps[env_id]:
            return
        if self.writers[env_id] is not None:
            from PIL import Image

            self.writers[env_id].close()
            self.writers[env_id] = None
            poster = self._view(self.last_frames[env_id])
            Image.fromarray(poster).save(self._stem(env_id).with_suffix(".jpg"), quality=85)
        self.steps[env_id] = 0
        self.last_frames[env_id] = None
        trace = self.state_traces.take(env_id) if self.state_traces is not None else None
        if trace is not None:
            np.savez_compressed(self._stem(env_id).with_suffix(".states.npz"), **trace)
        trajectory = {name: values for name, values in self.positions[env_id].items()}
        steps = np.array(self.condition_steps[env_id], dtype=bool).reshape(-1, len(self.conditions or []))
        conditions = {}
        for index, (label, _) in enumerate(self.conditions or []):
            held = np.flatnonzero(steps[:, index])
            conditions[label] = {
                "held_steps": int(held.size),
                "first_held_step": int(held[0]) if held.size else None,
                "held_at_end": bool(steps[-1, index]) if len(steps) else None,
            }
        all_held = np.flatnonzero(steps.all(axis=1)) if steps.size else np.array([], dtype=int)
        record = {
            "positions_E": trajectory,
            "steps": len(steps),
            "success_conditions": conditions,
            "all_conditions_held_steps": int(all_held.size),
        }
        self._stem(env_id).with_suffix(".json").write_text(json.dumps(record) + "\n")
        summary = ", ".join(f"{name} {np.round(values[-1], 3).tolist()}" for name, values in trajectory.items())
        unmet = [label for label, value in conditions.items() if not value["held_at_end"]]
        print(f"[RolloutRecorder] env {env_id} episode {self.episodes[env_id]} final: {summary} unmet at end: {unmet}")
        self.positions[env_id] = {}
        self.condition_steps[env_id] = []
        self.episodes[env_id] += 1


def _success_conditions(base) -> list[tuple[str, object]]:
    """Return a label and predicate for each final success condition of the D01 scene task, if it has one."""
    from isaaclab_arena.progress_tracking.progress_tracker import _create_predicate_from_config
    from isaaclab_arena.tasks.task_success import final_conditions, make_condition_term

    task = getattr(base.cfg, "d01_scene_metadata", {}).get("scene", {}).get("task") or {}
    if "success" not in task:
        return []
    conditions = []
    for index, node in enumerate(final_conditions(task["success"])):
        names = [str(node[key]) for key in ("subject_name", "receiver_name") if key in node]
        label = f"{index}:{node.get('predicate', next(iter(node)))}({', '.join(names)})"
        conditions.append((label, _create_predicate_from_config(make_condition_term(node), base)))
    return conditions


def _hold_frame(action: dict) -> dict:
    """Return an ActionFrame that keeps ``action``'s joint targets and stops the base."""
    if BASE not in action:
        return action
    return {**action, BASE: np.zeros_like(action[BASE])}


@register_policy
class BenchRemotePolicy(PolicyBase[BenchRemotePolicyCfg]):
    """Send ObsFrames to a PolicyServer and execute its action chunks.

    A new chunk is requested for an environment only when its previous chunk is used up; an environment reset discards
    its remaining actions and clears its server-side state. With ``inference_latency_s`` the environment then holds
    its last targets (its start pose before the first chunk) for the steps the inference takes and executes the whole
    new chunk afterwards; the wall time of the request itself never matters. Every environment's ObsFrame is sent each
    step when the server keeps an observation history, otherwise only those of the environments requesting a chunk on
    that step. An environment whose counted episode is over (``active_episode_mask`` False; it only keeps the batch
    valid until the others finish) repeats its last action instead of asking the server, and its ObsFrames are no
    longer sent, so the server spends no inference on it.
    """

    name = "sharpa_bench_remote"

    def __init__(self, config: BenchRemotePolicyCfg):
        super().__init__(config)
        self.task_description = None
        self.client = None
        self.adapter = None
        self.server_info: dict | None = None
        self.recorder: RolloutRecorder | None = None
        self._queues: list[deque] = []
        self._last_actions: list[dict | None] = []
        """Each environment's most recently executed ActionFrame, repeated once its counted episode is over."""
        if config.dynamic_latency and config.inference_latency_s != 0:
            raise ValueError("Choose dynamic or fixed inference latency, not both")
        self._clocks: dict[int, DecisionClock] = {}
        self._hold_steps = 0
        """Control steps an environment holds its targets before each chunk."""
        self._first_chunk: list[bool] = []
        """Whether each environment's next chunk is the first of its episode."""
        self._obs_history = True
        """Whether the server reads every step's ObsFrames; servers that predate the handshake field do."""

    def _connect(self, env: gym.Env) -> None:
        from sharpa_d01.evaluation.d01_interface_adapter import D01InterfaceAdapter
        from sharpa_policy_protocol.client import PolicyClient
        from sharpa_policy_protocol.spec import D01, interface_for_track

        interface = interface_for_track(self.config.track)
        self.adapter = D01InterfaceAdapter(env, interface)
        self.client = PolicyClient(
            self.config.host,
            self.config.port,
            connect_timeout_s=self.config.connect_timeout_s,
            request_timeout_s=self.config.request_timeout_s,
            jpeg_quality=self.config.jpeg_quality or None,
        )
        control_hz = 1.0 / env.unwrapped.step_dt
        self.server_info = self.client.hello(D01.name, interface.track, self.adapter.num_envs, control_hz)
        # Servers that predate the handshake field read the fingertip force only.
        self.adapter.tactile_inputs = tuple(self.server_info.get("tactile_inputs", ("force",)))
        print(
            f"[{type(self).__name__}] Connected to {self.server_info['policy_name']}"
            f" {self.server_info['policy_version']}, horizon {self.server_info['action_horizon']}"
            + (f", tactile inputs {list(self.adapter.tactile_inputs)}" if interface.tactile_keys else "")
        )
        self._queues = [deque() for _ in range(self.adapter.num_envs)]
        self._last_actions = [None] * self.adapter.num_envs
        self._first_chunk = [True] * self.adapter.num_envs
        self._control_hz = control_hz
        self._hold_steps = inference_hold_steps(self.config.inference_latency_s, control_hz)
        if self.config.dynamic_latency and self.server_info["policy_name"] not in ("rua", "rax", "aspire"):
            raise ValueError("Dynamic latency requires an RUA, RAX or ASPIRE policy")
        print(
            f"[{type(self).__name__}] "
            + (
                "Measured decision latency per environment"
                if self.config.dynamic_latency
                else (
                    f"The simulation runs on during inference: {self._hold_steps} control steps per chunk"
                    f" ({self.config.inference_latency_s} s)"
                    if self._hold_steps
                    else "The simulation pauses during inference"
                )
            )
        )
        self._obs_history = bool(self.server_info.get("obs_history", True))
        self.client.reset(list(range(self.adapter.num_envs)))
        if self.config.output_dir:
            self.recorder = RolloutRecorder(
                Path(self.config.output_dir),
                self.adapter.num_envs,
                control_hz,
                list(self.config.tracked_objects),
                episode_stems=list(self.config.episode_stems),
                cameras=list(self.config.video_cameras),
                size=tuple(self.config.video_size),
                fps=self.config.video_fps,
                crf=self.config.video_crf,
            )

    def _enqueue(self, idx, frame, chunk, holds):
        if holds:
            held = frame["state"] if self._first_chunk[idx] else self._last_actions[idx]
            self._queues[idx].extend([_hold_frame(held)] * holds)
        self._first_chunk[idx] = False
        self._queues[idx].extend(chunk)

    def _request_decision(self, idx: int, frame: dict) -> None:
        # Only time this environment's observation and response. A batched RPC would
        # charge every environment for all of the other programs' serial tool calls.
        clock = self._clocks.setdefault(idx, DecisionClock())
        streaming = self.server_info["policy_name"] in ("rax", "aspire")
        start = time.perf_counter()
        self.client.update_obs([frame])
        if streaming:
            (chunk,) = self.client.get_action([idx])
        else:
            chunk = self.client.get_action_chunk(idx, clock.step)
        seconds = time.perf_counter() - start
        holds = clock.holds(seconds, self._control_hz, streaming)
        self._enqueue(idx, frame, chunk, holds)
        print(
            f"[decision] env={idx} obs_step={clock.step} latency_s={seconds:.6f} hold_steps={holds} frames={len(chunk)}"
        )
        clock.step += holds + len(chunk)

    def get_action(self, env: gym.Env, observation: dict) -> torch.Tensor:
        if self.client is None:
            self._connect(env)
        instruction = self.config.instruction or self.task_description or ""
        frames = self.adapter.obs_frames(observation, instruction)
        if self.recorder is not None:
            self.recorder.add_step(env, frames)
        if len(self._last_actions) != len(self._queues):
            self._last_actions = [None] * len(self._queues)
            self._first_chunk = [True] * len(self._queues)
        mask = getattr(getattr(env, "unwrapped", None), "active_episode_mask", None)
        active = [True] * len(self._queues) if mask is None else [bool(a) for a in mask.tolist()]
        exhausted = []
        for env_id, queue in enumerate(self._queues):
            if queue:
                continue
            if not active[env_id] and self._last_actions[env_id] is not None:
                queue.append(self._last_actions[env_id])  # spent environment: hold, no inference
            else:
                exhausted.append(env_id)
        if self.config.dynamic_latency:
            for idx in exhausted:
                self._request_decision(idx, frames[idx])
        else:
            if self._obs_history:
                sent = [frame for frame in frames if active[frame["env_idx"]] or frame["env_idx"] in exhausted]
                if sent:
                    self.client.update_obs(sent)
            elif exhausted:
                self.client.update_obs([frames[env_id] for env_id in exhausted])
            if exhausted:
                try:
                    chunks = self.client.get_action(exhausted)
                except DecisionBudgetExpired as exc:
                    raise PolicyBudgetExpired from exc
                for idx, chunk in zip(exhausted, chunks):
                    self._enqueue(idx, frames[idx], chunk, self._hold_steps)
        self._last_actions = [queue.popleft() for queue in self._queues]
        return self.adapter.actions_to_tensor(self._last_actions)

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        if self.client is None:
            # The first connection resets every environment.
            return
        ids = list(range(len(self._queues))) if env_ids is None else [int(i) for i in env_ids.reshape(-1).tolist()]
        for env_id in ids:
            self._clocks.pop(env_id, None)
            self._queues[env_id].clear()
            self._first_chunk[env_id] = True
            if self.recorder is not None:
                self.recorder.end_episode(env_id)
        self.client.reset(ids)

    def close(self) -> None:
        if self.recorder is not None:
            for env_id in range(len(self._queues)):
                self.recorder.end_episode(env_id)
            self.recorder = None
        if self.client is not None:
            self.client.close()
            self.client = None

    @property
    def is_remote(self) -> bool:
        return True
