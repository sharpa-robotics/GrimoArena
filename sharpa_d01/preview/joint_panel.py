# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Arena policy that holds the reset pose and moves body, arm and hand joints to targets set over HTTP."""

import json
import math
import os
import time
from collections import deque
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Lock, Thread

from isaaclab_arena.assets.register import register_policy
from isaaclab_arena.policy.policy_base import PolicyBase, PolicyCfg
from sharpa_d01.config import PREVIEW_QUALITIES
from sharpa_d01.preview.task_overlay import WEB_PANEL_URL_ENV
from sharpa_d01.robot.joints import ARM_JOINTS, BODY_JOINTS, HAND_SUFFIXES, MOTION_JOINTS, POSITION_JOINTS

JOINT_GROUPS = (
    ("torso", [name for name in BODY_JOINTS if name.startswith("lower_body")]),
    ("neck", [name for name in BODY_JOINTS if name.startswith("neck")]),
    ("left_arm", [name for name in ARM_JOINTS if name.startswith("left")]),
    ("right_arm", [name for name in ARM_JOINTS if name.startswith("right")]),
    ("left_hand", [f"left_{suffix}" for suffix in HAND_SUFFIXES]),
    ("right_hand", [f"right_{suffix}" for suffix in HAND_SUFFIXES]),
)
"""Panel groups of the adjustable joints, together covering MOTION_JOINTS."""
STATE_PERIOD_S = 0.05
"""Minimum wall-clock interval between measured-state snapshots."""


class JointPanel:
    """Joint targets shared between HTTP request threads and the simulation loop."""

    def __init__(self, names, lower, upper, home, *, render_quality=None, physics_solver=None):
        """Create targets at the home pose.

        Args:
            names: Adjustable joint names.
            lower: Lower target bound of each joint, in radians.
            upper: Upper target bound of each joint, in radians.
            home: Reset position of each joint, in radians.
            render_quality: Initial task camera profile, or None when the window has no quality control.
            physics_solver: Effective solver of this simulation instance.
        """
        self.names = list(names)
        self.index = {name: i for i, name in enumerate(self.names)}
        self.lower = [float(value) for value in lower]
        self.upper = [float(value) for value in upper]
        self.home = [min(max(float(value), lo), hi) for value, lo, hi in zip(home, self.lower, self.upper)]
        self.targets = list(self.home)
        self.revision = 0
        """Increments whenever targets change."""
        self._lock = Lock()
        self._reset_requested = False
        self._render_quality = render_quality
        self.physics_solver = physics_solver
        self._requested_quality = None
        self._quality_error = None
        self._preview = None
        self._step_samples = deque()
        self._measured = {"step": None, "commanded": list(self.home), "positions": list(self.home)}

    def set_targets(self, positions: dict) -> None:
        """Move the named joints' targets, clipped to their bounds; other joints keep theirs.

        Args:
            positions: Joint name to target in radians.
        """
        assert isinstance(positions, dict) and positions, "positions must be a nonempty object"
        updates = {}
        for name, value in positions.items():
            assert name in self.index, f"Unknown adjustable joint: {name}"
            assert type(value) in (int, float) and math.isfinite(value), f"{name}: target must be a finite number"
            i = self.index[name]
            updates[i] = min(max(float(value), self.lower[i]), self.upper[i])
        with self._lock:
            for i, value in updates.items():
                self.targets[i] = value
            self.revision += 1

    def go_home(self) -> None:
        """Move every target to the home pose."""
        with self._lock:
            self.targets = list(self.home)
            self.revision += 1

    def read_targets(self) -> tuple[int, list[float]]:
        """Return the target revision and a copy of the targets."""
        with self._lock:
            return self.revision, list(self.targets)

    def request_reset(self):
        """Request a normal environment reset on the simulation thread."""
        with self._lock:
            self._reset_requested = True

    def take_reset(self):
        with self._lock:
            requested, self._reset_requested = self._reset_requested, False
            return requested

    def request_quality(self, quality):
        """Queue a camera-only update. HTTP threads never touch OVRTX or the simulation."""
        with self._lock:
            if self._render_quality is None or quality not in PREVIEW_QUALITIES:
                raise ValueError("Expected full or performance on a switchable preview")
            self._requested_quality = quality
            self._quality_error = None

    @property
    def requested_quality(self):
        with self._lock:
            return self._requested_quality

    def finish_quality(self, quality, error=None):
        """Report the applied profile without discarding a newer request that arrived during a switch."""
        with self._lock:
            if error is None:
                self._render_quality = quality
            if self._requested_quality == quality:
                self._requested_quality = None
                self._quality_error = error

    @property
    def preview(self):
        with self._lock:
            return self._preview

    def publish(self, step: int, commanded, positions, preview=None, *, link_poses_w=None) -> None:
        """Publish a single simulation step's joint angles and optional world-space link poses (xyz, xyzw)."""
        with self._lock:
            if preview is not None:
                # Measure completed env.step calls per wall second, independent of GUI and HTTP refresh rates.
                now = time.monotonic()
                samples = self._step_samples
                if samples and step < samples[-1][1]:
                    samples.clear()
                samples.append((now, step))
                while len(samples) > 1 and now - samples[1][0] >= 1.0:
                    samples.popleft()
                elapsed = now - samples[0][0]
                rate = (step - samples[0][1]) / elapsed if elapsed >= 0.5 else None
                preview = {**preview, "sim_hz": rate}
            self._preview = preview
            self._measured = {"step": step, "commanded": list(commanded), "positions": list(positions)}
            if link_poses_w is not None:
                self._measured["link_poses_w"] = link_poses_w

    def state(self) -> dict:
        """Return joint names, groups, bounds, home, targets and the latest commanded and measured positions."""
        with self._lock:
            return {
                "joints": self.names,
                "groups": [{"name": name, "joints": joints} for name, joints in JOINT_GROUPS],
                "lower": self.lower,
                "upper": self.upper,
                "home": self.home,
                "targets": list(self.targets),
                "revision": self.revision,
                "preview": self._preview,
                "render_quality": self._render_quality,
                "physics_solver": self.physics_solver,
                "pending_quality": self._requested_quality,
                "quality_error": self._quality_error,
                **self._measured,
            }


def serve_panel(panel: JointPanel, host: str, port: int) -> ThreadingHTTPServer:
    """Serve GET /state, POST /targets with {"positions": {name: rad}} and POST /home on a daemon thread."""

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        # Don't let a delayed TCP ACK hold the JSON body behind its headers during a drag.
        disable_nagle_algorithm = True

        def _reply(self, status, body):
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/state":
                self._reply(200, panel.state())
            else:
                self._reply(404, {"error": "not found"})

        def do_POST(self):
            try:
                # Consume the request body even for /home and unknown routes on a persistent connection.
                length = int(self.headers.get("Content-Length") or 0)
                if length < 0:
                    self.close_connection = True
                    raise ValueError("Invalid content length")
                data = self.rfile.read(length)
                if self.path in ("/targets", "/preview"):
                    body = json.loads(data or b"{}")
                    assert isinstance(body, dict), "Request body must be an object"
                    if self.path == "/targets":
                        panel.set_targets(body.get("positions"))
                    elif body.get("action") == "reset":
                        panel.request_reset()
                    elif body.get("action") == "render_quality":
                        panel.request_quality(body.get("quality"))
                    else:
                        raise ValueError("Expected reset or render_quality")
                elif self.path == "/home":
                    panel.go_home()
                else:
                    self._reply(404, {"error": "not found"})
                    return
            except (AssertionError, ValueError) as exc:
                self._reply(400, {"error": str(exc)})
                return
            self._reply(200, panel.state())

        def log_message(self, *_):
            pass

    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    Thread(target=server.serve_forever, name="d01-joint-panel", daemon=True).start()
    return server


@dataclass
class JointPanelPolicyCfg(PolicyCfg):
    host: str = "127.0.0.1"
    """Address of the joint panel HTTP server."""
    port: int = 8791
    """Port of the joint panel HTTP server."""


class PreviewClock:
    """Pace control steps against wall time without replaying a backlog after a pause."""

    def __init__(self, step_dt: float):
        self._period = step_dt
        self._next_step = 0.0

    def wait(self):
        now = time.monotonic()
        if now < self._next_step:
            time.sleep(self._next_step - now)
            now = time.monotonic()
        if now - self._next_step >= self._period:
            self._next_step = now
        self._next_step += self._period


@register_policy
class JointPanelPolicy(PolicyBase[JointPanelPolicyCfg]):
    """Hold the reset pose and move each environment toward the panel's targets at the Home task's joint speeds."""

    name = "sharpa_d01_joint_panel"

    def __init__(self, config):
        super().__init__(config)
        self.panel = None
        self.server = None
        self.actions = None
        self._reset_ids = None
        self._last_publish = 0.0
        self.preview_task = None
        self._preview_camera = None
        self._clock = None
        self._simulator = None

    def _start(self, env):
        import torch

        from sharpa_d01.robot.home import home_joint_speeds

        base = env.unwrapped
        robot = base.scene["robot"]
        if getattr(base.cfg, "d01_realtime_preview", False):
            self._clock = PreviewClock(base.step_dt)
        self._web_view = bool(os.environ.get(WEB_PANEL_URL_ENV)) and base.num_envs == 1
        if self._web_view:
            print(f"D01 preview timing: control_dt={base.step_dt} physics_dt={base.cfg.sim.dt}", flush=True)
        indices, names = robot.find_joints(POSITION_JOINTS, preserve_order=True)
        assert names == POSITION_JOINTS, "Joint order differs from the D01 action layout"
        self._motion_ids = indices[: len(MOTION_JOINTS)]
        # Single-world commands enter the host-side protocol buffer. Keep the speed ramp there too.
        device = "cpu" if base.num_envs == 1 else base.device
        self.reset_pose = robot.data.default_joint_pos.torch[:, indices].to(device).clone()
        limits = base.action_manager.get_term("joint_positions").target_limits[0, : len(MOTION_JOINTS)].cpu()
        self.panel = JointPanel(
            MOTION_JOINTS,
            limits[:, 0].tolist(),
            limits[:, 1].tolist(),
            self.reset_pose[0, : len(MOTION_JOINTS)].tolist(),
            render_quality=getattr(base.cfg, "d01_preview_quality", None),
            physics_solver=getattr(base.cfg, "d01_physics_solver", None),
        )
        speeds = home_joint_speeds()
        self.max_delta = torch.tensor([speeds[name] * base.step_dt for name in MOTION_JOINTS], device=device)
        wheels = base.action_manager.total_action_dim - len(POSITION_JOINTS)
        self.actions = torch.cat((self.reset_pose, self.reset_pose.new_zeros((base.num_envs, wheels))), dim=1)
        self._revision, targets = self.panel.read_targets()
        self.targets = torch.tensor(targets, device=device)
        if base.num_envs == 1:
            from sharpa_d01.interface.simulator_interface import D01SimulatorInterface
            from sharpa_d01.preview.preview_task import PreviewTask
            from sharpa_d01.preview.third_person_preview import THIRD_PERSON_CAMERA_NAME

            self._simulator = D01SimulatorInterface(env, arena_managed=True)
            self.preview_task = PreviewTask(base)
            self._preview_camera = base.scene.sensors.get(THIRD_PERSON_CAMERA_NAME)
            if self._preview_camera is not None:
                self._preview_camera.d01_joint_panel = self.panel
        self.server = serve_panel(self.panel, self.config.host, self.config.port)
        print(f"D01 joint panel: http://{self.config.host}:{self.config.port}/state", flush=True)

    def reset(self, env_ids=None):
        if self.panel is None:
            return
        self._reset_ids = slice(None) if env_ids is None else env_ids
        self._last_publish = 0.0
        self.panel.go_home()

    def get_action(self, env, observation):
        import torch

        base = env.unwrapped
        if self.panel is None:
            self._start(env)
        elif self._reset_ids is not None:
            ids = slice(None) if self._simulator is not None else self._reset_ids
            self.actions[ids, : len(POSITION_JOINTS)] = self.reset_pose[ids]
            self._reset_ids = None
            if self.preview_task:
                self.preview_task.reset(base)
        elif self.preview_task:
            self.preview_task.observe_step()
        if self._clock is not None:
            self._clock.wait()
        if self.panel.take_reset():
            base.sim.request_reset()
        revision, targets = self.panel.read_targets()
        if revision != self._revision:
            self._revision = revision
            self.targets = torch.tensor(targets, device=self.actions.device)
        motion = self.actions[:, : len(MOTION_JOINTS)]
        motion += torch.clamp(self.targets - motion, -self.max_delta, self.max_delta)
        now = time.monotonic()
        if now - self._last_publish >= STATE_PERIOD_S:
            self._last_publish = now
            data = base.scene["robot"].data
            if self._simulator is not None:
                measured = self._simulator.get_joint_positions()
            else:
                measured = data.joint_pos.torch[0, self._motion_ids].tolist()
            link_poses_w = None
            if self._web_view:
                # Read actor frames, not centres of mass. Only the simulation thread touches device tensors.
                link_poses_w = dict(zip(data.body_names, data.body_link_pose_w.torch[0].tolist(), strict=True))
            report = self.preview_task.snapshot() if self.preview_task else None
            self.panel.publish(
                int(base.common_step_counter), motion[0].tolist(), measured, report, link_poses_w=link_poses_w
            )
        if self._simulator is not None:
            # Arena owns env.step and reset. Submit the targets of all parts in MOTION_JOINTS order.
            self._simulator.send_joint_positions(motion[0].tolist())
            actions, _ = self._simulator.build_step_actions()
            return actions
        return self.actions.clone()

    def close(self):
        if self._preview_camera is not None:
            self._preview_camera.d01_joint_panel = None
            self._preview_camera = None
        self.preview_task = None
        self._simulator = None
        if self.server is not None:
            self.server.shutdown()
            self.server.server_close()
            self.server = None
