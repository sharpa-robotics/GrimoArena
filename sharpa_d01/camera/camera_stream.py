# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Simulation-time camera sampling and cached observations shared by evaluation and preview."""

import math
from time import perf_counter

CAMERA_NAMES = ("head_camera_left", "head_camera_right", "wrist_camera_left", "wrist_camera_right")
CAMERA_SCENE_NAMES = dict(zip(("head_left", "head_right", "wrist_left", "wrist_right"), CAMERA_NAMES))


class CameraSchedule:
    """Sample on control boundaries without accumulating fractional-period rounding errors."""

    def __init__(self, fps: float, step_dt: float):
        if not math.isfinite(fps) or fps <= 0 or fps * step_dt > 1 + 1e-9:
            raise ValueError("camera_fps must be positive and no higher than the control frequency")
        self.fps = fps
        self.step_dt = step_dt
        self.last_slot = -1

    def slot(self, step: int) -> int:
        """Return the sample deadline reached by this control step."""
        return math.floor(step * self.step_dt * self.fps + 1e-9)

    def due(self, step: int) -> bool:
        """Whether this step reaches a new deadline or follows an invalidation."""
        return self.slot(step) != self.last_slot

    def mark(self, step: int) -> None:
        """Record a completed capture at this control boundary."""
        self.last_slot = self.slot(step)


class CameraStream:
    """Publish selected RGB batches and their sequence and simulation timestamp at a fixed average rate."""

    def __init__(self, scene, fps: float, step_dt: float, output_device: str = "gpu", camera_names=None):
        self.schedule = CameraSchedule(fps, step_dt)
        if output_device not in ("gpu", "cpu"):
            raise ValueError("camera_output_device must be gpu or cpu")
        self.scene = scene
        names = CAMERA_NAMES if camera_names is None else camera_names
        self.camera_names = tuple(name for name in names if name in scene.keys())
        assert self.camera_names, "CameraStream requires at least one camera"
        self.output_device = output_device
        self.frames = {}
        self.capture_count = 0
        self.capture_step: int | None = None
        self.capture_ready_event = None
        self.measure = False
        self.capture_seconds = []
        for name in self.camera_names:
            scene[name]._d01_camera_stream = self

    def invalidate(self) -> None:
        """Require a fresh batch after reset, preserving the global sampling phase."""
        self.frames = {}
        self.capture_step = None
        self.capture_ready_event = None

    def update(self, step: int) -> dict:
        """Return the cached batch, capturing only when a sample is due."""
        if self.frames and not self.schedule.due(step):
            return self.frames
        return self._capture(step)

    def _capture(self, step: int) -> dict:
        import torch

        from sharpa_d01.camera.cameras import get_rgb_images

        device = self.scene[self.camera_names[0]].device
        if self.measure and str(device).startswith("cuda"):
            torch.cuda.synchronize(device)
        started = perf_counter()
        for name in self.camera_names:
            renderer = getattr(self.scene[name], "_renderer", None)
            set_step = getattr(renderer, "set_capture_step", None)
            if set_step is not None:
                set_step(step)
        images = get_rgb_images(self.scene, self.camera_names)
        capture_steps = set()
        for name in self.camera_names:
            camera = self.scene[name]
            renderer = getattr(camera, "_renderer", None)
            if getattr(renderer, "uses_delayed_capture", False):
                capture = camera.data.info["rgb"].get("capture", {})
                source_step = capture.get("arena_sim_step")
                assert type(source_step) is int and source_step <= step, "Missing source step for delayed RGB"
            else:
                source_step = step
            capture_steps.add(source_step)
        assert len(capture_steps) == 1, "Camera batch contains different source steps"
        source_step = capture_steps.pop()
        self.schedule.mark(step)
        # Native pipeline priming can return the first image twice. Keep its
        # existing owned snapshot and identity instead of publishing a duplicate.
        if self.frames and source_step == self.capture_step:
            return self.frames
        assert self.capture_step is None or source_step > self.capture_step, "Camera source step moved backwards"
        frames = {}
        for name, rgb in zip(self.camera_names, images):
            # Own each published frame: renderer buffers may be reused at the next capture.
            frames[name] = rgb.cpu() if self.output_device == "cpu" and rgb.is_cuda else rgb.clone()
        self.capture_count += 1
        sample = frames[self.camera_names[0]]
        frames["frame_id"] = torch.full(
            (sample.shape[0], 1), self.capture_count, dtype=torch.int64, device=sample.device
        )
        frames["timestamp"] = torch.full(
            (sample.shape[0], 1), source_step * self.schedule.step_dt, dtype=torch.float64, device=sample.device
        )
        if self.measure:
            if str(device).startswith("cuda"):
                torch.cuda.synchronize(device)
            self.capture_seconds.append(perf_counter() - started)
        if sample.is_cuda:
            self.capture_ready_event = torch.cuda.Event()
            self.capture_ready_event.record(torch.cuda.current_stream(sample.device))
        else:
            self.capture_ready_event = None
        self.frames = frames
        self.capture_step = source_step
        return frames


def camera_observation(env, name: str, fps: float, output_device: str, camera_names=CAMERA_NAMES):
    """Return one cached camera observation after advancing the shared simulation-time schedule."""
    stream = getattr(env, "d01_camera_stream", None)
    if stream is None:
        stream = CameraStream(env.scene, fps, env.step_dt, output_device, camera_names)
        env.d01_camera_stream = stream
    return stream.update(env.common_step_counter)[name]


def make_camera_observation_cfg(fps: float, output_device: str, camera_names=CAMERA_NAMES):
    """Build separate RGB and metadata terms without flattening or concatenating images."""
    from isaaclab.managers import ObservationGroupCfg, ObservationTermCfg

    from isaaclab_arena.utils.configclass import make_configclass

    fields = []
    for name in (*camera_names, "frame_id", "timestamp"):
        term = ObservationTermCfg(
            func=camera_observation,
            params={"name": name, "fps": fps, "output_device": output_device, "camera_names": tuple(camera_names)},
        )
        fields.append((name, ObservationTermCfg, term))
    group = make_configclass("D01CameraObservations", fields, bases=(ObservationGroupCfg,))()
    group.concatenate_terms = False
    group.enable_corruption = False
    return group
