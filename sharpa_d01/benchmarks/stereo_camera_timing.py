# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Scoped stereo-camera instrumentation and frame-aligned latency statistics."""

from __future__ import annotations

import time
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from functools import wraps
from unittest.mock import patch

from isaaclab_arena.utils.timer import TimerStats

CAPTURE_COMPONENTS = (
    "camera_prepare_ms",
    "scene_sync_ms",
    "render_step_ms",
    "render_output_wait_ms",
    "output_mapping_ms",
    "rgb_extract_ms",
    "snapshot_publish_ms",
    "capture_other_ms",
)
PHYSICS_COMPONENTS = (
    "physics_step_ms",
    "scene_write_ms",
    "scene_update_ms",
    "env_other_ms",
    "capture_amortized_ms",
)


def timing_stats(values) -> dict:
    """Summarize finite-run samples with Arena's TimerStats, retaining every percentile sample.

    Args:
        values: Elapsed milliseconds from one measurement boundary.
    Returns:
        Count, mean, minimum, maximum and order-statistic percentiles, or nulls when empty.
    """
    values = list(values)
    stats = TimerStats(percentile_approximation_reservoir_size=max(1, len(values)))
    for value in values:
        stats.update(value)
    result = {"count": stats.count, "mean_ms": stats.mean_ms if values else None}
    result.update(min_ms=stats.min_ms if values else None, max_ms=stats.max_ms if values else None)
    for percentile in (50, 95, 99):
        result[f"p{percentile}_ms"] = stats.percentile(percentile)
    return result


@contextmanager
def head_stereo_configuration(width: int, height: int):
    """Select two head sensors and override their output size for this process only."""
    from sharpa_d01.camera import camera_stream, cameras

    initialize = cameras.HeadCamera.__init__

    def initialize_head(self, config=None):
        initialize(self, config)
        self.config = deepcopy(self.config)
        self.config["image_size"] = [width, height]

    def empty_wrist_scene(self, renderer_cfg=None):
        from isaaclab_arena.utils.configclass import make_configclass

        return make_configclass("StereoLatencyEmptyWristCfg", [])()

    with (
        patch.object(camera_stream, "CAMERA_NAMES", cameras.HeadCamera.camera_names),
        patch.object(cameras.HeadCamera, "__init__", initialize_head),
        patch.object(cameras.WristCamera, "make_scene_cfg", empty_wrist_scene),
    ):
        yield cameras.HeadCamera.camera_names


class _Mapping:
    def __init__(self, mapping, trace):
        self.mapping, self.trace = mapping, trace

    def __getattr__(self, name):
        return getattr(self.mapping, name)

    def __dlpack__(self, *args, **kwargs):
        return self.mapping.__dlpack__(*args, **kwargs)

    def __dlpack_device__(self):
        return self.mapping.__dlpack_device__()

    def wait(self):
        return self.trace.wrap(self.mapping.wait, "render_output_wait_ms")()


class _RenderVar:
    def __init__(self, render_var, trace):
        self.render_var, self.trace = render_var, trace

    def __getattr__(self, name):
        return getattr(self.render_var, name)

    def map(self, *args, **kwargs):
        return _Mapping(self.render_var.map(*args, **kwargs), self.trace)


class _Renderer:
    def __init__(self, renderer, trace):
        self.renderer, self.trace = renderer, trace

    def __getattr__(self, name):
        return getattr(self.renderer, name)

    def step(self, *args, **kwargs):
        return self.trace.wrap(self.renderer.step, "render_step_ms")(*args, **kwargs)


class StereoCameraTiming:
    """Collect wall-clock boundaries and GPU snapshot events without baseline device fences."""

    def __init__(self):
        self.phase = None
        self.drain_gpu = False
        self.captures = {}
        self.controls = []
        self.capture = None
        self.control = None
        self._snapshot_events = []

    def wrap(self, function, name, *, control=False):
        """Time a call against the active capture or control-step row, if any."""

        @wraps(function)
        def call(*args, **kwargs):
            row = self.control if control else self.capture
            if row is None:
                return function(*args, **kwargs)
            started = time.perf_counter()
            try:
                return function(*args, **kwargs)
            finally:
                row[name] = row.get(name, 0.0) + (time.perf_counter() - started) * 1000

        return call

    @contextmanager
    def install(self, env):
        """Instrument existing camera and physics methods until this context exits."""
        import torch

        from isaaclab.renderers.render_context import RenderContext
        from isaaclab.sensors.camera.camera import Camera
        from isaaclab_ov.renderers.ovrtx_renderer import OVRTXRenderer

        from sharpa_d01.camera import camera_stream, cameras

        base = env.unwrapped
        update = camera_stream.CameraStream.update
        get_rgb = cameras.get_rgb_images
        map_output = OVRTXRenderer._map_render_var_to_dlpack

        def update_capture(stream, step):
            if self.phase is None or (stream.frames and not stream.schedule.due(step)):
                return update(stream, step)
            drain_ms = 0.0
            if self.drain_gpu:
                started = time.perf_counter()
                torch.cuda.synchronize(base.device)
                drain_ms = (time.perf_counter() - started) * 1000
            row = dict(
                episode_id=base.get_episode_index(0) + 1,
                sim_step=step,
                phase=self.phase,
                capture_started_s=time.perf_counter(),
                prior_gpu_wait_ms=drain_ms,
            )
            self.capture = row
            self.captures[row["episode_id"], step] = row
            try:
                frames = update(stream, step)
                end = torch.cuda.Event(enable_timing=True)
                end.record(torch.cuda.current_stream(base.device))
                self._snapshot_events.append((row, row.pop("_snapshot_start"), end))
            finally:
                row["published_s"] = time.perf_counter()
                self.capture = None
            row["capture_publish_ms"] = (row["published_s"] - row["capture_started_s"]) * 1000
            row["snapshot_publish_ms"] = row["capture_publish_ms"] - row.pop("_get_rgb_ms")
            measured = sum(row.get(key, 0.0) for key in CAPTURE_COMPONENTS if key != "capture_other_ms")
            row["capture_other_ms"] = row["capture_publish_ms"] - measured
            assert row["capture_other_ms"] >= -1e-6, "Overlapping camera timing boundaries"
            if self.control is not None:
                self.control["capture_amortized_ms"] = row["capture_publish_ms"]
                self.control["prior_gpu_wait_ms"] = drain_ms
            return frames

        def get_images(*args, **kwargs):
            started = time.perf_counter()
            images = get_rgb(*args, **kwargs)
            if self.capture is not None:
                event = torch.cuda.Event(enable_timing=True)
                event.record(torch.cuda.current_stream(base.device))
                self.capture["_snapshot_start"] = event
                self.capture["_get_rgb_ms"] = (time.perf_counter() - started) * 1000
            return images

        @contextmanager
        def map_images(renderer, render_var):
            row = self.capture
            if row is None:
                with map_output(renderer, render_var) as pixels:
                    yield pixels
                return
            wait_before = row.get("render_output_wait_ms", 0.0)
            started = time.perf_counter()
            with map_output(renderer, _RenderVar(render_var, self)) as pixels:
                entered = time.perf_counter()
                try:
                    yield pixels
                finally:
                    leaving = time.perf_counter()
            elapsed_ms = (entered - started + time.perf_counter() - leaving) * 1000
            wait_ms = row.get("render_output_wait_ms", 0.0) - wait_before
            row["output_mapping_ms"] = row.get("output_mapping_ms", 0.0) + elapsed_ms - wait_ms

        with ExitStack() as patches:
            for target, attribute, replacement in (
                (camera_stream.CameraStream, "update", update_capture),
                (cameras, "get_rgb_images", get_images),
                (Camera, "_prepare_camera", self.wrap(Camera._prepare_camera, "camera_prepare_ms")),
                (RenderContext, "update_scene_state", self.wrap(RenderContext.update_scene_state, "scene_sync_ms")),
                (OVRTXRenderer, "_map_render_var_to_dlpack", map_images),
                (OVRTXRenderer, "_extract_rgba_tiles", self.wrap(OVRTXRenderer._extract_rgba_tiles, "rgb_extract_ms")),
                (base.sim, "step", self.wrap(base.sim.step, "physics_step_ms", control=True)),
                (
                    base.scene,
                    "write_data_to_sim",
                    self.wrap(base.scene.write_data_to_sim, "scene_write_ms", control=True),
                ),
                (base.scene, "update", self.wrap(base.scene.update, "scene_update_ms", control=True)),
            ):
                patches.enter_context(patch.object(target, attribute, replacement))
            backends = {}
            for name in cameras.HeadCamera.camera_names:
                backend = base.scene[name]._renderer.backend
                backends[id(backend)] = backend
            for backend in backends.values():
                patches.enter_context(patch.object(backend, "renderer", _Renderer(backend.renderer, self)))
            yield self

    def finish_gpu_events(self):
        """Read snapshot event intervals after the caller has synchronized outside timing."""
        for row, started, ended in self._snapshot_events:
            row["snapshot_gpu_ms"] = started.elapsed_time(ended)
        self._snapshot_events.clear()

    def summarize(self, started_s: float, ended_s: float) -> dict:
        """Summarize baseline frames encoded inside the measurement window and separate GPU-drain diagnostics."""
        captures = []
        for row in self.captures.values():
            if (
                row["phase"] == "baseline"
                and row["capture_started_s"] >= started_s
                and row.get("encoded_s", float("inf")) <= ended_s
            ):
                row["publish_encode_wait_ms"] = (row["encode_started_s"] - row["published_s"]) * 1000
                row["gpu_pack_encode_ms"] = (row["encoded_s"] - row["encode_started_s"]) * 1000
                row["capture_to_encode_ms"] = (row["encoded_s"] - row["capture_started_s"]) * 1000
                captures.append(row)
        assert captures, "No matching frame was encoded inside the measurement window; increase --steps"
        metrics = (
            *CAPTURE_COMPONENTS,
            "capture_publish_ms",
            "snapshot_gpu_ms",
            "publish_encode_wait_ms",
            "gpu_pack_encode_ms",
            "capture_to_encode_ms",
        )
        controls = [row for row in self.controls if row["phase"] == "baseline"]
        diagnostics = [row for row in self.captures.values() if row["phase"] == "gpu_wait_diagnostic"]
        return {
            "metrics": {key: timing_stats(row.get(key, 0.0) for row in captures) for key in metrics},
            "control_metrics": {
                key: timing_stats(row.get(key, 0.0) for row in controls) for key in (*PHYSICS_COMPONENTS, "env_step_ms")
            },
            "wait_diagnostic": {
                key: timing_stats(row.get(key, 0.0) for row in diagnostics)
                for key in ("prior_gpu_wait_ms", "render_output_wait_ms", "capture_publish_ms")
            },
            "capture_samples": list(self.captures.values()),
            "control_samples": self.controls,
        }
