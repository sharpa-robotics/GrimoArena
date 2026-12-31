# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Display one camera's pixels without building or updating a local 3D scene."""

import time


def _create_image_window(device, width, height):
    """Create a GL texture window and its image uploader on the camera's device."""
    import warp as wp
    from newton._src.viewer.gl.opengl import RendererGL
    from newton._src.viewer.image_logger import ImageLogger

    device = wp.get_device(str(device))
    renderer = RendererGL(
        title="D01 — Left eye", screen_width=width, screen_height=height, vsync=False, device=device, headless=False
    )
    try:
        images = ImageLogger(device)
    except BaseException:
        renderer.close()
        raise
    return renderer, images


class MonoPreviewWindow:
    """Pump window events each step and display only new, ready camera frames at a bounded rate."""

    camera_name = "head_camera_left"
    """Scene sensor whose first environment is displayed."""

    camera_controls = False
    """This window has no interactive 3D camera; mouse buttons never take chassis keys."""

    _paced = False

    def __init__(self, camera, width: int, height: int, fps: float):
        self.camera = camera
        self._period = 1.0 / fps
        self._next_frame = 0.0
        self._last_capture = None
        self._close_requested = False
        self._closed = False
        self.renderer, self._images = _create_image_window(camera.device, width, height)
        # Defer GL destruction until the owner closes the uploader and its CUDA registrations.
        self.renderer.window.push_handlers(on_close=self.on_close)

    def on_close(self):
        from pyglet.event import EVENT_HANDLED

        self._close_requested = True
        return EVENT_HANDLED

    def is_running(self):
        return not self._closed and not self._close_requested and not self.renderer.has_exit()

    def _upload_image(self, pixels):
        import warp as wp

        self._images.log(self.camera_name, wp.from_torch(pixels), fullscreen=True)

    def _new_pixels(self):
        """Return the first environment's cached frame once it is new and ready, else None."""
        stream = getattr(self.camera, "_d01_camera_stream", None)
        if stream is None:
            return None
        capture = (stream, stream.capture_count)
        pixels = stream.frames.get(self.camera_name)
        ready = stream.capture_ready_event
        if pixels is None or capture == self._last_capture or (ready is not None and not ready.query()):
            return None
        self._last_capture = capture
        return pixels[:1]

    def step(self):
        """Poll input before the frame deadline; never wait for an unfinished camera capture."""
        if not self.is_running():
            return
        self.renderer.update()
        if not self.is_running():
            return
        now = time.monotonic()
        if self._paced:
            # A paced 30 Hz control loop can arrive slightly early. Keep the original frame
            # cadence across jitter, but discard missed frames after a stall.
            if now + min(0.003, self._period / 10) < self._next_frame:
                return
            if now - self._next_frame >= self._period:
                self._next_frame = now
            self._next_frame += self._period
        else:
            if now < self._next_frame:
                return
            self._next_frame = now + self._period
        pixels = self._new_pixels()
        if pixels is not None:
            self._upload_image(pixels)
        texture = self._images.get_texture(self.camera_name, fullscreen=True)
        if texture is None:
            self.renderer.render_texture(None)
        else:
            self.renderer.render_texture(*texture)
        self._draw_overlay()
        self.renderer.present()

    def _draw_overlay(self):
        """Draw on top of the image before it is presented; the plain image window draws nothing."""

    def close(self):
        """Release image buffers while the GL context still exists, then destroy the window."""
        if self._closed:
            return
        self._closed = True
        try:
            self.renderer.window.switch_to()
            self._images.clear()
        finally:
            self.renderer.close()


def make_mono_viewer_cfg(width: int, height: int, fps: float, window_class=None, **window_kwargs):
    """Return a continuously updated GL image visualizer without a cloned viewer scene.

    Args:
        width: Window width in pixels.
        height: Window height in pixels.
        fps: Maximum wall-clock refresh rate.
        window_class: Window type whose ``camera_name`` selects the displayed sensor; defaults to the left eye.
        **window_kwargs: Extra keyword arguments for the window constructor.

    Returns:
        Visualizer configuration for the single-camera window.
    """
    from isaaclab.utils import configclass
    from isaaclab.visualizers.base_visualizer import BaseVisualizer
    from isaaclab.visualizers.visualizer_cfg import VisualizerBackendCfg, VisualizerCfg, WindowCfg

    class D01MonoVisualizer(BaseVisualizer):
        _viewer = None

        def initialize(self, sim, *, cameras):
            super().initialize(sim, cameras=[])
            scene_data_provider = sim.get_scene_data_provider()
            window_type = window_class or MonoPreviewWindow
            camera = scene_data_provider.get_camera_sensors()[window_type.camera_name]
            self._viewer = window_type(camera, *self.cfg.window.size, self.cfg.window.fps, **window_kwargs)
            self._is_initialized = True

        def step(self, dt):
            if self._viewer is not None:
                self._viewer.step()

        def is_running(self):
            return self._is_initialized and not self._is_closed and self._viewer.is_running()

        def consume_reset_request(self):
            requested = super().consume_reset_request()
            if getattr(self._viewer, "reset_requested", False):
                self._viewer.reset_requested = False
                requested = True
            return requested

        def close(self):
            try:
                if self._viewer is not None:
                    self._viewer.close()
            finally:
                self._viewer = None
                super().close()

    @configclass
    class D01MonoBackendCfg(VisualizerBackendCfg):
        visualizer_type: str = "newton_gl"
        enable_picking: bool = False
        """Read by Isaac Lab for Newton GL viewers; this window registers its own picking."""

    return VisualizerCfg(
        backend=D01MonoBackendCfg(class_type=D01MonoVisualizer),
        window=WindowCfg(size=(width, height), fps=fps),
    )
