# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Show a third-person OVRTX camera in a window with orbit controls and Newton body dragging."""

import json
import math
import numpy as np
import os
import webbrowser
from copy import deepcopy
from pathlib import Path
from scipy.spatial.transform import Rotation
from threading import Thread
from urllib.request import Request, urlopen

from sharpa_d01.config import PHYSICS_SOLVERS
from sharpa_d01.preview.collider_wireframe import (
    GROUP_COLORS,
    ColliderEdges,
    ColliderGroup,
    WireframeRenderer,
    clip_positions,
)
from sharpa_d01.preview.mono_preview import MonoPreviewWindow, make_mono_viewer_cfg
from sharpa_d01.preview.task_overlay import PREVIEW_REVISION_ENV, WEB_PANEL_URL_ENV, draw_task_overlay

THIRD_PERSON_CAMERA_NAME = "third_person_camera"
HORIZONTAL_FOV_DEG = 70.0
FOCAL_LENGTH = 24.0
GRAVITY_MPS2 = 9.81
PERFORMANCE_EXPOSURE = 1.45
"""Preview camera exposure multiplier in Performance mode, relative to Full.

Performance traces two light bounces instead of three, which leaves the image about a quarter darker on Grimo tasks;
this factor matches the average brightness of Full there.
"""


def _preview_render_settings(quality):
    """Leave all OVRTX image settings at their original defaults in Full mode."""
    if quality == "performance":
        return {
            "omni:rtx:rtpt:maxBounces": ("UInt", 2),
            "omni:rtx:post:dlss:execMode": ("Token", "performance"),
            "omni:rtx:rtpt:usePathSplitting": ("Bool", False),
        }
    return {}


def _set_camera_exposure(renderer, camera_paths, quality):
    """Set the exposure multiplier of the OVRTX cameras so that Performance matches the brightness of Full."""
    exposure = PERFORMANCE_EXPOSURE if quality == "performance" else 1.0
    renderer.backend.renderer.write_attribute(
        prim_paths=list(camera_paths),
        attribute_name="exposure:responsivity",
        tensor=np.full(len(camera_paths), exposure, np.float32),
    )


def _switch_camera_quality(camera, quality):
    """Replace just the preview render product, reusing the USD camera, scene, poses and pixel buffers."""
    from isaaclab.renderers import CameraRenderSpec

    renderer, old = camera._renderer, camera._render_data
    cfg = camera.cfg.replace(render_settings=_preview_render_settings(quality))
    spec = CameraRenderSpec(cfg, str(camera.device), old.num_envs, tuple(old.camera_paths), old.num_envs)
    # Retire any delayed image before changing the submission mode. The preview owns this renderer.
    renderer.reset(old)
    previous_cfg = renderer.cfg
    renderer.cfg = previous_cfg.replace(async_rendering=quality == "performance")
    new = None
    try:
        new = renderer.create_render_data(spec)
        renderer.set_outputs(new, camera._data.output)
    except Exception:
        renderer.cfg = previous_cfg
        if new is not None:
            renderer.cleanup(new)
        raise
    camera._render_data = new
    camera.cfg.render_settings = cfg.render_settings
    renderer.cleanup(old)
    _set_camera_exposure(renderer, spec.camera_prim_paths, quality)


def pick_force_n(t_W_point, t_W_target, q_W_B, inertia_B, effective_mass, stiffness, max_acceleration_g):
    """Return the spring-only pull and its cap in newtons, using the inertia at the picked point."""
    limit = max_acceleration_g * GRAVITY_MPS2 * effective_mass
    displacement_B = Rotation.from_quat(q_W_B).inv().apply(np.subtract(t_W_target, t_W_point))
    spring = stiffness * float(np.linalg.norm(inertia_B @ displacement_B))
    return min(spring, limit), limit


def attach_third_person_preview(env_cfg, render, viewer, camera_renderer_cfg=None):
    """Add a third-person OVRTX camera to the scene and show it in an interactive preview window.

    Args:
        env_cfg: Environment configuration that receives the camera sensor and the visualizer.
        render: Render configuration with the window size, refresh rate and optional eye and look-at override.
        viewer: Scene viewer configuration whose eye and look-at point (environment coordinates, meters) are the
            default view.
        camera_renderer_cfg: Robot-camera renderer configuration, so both images match; defaults to OVRTX.
    """
    import isaaclab.sim as sim_utils
    from isaaclab.sensors import CameraCfg
    from isaaclab_ov.renderers import OVRTXRendererCfg

    if render.preview_eye is not None:
        t_E_eye, t_E_lookat = tuple(render.preview_eye), tuple(render.preview_lookat)
    else:
        t_E_eye, t_E_lookat = tuple(viewer.eye), tuple(viewer.lookat)
    aperture = 2.0 * FOCAL_LENGTH * math.tan(math.radians(HORIZONTAL_FOV_DEG) / 2.0)
    if camera_renderer_cfg is None:
        # Reserve asynchronous write buffers at startup even if the first profile is synchronous.
        renderer_cfg = OVRTXRendererCfg(log_level="warn", async_rendering=render.preview_quality is not None)
    else:
        renderer_cfg = deepcopy(camera_renderer_cfg)
    # The window aims the camera at the look-at point before its first frame, so it spawns unrotated at the eye.
    camera_cfg = CameraCfg(
        prim_path=f"{{ENV_REGEX_NS}}/{THIRD_PERSON_CAMERA_NAME}",
        width=render.width,
        height=render.height,
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=FOCAL_LENGTH,
            horizontal_aperture=aperture,
            vertical_aperture=aperture * render.height / render.width,
            clipping_range=(0.03, 50.0),
        ),
        offset=CameraCfg.OffsetCfg(pos=t_E_eye),
        renderer_cfg=renderer_cfg,
        render_settings=_preview_render_settings(render.preview_quality),
    )
    setattr(env_cfg.scene, THIRD_PERSON_CAMERA_NAME, camera_cfg)
    # The preview window triggers this sensor; it must not render on every simulation step.
    env_cfg.scene.lazy_sensor_update = True
    env_cfg.sim.visualizer_cfgs = [
        make_mono_viewer_cfg(
            render.width,
            render.height,
            render.preview_fps,
            ThirdPersonPreviewWindow,
            eye=t_E_eye,
            lookat=t_E_lookat,
            paced=render.realtime_preview,
            quality=render.preview_quality,
        )
    ]


class ThirdPersonPreviewWindow(MonoPreviewWindow):
    """Render the third-person sensor at the window's refresh rate and move it with the mouse.

    Left drag orbits around the look-at point, right or middle drag pans, the wheel zooms and ``R`` restores
    the configured view. As in MuJoCo, Ctrl + right drag pulls the body under the cursor with a spring force
    while the simulation runs, and Backspace resets every environment through the environment's normal reset at
    the end of the current control step. Only the first environment's camera moves. While a body is dragged,
    a line from the picked point to the cursor target is drawn over the image with the pull in newtons, shaded
    from green to red as it approaches Newton's limit. ``C`` steps through collision shapes drawn as a wireframe:
    none, objects (orange) with fixed scenery (blue), and these with the robot (green). In Task Preview,
    ``H`` toggles the overlay and ``Q`` switches between Full and Performance rendering.
    """

    camera_name = THIRD_PERSON_CAMERA_NAME

    reset_requested = False
    """Set by Backspace; the visualizer hands it to the environment and clears it."""

    ORBIT_RAD_PER_PIXEL = 0.005
    PAN_PER_PIXEL = 0.0015
    """Pan distance per pixel, as a fraction of the eye-to-look-at distance."""
    ZOOM_PER_WHEEL_STEP = 0.9
    MIN_DISTANCE_M = 0.2
    MAX_DISTANCE_M = 30.0
    MAX_PITCH_RAD = 1.5
    COLLIDER_VIEWS = (
        (),
        (ColliderGroup.DYNAMIC, ColliderGroup.STATIC),
        (ColliderGroup.DYNAMIC, ColliderGroup.STATIC, ColliderGroup.ROBOT),
    )
    """Collider groups drawn after each press of ``C``."""

    def __init__(self, camera, width: int, height: int, fps: float, eye, lookat, paced=False, quality=None):
        super().__init__(camera, width, height, fps)
        self._paced = paced
        self._quality = quality
        if quality == "full":
            camera._renderer.reset(camera._render_data)
            camera._renderer.cfg = camera._renderer.cfg.replace(async_rendering=False)
        elif quality == "performance":
            _set_camera_exposure(camera._renderer, camera._render_data.camera_paths, quality)
        self.renderer.window.set_caption("D01 — Third person (OVRTX)")
        self._home = (eye, lookat)
        self._t_W_E = None
        """Environment origin in the world frame, read from the sensor before its first frame."""
        self._set_view(eye, lookat)
        self._collider_view = 0
        self._show_task = True
        self._web_url = os.environ.get(WEB_PANEL_URL_ENV)
        self._preview_revision = int(os.environ.get(PREVIEW_REVISION_ENV, "0"))
        self._restarting_physics = False
        self._physics_error = None
        self._overlay_buttons = {}
        self._pressed_button = None
        self._collider_edges = self._wireframe = None
        self._picking = self._create_picking()
        self._overlay = self._create_force_overlay()
        self.renderer.window.push_handlers(
            on_mouse_press=self._on_mouse_press,
            on_mouse_release=self._on_mouse_release,
            on_mouse_drag=self._on_mouse_drag,
            on_mouse_scroll=self._on_mouse_scroll,
            on_key_press=self._on_key_press,
        )

    def _create_picking(self):
        """Return Newton picking registered as a solver force callback, or None if the solver ignores body forces."""
        from isaaclab.sim import SimulationContext
        from newton.viewer import Picking

        manager = SimulationContext.instance().backend_manager
        self._backend = manager.backend
        if self._backend is None or not self._backend.solver_ops.applies_body_forces():
            return None
        picking = Picking(self._backend.model)
        # Registered before the first step so the force kernel is part of the captured solver graph; it is a
        # no-op launch while nothing is picked.
        manager.register_state_force_callback(picking.apply_force)
        return picking

    def _create_force_overlay(self):
        """Return an ImGui context for drawing the pull line, with window layout saving disabled."""
        from newton._src.viewer.gl.gui import UI

        ui = UI(self.renderer.window)
        if not ui.is_available:
            return None
        ui.io.set_ini_filename(None)
        # The default ImGui bitmap font has no CJK glyphs for custom task instructions.
        font = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
        if font.is_file():
            ui.io.fonts.add_font_from_file_ttf(str(font), 17)
        return ui

    def _draw_overlay(self):
        if self._t_W_E is not None and self._backend is not None and self.COLLIDER_VIEWS[self._collider_view]:
            self._draw_colliders()
        if self._overlay is None:
            return
        self._overlay.begin_frame()
        panel = getattr(self.camera, "d01_joint_panel", None)
        report = panel.preview if panel and self._show_task else None
        self._overlay_buttons = {}
        if report:
            self._overlay_buttons = draw_task_overlay(
                self._overlay.imgui,
                report,
                self._picking is not None,
                self._web_url,
                self._quality,
                panel.physics_solver if self._web_url and self._preview_revision else None,
                "Restarting..." if self._restarting_physics else self._physics_error,
            )
        if self._picking is not None and self._picking.is_picking():
            self._draw_pull()
        self._overlay.end_frame()
        self._overlay.render()

    def _draw_colliders(self):
        """Draw the collision shapes at their current poses; their edges are read on first use."""
        if self._collider_edges is None:
            self._collider_edges = ColliderEdges(self._backend.model)
            self._wireframe = WireframeRenderer()
        body_q = self._backend.state_0.body_q.numpy()
        segments_W, groups = self._collider_edges.segments_W(body_q, self.COLLIDER_VIEWS[self._collider_view])
        tan_x = math.tan(math.radians(HORIZONTAL_FOV_DEG) / 2.0)
        tan_y = tan_x * self.camera.cfg.height / self.camera.cfg.width
        # Environment and world frames differ only by the environment origin.
        t_W_eye, axes_W = self._t_E_eye() + self._t_W_E, self._camera_axes_E()
        positions = clip_positions(segments_W.reshape(-1, 3), t_W_eye, axes_W, tan_x, tan_y)
        colors = np.array([GROUP_COLORS[group] for group in ColliderGroup])[np.repeat(groups, 2)]
        self._wireframe.draw(positions, colors, self.renderer.window.get_framebuffer_size())

    def _draw_pull(self):
        """Draw the line from the picked point to the cursor target, labelled with the pull."""

        imgui = self._overlay.imgui
        picking = self._picking
        t_W_point, t_W_target = picking.pick_point, picking.pick_target
        start, end = self._screen_point(t_W_point), self._screen_point(t_W_target)
        if start is None or end is None:
            return
        force, limit = pick_force_n(
            t_W_point,
            t_W_target,
            self._backend.state_0.body_q[self._picked_body : self._picked_body + 1].numpy()[0, 3:],
            self._pick_inertia_B,
            self._pick_mass,
            picking.pick_stiffness,
            picking.pick_max_acceleration,
        )
        ratio = min(force / limit, 1.0) if limit > 0 else 1.0
        color = imgui.IM_COL32(int(255 * ratio), int(255 * (1.0 - ratio)), 40, 255)
        draw_list = imgui.get_foreground_draw_list()
        draw_list.add_line(start, end, color, 3.0)
        draw_list.add_circle_filled(start, 5.0, color)
        draw_list.add_circle_filled(end, 5.0, imgui.IM_COL32(255, 255, 255, 255))
        draw_list.add_text((end[0] + 10.0, end[1] - 10.0), color, f"{force:.1f} N")

    def _screen_point(self, t_W):
        """Return the framebuffer pixel (x right, y down) of a world point in front of the camera, else None."""
        forward_E, right_E, up_E = self._camera_axes_E()
        offset_E = np.asarray(t_W, dtype=float) - self._t_W_E - self._t_E_eye()
        depth = float(offset_E @ forward_E)
        if depth <= 1e-6:
            return None
        tan_x = math.tan(math.radians(HORIZONTAL_FOV_DEG) / 2.0)
        tan_y = tan_x * self.camera.cfg.height / self.camera.cfg.width
        u = float(offset_E @ right_E) / (depth * tan_x)
        v = float(offset_E @ up_E) / (depth * tan_y)
        width, height = self.renderer.window.get_framebuffer_size()
        return (0.5 * (u + 1.0) * width, 0.5 * (1.0 - v) * height)

    def _set_view(self, t_E_eye, t_E_lookat):
        """Set the orbit from an eye and look-at point in environment coordinates."""
        offset_E = np.subtract(t_E_lookat, t_E_eye)
        self._distance = float(np.linalg.norm(offset_E))
        self._yaw = math.atan2(offset_E[1], offset_E[0])
        self._pitch = math.asin(np.clip(offset_E[2] / self._distance, -1.0, 1.0))
        self._t_E_lookat = np.array(t_E_lookat, dtype=float)
        self._pose_dirty = True

    def _camera_axes_E(self):
        """Return the camera's forward, right and up unit vectors in environment coordinates."""
        cos_pitch = math.cos(self._pitch)
        forward_E = np.array((cos_pitch * math.cos(self._yaw), cos_pitch * math.sin(self._yaw), math.sin(self._pitch)))
        right_E = np.array((math.sin(self._yaw), -math.cos(self._yaw), 0.0))
        return forward_E, right_E, np.cross(right_E, forward_E)

    def _t_E_eye(self):
        return self._t_E_lookat - self._distance * self._camera_axes_E()[0]

    def _ray_W(self, x, y):
        """Return the world-frame ray through window pixel (x, y) as start and unit direction, or None at first."""
        import warp as wp

        if self._t_W_E is None:
            return None
        forward_E, right_E, up_E = self._camera_axes_E()
        width, height = self.renderer.window.get_size()
        tan_x = math.tan(math.radians(HORIZONTAL_FOV_DEG) / 2.0)
        tan_y = tan_x * self.camera.cfg.height / self.camera.cfg.width
        u, v = 2.0 * x / width - 1.0, 2.0 * y / height - 1.0
        # Environment and world frames differ only by the environment origin.
        direction = forward_E + u * tan_x * right_E + v * tan_y * up_E
        t_W_eye = self._t_E_eye() + self._t_W_E
        return wp.vec3(*t_W_eye.tolist()), wp.vec3(*(direction / np.linalg.norm(direction)).tolist())

    def _overlay_button_at(self, x, y):
        """Hit-test a pyglet mouse event in the overlay's top-left coordinate system."""
        y = self.renderer.window.get_framebuffer_size()[1] - y
        for name, ((left, top), (right, bottom)) in self._overlay_buttons.items():
            if left <= x < right and top <= y < bottom:
                return name
        return None

    def _on_mouse_press(self, x, y, button, modifiers):
        from pyglet.window import key, mouse

        if button == mouse.LEFT:
            self._pressed_button = self._overlay_button_at(x, y)
            return
        if self._picking is None or button != mouse.RIGHT or not modifiers & key.MOD_CTRL:
            return
        ray = self._ray_W(x, y)
        if ray is not None:
            self._picking.pick(self._backend.state_0, *ray)
            if self._overlay is not None and self._picking.is_picking():
                # Newton computes these at pick time and keeps the inertia in the body's frame.
                self._picked_body = self._picking.pick_body
                self._pick_inertia_B = self._picking._pick_os_inertia.numpy()[0].copy()
                self._pick_mass = self._picking._pick_effective_mass.numpy()[self._picked_body]

    def _on_mouse_release(self, x, y, button, modifiers):
        from pyglet.window import mouse

        if button == mouse.LEFT and self._pressed_button:
            pressed, self._pressed_button = self._pressed_button, None
            if self._overlay_button_at(x, y) != pressed:
                return
            if pressed == "web":
                # Desktop browser discovery and launch must not stall physics or rendering.
                Thread(target=webbrowser.open_new_tab, args=(self._web_url,), daemon=True).start()
            elif pressed in PHYSICS_SOLVERS:
                panel = self.camera.d01_joint_panel
                if pressed != panel.physics_solver and not panel.requested_quality and not self._restarting_physics:
                    self._restarting_physics = True
                    Thread(target=self._restart_physics, args=(pressed,), daemon=True).start()
            else:
                self._request_quality(pressed)
            return
        if self._picking is not None and button == mouse.RIGHT and self._picking.is_picking():
            self._picking.release()

    def _on_mouse_drag(self, x, y, dx, dy, buttons, modifiers):
        from pyglet.window import mouse

        if self._picking is not None and self._picking.is_picking() and buttons & mouse.RIGHT:
            ray = self._ray_W(x, y)
            if ray is not None:
                self._picking.update(*ray)
            return
        if buttons & mouse.LEFT:
            if self._pressed_button:
                return
            self._yaw += dx * self.ORBIT_RAD_PER_PIXEL
            pitch = self._pitch + dy * self.ORBIT_RAD_PER_PIXEL
            self._pitch = float(np.clip(pitch, -self.MAX_PITCH_RAD, self.MAX_PITCH_RAD))
        elif buttons & (mouse.RIGHT | mouse.MIDDLE):
            _, right_E, up_E = self._camera_axes_E()
            self._t_E_lookat -= self.PAN_PER_PIXEL * self._distance * (dx * right_E + dy * up_E)
        else:
            return
        self._pose_dirty = True

    def _on_mouse_scroll(self, x, y, scroll_x, scroll_y):
        distance = self._distance * self.ZOOM_PER_WHEEL_STEP**scroll_y
        self._distance = float(np.clip(distance, self.MIN_DISTANCE_M, self.MAX_DISTANCE_M))
        self._pose_dirty = True

    def _on_key_press(self, symbol, modifiers):
        from pyglet.window import key

        if symbol == key.R:
            self._set_view(*self._home)
        elif symbol == key.H:
            self._show_task = not self._show_task
            self._overlay_buttons.clear()
            self._pressed_button = None
        elif symbol == key.Q and self._quality:
            self._request_quality("performance" if self._quality == "full" else "full")
        elif symbol == key.C:
            self._collider_view = (self._collider_view + 1) % len(self.COLLIDER_VIEWS)
        elif symbol == key.BACKSPACE:
            if self._picking is not None and self._picking.is_picking():
                self._picking.release()
            self.reset_requested = True

    def _restart_physics(self, solver):
        """Ask the preview supervisor to restart this revision without blocking the window thread."""
        data = json.dumps({"revision": self._preview_revision, "physics_solver": solver}).encode()
        request = Request(f"{self._web_url}/api/physics", data=data, headers={"Content-Type": "application/json"})
        try:
            with urlopen(request, timeout=30):
                self._physics_error = None
        except OSError as exc:
            self._physics_error = "Switch failed"
            print(f"D01 preview could not switch physics: {exc}", flush=True)
        finally:
            self._restarting_physics = False

    def _request_quality(self, quality):
        panel = getattr(self.camera, "d01_joint_panel", None)
        if panel is not None and not self._restarting_physics:
            panel.request_quality(quality)

    def _apply_requested_quality(self) -> str | None:
        """Change quality at a frame boundary while keeping view controls and physics live."""
        panel = getattr(self.camera, "d01_joint_panel", None)
        if self._quality is None or panel is None:
            return None
        quality = panel.requested_quality
        if quality is None:
            return None
        if quality != self._quality:
            try:
                _switch_camera_quality(self.camera, quality)
            except Exception as exc:
                print(f"D01 could not switch preview quality to {quality}: {exc}", flush=True)
                panel.finish_quality(quality, str(exc))
                return None
            self._quality = quality
            self._pose_dirty = True
            print(f"D01 preview quality={quality}", flush=True)
        return quality

    def _new_pixels(self):
        import torch

        from isaaclab.sensors import SensorBase

        requested = self._apply_requested_quality()
        if self._t_W_E is None:
            # The sensor spawns at the configured eye in its environment, so its world position gives the origin.
            self._t_W_E = self.camera.data.pos_w.torch[0].cpu().numpy() - np.asarray(self._home[0])
        if self._pose_dirty:
            device = self.camera.device
            eyes_W = torch.tensor((self._t_E_eye() + self._t_W_E)[None], dtype=torch.float32, device=device)
            targets_W = torch.tensor((self._t_E_lookat + self._t_W_E)[None], dtype=torch.float32, device=device)
            self.camera.set_world_poses_from_view(eyes_W, targets_W, env_ids=[0])
            # Sensors re-render only after simulation time advances; a moved view must render even while paused.
            self.camera._data_dirty = True
            self._pose_dirty = False
        # The sensor is not part of any observation stream; render it here so it costs only preview frames.
        SensorBase._process_batch([self.camera])
        if requested is not None:
            self.camera.d01_joint_panel.finish_quality(requested)
        return self.camera.data.output["rgb"].torch[:1]

    def close(self):
        if self._overlay is not None and not self._closed:
            self.renderer.window.switch_to()
            self._overlay.shutdown()
            self._overlay = None
        super().close()
