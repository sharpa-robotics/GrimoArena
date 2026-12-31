# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Check the third-person preview's view controls and picking rays without a simulator."""

import json
import math
import numpy as np
import unittest
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pyglet

from sharpa_d01.preview.task_overlay import draw_task_overlay
from sharpa_d01.preview.third_person_preview import (
    HORIZONTAL_FOV_DEG,
    PERFORMANCE_EXPOSURE,
    ThirdPersonPreviewWindow,
    _preview_render_settings,
    _switch_camera_quality,
    pick_force_n,
)

# The tests only need pyglet's key and mouse constants; without a shadow window they import on headless machines.
pyglet.options.shadow_window = False

EYE_E = (-1.0, 0.0, 1.0)
LOOKAT_E = (0.0, 0.0, 0.5)
T_W_E = np.array((10.0, 2.0, 0.0))


class ThirdPersonWindowTests(unittest.TestCase):
    def setUp(self):
        renderer = Mock()
        renderer.window.get_size.return_value = (640, 480)
        renderer.window.get_framebuffer_size.return_value = (640, 480)
        camera = SimpleNamespace(device="cpu", cfg=SimpleNamespace(width=640, height=480))
        with (
            patch("sharpa_d01.preview.mono_preview._create_image_window", return_value=(renderer, Mock())),
            patch.object(ThirdPersonPreviewWindow, "_create_picking", return_value=None),
            patch.object(ThirdPersonPreviewWindow, "_create_force_overlay", return_value=None),
        ):
            self.window = ThirdPersonPreviewWindow(camera, 640, 480, 15, eye=EYE_E, lookat=LOOKAT_E)
        self.window._t_W_E = T_W_E

    def test_rays_start_at_the_eye_and_span_the_field_of_view(self):
        np.testing.assert_allclose(self.window._t_E_eye(), EYE_E, atol=1e-12)
        start, direction = self.window._ray_W(320, 240)
        forward_E = np.subtract(LOOKAT_E, EYE_E) / np.linalg.norm(np.subtract(LOOKAT_E, EYE_E))
        np.testing.assert_allclose(start, np.add(EYE_E, T_W_E), atol=1e-6)
        np.testing.assert_allclose(direction, forward_E, atol=1e-6)
        _, edge = self.window._ray_W(640, 240)
        angle = math.degrees(math.acos(np.dot(edge, forward_E)))
        self.assertAlmostEqual(angle, HORIZONTAL_FOV_DEG / 2.0, places=4)
        # Looking along +X, the right image edge is toward -Y.
        self.assertLess(edge[1], 0.0)

    def test_points_on_a_picking_ray_project_back_to_its_pixel(self):
        start, direction = self.window._ray_W(500, 100)
        t_W = np.array(start) + 2.5 * np.array(direction)
        # Rays take pixels with y up; the overlay draws with y down.
        np.testing.assert_allclose(self.window._screen_point(t_W), (500, 480 - 100), atol=1e-3)
        self.assertIsNone(self.window._screen_point(np.array(start) - np.array(direction)))

    def test_pick_force_is_the_spring_pull_capped_at_the_acceleration_limit(self):
        # A quarter turn around Z maps the world X pull to the body's Y inertia.
        q_W_B = (0, 0, math.sqrt(0.5), math.sqrt(0.5))
        inertia_B = np.diag([1.0, 2.0, 3.0])
        force, limit = pick_force_n((0, 0, 0), (0.1, 0, 0), q_W_B, inertia_B, 3.0, 50.0, 5.0)
        self.assertAlmostEqual(force, 2.0 * 50.0 * 0.1)
        self.assertAlmostEqual(limit, 5.0 * 9.81 * 3.0)
        force, limit = pick_force_n((0, 0, 0), (2.0, 0, 0), q_W_B, inertia_B, 3.0, 50.0, 5.0)
        self.assertEqual(force, limit)

    def test_orbit_zoom_and_keys_change_only_the_view_state(self):
        from pyglet.window import key, mouse

        self.window._on_mouse_drag(0, 0, 100, 50, mouse.LEFT, 0)
        self.window._on_mouse_scroll(0, 0, 0, 100)
        self.assertAlmostEqual(self.window._distance, ThirdPersonPreviewWindow.MIN_DISTANCE_M)
        np.testing.assert_allclose(self.window._t_E_lookat, LOOKAT_E)
        self.window._on_key_press(key.R, 0)
        np.testing.assert_allclose(self.window._t_E_eye(), EYE_E, atol=1e-12)
        self.assertFalse(self.window.reset_requested)
        self.window._on_key_press(key.BACKSPACE, 0)
        self.assertTrue(self.window.reset_requested)

    def test_preview_keys_only_control_generic_view_functions(self):
        from pyglet.window import key

        panel = Mock()
        self.window.camera.d01_joint_panel = panel
        for symbol in (key.F, key.P, key.T):
            self.window._on_key_press(symbol, 0)
        np.testing.assert_allclose(self.window._t_E_lookat, LOOKAT_E)
        self.assertEqual(panel.mock_calls, [])
        self.window._on_key_press(key.H, 0)
        self.assertFalse(self.window._show_task)
        for mode in (1, 2, 0):
            self.window._on_key_press(key.C, 0)
            self.assertEqual(self.window._collider_view, mode)

    def test_overlay_shows_controls_before_instruction_rules_and_ranges(self):
        imgui = Mock()
        imgui.calc_text_size.return_value = SimpleNamespace(x=60, y=15)
        report = {
            "id": "Test",
            "sim_hz": 19.78,
            "instruction": "Open the door",
            "status": "running",
            "stages": {"success": {"status": "active", "consecutive_steps": 2, "required_steps": 3}},
            "stage_labels": {"success": {"label": "Final condition", "rule": "0.1 s"}},
            "randomized": True,
            "seed": 42,
            "placement_mode": "uniform",
            "placement": {"door": {"offset_x_m": [-0.02, 0.02]}},
        }
        self.assertEqual(draw_task_overlay(imgui, report, True), {})
        calls = imgui.get_foreground_draw_list().add_text.call_args_list
        text = [call.args[-1] for call in calls]
        headings = ["CONTROLS", "TASK INSTRUCTION", "SUCCESS CRITERIA", "RANDOMIZATION"]
        self.assertEqual([item for item in text if item in headings], headings)
        self.assertFalse(any(label.startswith("Colliders") for label in text))
        for label in ("C", "Cycle colliders", "Sim  19.8 Hz", "Open the door", "X [-2, 2] cm"):
            self.assertIn(label, text)
        self.assertFalse({"T", "P", "F"}.intersection(text))
        self.assertNotIn("Open web panel", text)

    def test_web_button_opens_current_picker_only_on_a_complete_click(self):
        from pyglet.window import key, mouse

        window = self.window
        window._web_url = "http://127.0.0.1:19324"
        window._backend = None
        window._overlay = Mock()
        imgui = window._overlay.imgui
        imgui.calc_text_size.return_value = SimpleNamespace(x=60, y=15)
        window.camera.d01_joint_panel = SimpleNamespace(preview={"instruction": "", "randomized": False})
        window._draw_overlay()
        text = [call.args[-1] for call in imgui.get_foreground_draw_list().add_text.call_args_list]
        self.assertIn("Open web panel", text)
        self.assertIn("127.0.0.1:19324", text)
        self.assertLess(text.index("Open web panel"), text.index("RANDOMIZATION"))
        (left, top), (right, bottom) = window._overlay_buttons["web"]
        x, y = (left + right) // 2, 480 - (top + bottom) // 2
        opened = Event()
        with patch(
            "sharpa_d01.preview.third_person_preview.webbrowser.open_new_tab", side_effect=lambda url: opened.set()
        ) as tab:
            window._on_mouse_press(x, y, mouse.LEFT, 0)
            window._on_mouse_drag(x + 2, y, 2, 0, mouse.LEFT, 0)
            window._on_mouse_release(x + 2, y, mouse.LEFT, 0)
            self.assertTrue(opened.wait(timeout=2))
            tab.assert_called_once_with(window._web_url)
        np.testing.assert_allclose(window._t_E_eye(), EYE_E, atol=1e-12)
        self.assertFalse(window.reset_requested)

        with patch("sharpa_d01.preview.third_person_preview.Thread") as launch:
            # Dragging off the button or finishing an orbit on it must not open the browser.
            for start, end in [(x, 500), (500, x)]:
                window._on_mouse_press(start, y, mouse.LEFT, 0)
                window._on_mouse_release(end, y, mouse.LEFT, 0)
            window._on_mouse_press(x, y, mouse.LEFT, 0)
            window._on_key_press(key.H, 0)
            window._on_mouse_release(x, y, mouse.LEFT, 0)
            window._on_mouse_press(x, y, mouse.LEFT, 0)
            window._on_mouse_release(x, y, mouse.LEFT, 0)
            launch.assert_not_called()

    def test_physics_picker_restarts_only_for_a_different_solver_and_only_under_supervision(self):
        from pyglet.window import mouse

        window = self.window
        window._web_url = "http://127.0.0.1:19995"
        window._backend = None
        window._preview_revision = 0
        window._overlay = Mock()
        window._overlay.imgui.calc_text_size.return_value = SimpleNamespace(x=60, y=15)
        panel = Mock(
            preview={"instruction": "", "randomized": False}, physics_solver="mujoco_cpu", requested_quality=None
        )
        window.camera.d01_joint_panel = panel
        window._draw_overlay()
        self.assertNotIn("mujoco_warp", window._overlay_buttons)
        window._preview_revision = 7
        window._draw_overlay()

        def click(solver):
            (left, top), (right, bottom) = window._overlay_buttons[solver]
            x, y = (left + right) // 2, 480 - (top + bottom) // 2
            window._on_mouse_press(x, y, mouse.LEFT, 0)
            window._on_mouse_release(x, y, mouse.LEFT, 0)

        with patch("sharpa_d01.preview.third_person_preview.Thread") as launch:
            click("mujoco_cpu")
            panel.requested_quality = "performance"
            click("mujoco_warp")
            launch.assert_not_called()
            panel.requested_quality = None
            click("mujoco_warp")
            click("mujoco_warp")
            launch.assert_called_once_with(target=window._restart_physics, args=("mujoco_warp",), daemon=True)
            launch.return_value.start.assert_called_once()
        with patch("sharpa_d01.preview.third_person_preview.urlopen") as post:
            window._restart_physics("mujoco_warp")
        request = post.call_args.args[0]
        self.assertEqual(request.full_url, window._web_url + "/api/physics")
        self.assertEqual(json.loads(request.data), {"revision": 7, "physics_solver": "mujoco_warp"})
        panel.request_quality.assert_not_called()

    def test_quality_buttons_and_key_preserve_orbit_and_work_with_the_panel_hidden(self):
        from pyglet.window import key, mouse

        window = self.window
        window._quality = "full"
        window._backend = None
        window._overlay = Mock()
        window._overlay.imgui.calc_text_size.return_value = SimpleNamespace(x=60, y=15)
        panel = Mock(preview={"instruction": "", "randomized": False})
        window.camera.d01_joint_panel = panel
        window._draw_overlay()
        (left, top), (right, bottom) = window._overlay_buttons["performance"]
        x, y = (left + right) // 2, 480 - (top + bottom) // 2
        window._on_mouse_press(x, y, mouse.LEFT, 0)
        window._on_mouse_release(500, y, mouse.LEFT, 0)
        panel.request_quality.assert_not_called()
        window._on_mouse_press(x, y, mouse.LEFT, 0)
        window._on_mouse_drag(x, y, 8, 2, mouse.LEFT, 0)
        window._on_mouse_release(x, y, mouse.LEFT, 0)
        panel.request_quality.assert_called_once_with("performance")
        window._quality = "performance"
        window._on_key_press(key.H, 0)
        window._on_key_press(key.Q, 0)
        panel.request_quality.assert_called_with("full")
        np.testing.assert_allclose(window._t_E_eye(), EYE_E, atol=1e-12)
        self.assertFalse(window.reset_requested)

    def test_quality_replaces_only_the_render_product_and_rolls_back_on_failure(self):
        camera = Mock(device="cuda:0")
        camera._render_data = SimpleNamespace(num_envs=1, camera_paths=["/World/Camera"])
        renderer = camera._renderer
        original = camera._render_data
        _switch_camera_quality(camera, "performance")
        renderer.reset.assert_called_once_with(original)
        renderer.cleanup.assert_called_once_with(original)
        renderer.set_outputs.assert_called_once_with(camera._render_data, camera._data.output)
        write = renderer.backend.renderer.write_attribute
        write.assert_called_once()
        self.assertEqual(write.call_args.kwargs["attribute_name"], "exposure:responsivity")
        np.testing.assert_allclose(write.call_args.kwargs["tensor"], [PERFORMANCE_EXPOSURE])
        self.assertEqual(_preview_render_settings("full"), {})
        self.assertEqual(_preview_render_settings("performance")["omni:rtx:rtpt:maxBounces"], ("UInt", 2))
        working, cfg = camera._render_data, renderer.cfg
        working.num_envs, working.camera_paths = 1, ["/World/Camera"]
        renderer.create_render_data.side_effect = RuntimeError("camera busy")
        with self.assertRaisesRegex(RuntimeError, "camera busy"):
            _switch_camera_quality(camera, "full")
        self.assertIs(camera._render_data, working)
        self.assertIs(renderer.cfg, cfg)
        renderer.cleanup.assert_called_once_with(original)
        write.assert_called_once()


if __name__ == "__main__":
    unittest.main()
