# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""CPU tests for the Home pose, joint panel targets and its HTTP server."""

import http.client
import json
import math
import unittest
import urllib.error
import urllib.request
from unittest.mock import patch

from sharpa_d01.preview.joint_panel import JOINT_GROUPS, JointPanel, PreviewClock, serve_panel
from sharpa_d01.robot.home import home_joint_positions, home_joint_speeds, home_task_config
from sharpa_d01.robot.joints import MOTION_JOINTS


class HomePoseTests(unittest.TestCase):
    def test_home_covers_motion_joints_in_teleoperation_order(self):
        home = home_joint_positions()
        self.assertEqual(set(home), set(MOTION_JOINTS))
        # Recorded teleoperation traces start and end at these body and arm targets.
        expected = [30, -60, 30, 0, 0, 0, 0, 30] + [45, -30, 60, 60, -60, -25, 15] * 2
        self.assertEqual([round(math.degrees(home[name]), 6) for name in MOTION_JOINTS[:22]], expected)
        self.assertTrue(all(home[name] == 0 for name in MOTION_JOINTS[22:]))

    def test_home_rejects_wrong_target_length(self):
        config = {**home_task_config(), "torso_target_deg": [0] * 7}
        with self.assertRaises(AssertionError):
            home_joint_positions(config)

    def test_speeds_follow_home_task_limits(self):
        config = {"torso_vmax_rad_s": 0.5, "arm_vmax_rad_s": 1.0, "hand_vmax_rad_s": 2.0}
        speeds = home_joint_speeds(config)
        self.assertEqual(set(speeds), set(MOTION_JOINTS))
        self.assertEqual(
            (speeds["neck_joint_1"], speeds["left_arm_joint_3"], speeds["right_pinky_DIP"]), (0.5, 1.0, 2.0)
        )


class PreviewClockTests(unittest.TestCase):
    def test_clock_tracks_step_time_and_discards_backlog_after_a_stall(self):
        clock = PreviewClock(1 / 30)
        with patch("sharpa_d01.preview.joint_panel.time") as timer:
            timer.monotonic.side_effect = [10, 10.020, 10.034, 10.039, 10.067, 25, 25.020, 25.034]
            for _ in range(5):
                clock.wait()
            waits = [call.args[0] for call in timer.sleep.call_args_list]
        self.assertEqual(len(waits), 3)
        self.assertAlmostEqual(waits[0], 1 / 30 - 0.020)
        self.assertAlmostEqual(waits[1], 2 / 30 - 0.039)
        self.assertAlmostEqual(waits[2], 1 / 30 - 0.020)


class JointPanelTests(unittest.TestCase):
    def setUp(self):
        self.panel = JointPanel(["a", "b"], [-1.0, 0.0], [1.0, 2.0], [0.5, 3.0])

    def test_home_is_clipped_to_bounds(self):
        self.assertEqual(self.panel.home, [0.5, 2.0])
        self.assertEqual(self.panel.read_targets(), (0, [0.5, 2.0]))

    def test_targets_clip_and_keep_other_joints(self):
        self.panel.set_targets({"a": 5})
        self.assertEqual(self.panel.read_targets(), (1, [1.0, 2.0]))
        self.panel.go_home()
        self.assertEqual(self.panel.read_targets(), (2, [0.5, 2.0]))

    def test_invalid_targets_change_nothing(self):
        for positions in ({"c": 0.0}, {"a": float("nan")}, {"a": "1"}, {"a": 0.0, "b": True}, {}, None):
            with self.assertRaises(AssertionError):
                self.panel.set_targets(positions)
        self.assertEqual(self.panel.read_targets(), (0, [0.5, 2.0]))

    def test_groups_cover_motion_joints_once(self):
        names = [name for _, joints in JOINT_GROUPS for name in joints]
        self.assertEqual(sorted(names), sorted(MOTION_JOINTS))

    def test_sim_hz_uses_elapsed_wall_time_and_completed_steps(self):
        with patch("sharpa_d01.preview.joint_panel.time.monotonic", side_effect=[0.0, 0.3, 1.0, 1.3, 2.0]):
            for step in (0, 3):
                self.panel.publish(step, [0, 1], [0, 1], {})
                self.assertIsNone(self.panel.preview["sim_hz"])
            self.panel.publish(12, [0, 1], [0, 1], {})
            self.assertAlmostEqual(self.panel.preview["sim_hz"], 12.0)
            self.panel.publish(18, [0, 1], [0, 1], {})
            self.assertAlmostEqual(self.panel.preview["sim_hz"], 15.0)
            self.panel.publish(0, [0, 1], [0, 1], {})
            self.assertIsNone(self.panel.preview["sim_hz"])


class JointPanelServerTests(unittest.TestCase):
    def setUp(self):
        self.panel = JointPanel(["a", "b"], [-1.0, 0.0], [1.0, 2.0], [0.0, 1.0], render_quality="full")
        self.server = serve_panel(self.panel, "127.0.0.1", 0)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()

    def request(self, path, body=None):
        data = None if body is None else json.dumps(body).encode()
        method = "GET" if path == "/state" else "POST"
        request = urllib.request.Request(self.url + path, data=data, method=method)
        request.add_header("Content-Type", "application/json")
        try:
            with urllib.request.urlopen(request, timeout=5) as response:
                return response.status, json.loads(response.read())
        except urllib.error.HTTPError as error:
            return error.code, json.loads(error.read())

    def test_state_targets_and_home(self):
        self.panel.publish(7, [0.1, 1.1], [0.2, 1.2])
        status, state = self.request("/state")
        self.assertEqual(status, 200)
        self.assertEqual((state["joints"], state["step"], state["positions"]), (["a", "b"], 7, [0.2, 1.2]))
        status, state = self.request("/targets", {"positions": {"b": 1.5}})
        self.assertEqual((status, state["targets"]), (200, [0.0, 1.5]))
        status, state = self.request("/home")
        self.assertEqual((status, state["targets"]), (200, [0.0, 1.0]))

    def test_reuse_one_connection_for_drag_home_and_poll(self):
        connection = http.client.HTTPConnection(*self.server.server_address, timeout=5)
        self.addCleanup(connection.close)
        connection.connect()
        sock = connection.sock
        for path, expected in (("/targets", 200), ("/home", 200), ("/missing", 404)):
            connection.request("POST", path, json.dumps({"positions": {"a": 0.3}}))
            response = connection.getresponse()
            response.read()
            self.assertEqual(response.status, expected)
            self.assertIs(connection.sock, sock)
        connection.request("GET", "/state")
        self.assertEqual(json.load(connection.getresponse())["targets"], [0.0, 1.0])
        self.assertIs(connection.sock, sock)

    def test_bad_requests(self):
        status, reply = self.request("/targets", {"positions": {"z": 1}})
        self.assertEqual(status, 400)
        self.assertIn("z", reply["error"])
        self.assertEqual(self.request("/targets", [1])[0], 400)
        self.assertEqual(self.request("/missing", {})[0], 404)
        self.assertEqual(self.panel.read_targets(), (0, [0.0, 1.0]))

    def test_joint_command_does_not_move_the_reported_link_pose(self):
        poses = {"neck_link_3": [0.2, 0.3, 1.4, 0.0, 0.0, 0.0, 1.0]}
        self.panel.publish(8, [0.1, 1.1], [0.2, 1.2], link_poses_w=poses)
        status, state = self.request("/targets", {"positions": {"a": 0.8}})
        self.assertEqual(status, 200)
        self.assertEqual(state["link_poses_w"], poses)
        self.assertEqual(state["positions"], [0.2, 1.2])
        self.assertEqual(state["step"], 8)
        self.assertEqual(state["targets"], [0.8, 1.0])

    def test_quality_switch_is_acknowledged_by_the_window_and_does_not_reset_the_trial(self):
        action = {"action": "render_quality"}
        for value in ("invalid", None, 1, ["performance"]):
            self.assertEqual(self.request("/preview", {**action, "quality": value})[0], 400)
        self.panel.publish(10, [0, 1], [0, 1], {"episode": 3, "score": 0.5})
        before = self.panel.state()
        status, state = self.request("/preview", {**action, "quality": "performance"})
        self.assertEqual(status, 200)
        self.assertEqual((state["render_quality"], state["pending_quality"]), ("full", "performance"))
        self.panel.finish_quality("performance")
        after = self.request("/state")[1]
        self.assertEqual(after, {**before, "render_quality": "performance"})
        self.assertFalse(self.panel.take_reset())
        self.panel.request_quality("full")
        self.panel.finish_quality("full", "camera busy")
        self.assertEqual(self.panel.state()["quality_error"], "camera busy")
        self.assertEqual(self.panel.state()["render_quality"], "performance")
        self.panel.request_quality("performance")
        self.panel.request_quality("full")
        self.panel.finish_quality("performance")
        self.assertEqual(self.panel.requested_quality, "full")

    def test_preview_rejects_task_shortcuts_and_does_not_drop_reset_on_new_targets(self):
        report = {"status": "running"}
        self.panel.publish(1, [0, 1], [0, 1], report)
        self.assertEqual(self.request("/state")[1]["preview"], {**report, "sim_hz": None})
        for command in ("press", "start", "success"):
            self.assertEqual(self.request("/preview", {"action": command})[0], 400)
        self.assertFalse(self.panel.take_reset())
        self.assertEqual(self.request("/preview", {"action": "reset"})[0], 200)
        self.request("/targets", {"positions": {"a": 0.1}})
        self.assertTrue(self.panel.take_reset())
        self.assertFalse(self.panel.take_reset())


if __name__ == "__main__":
    unittest.main()
