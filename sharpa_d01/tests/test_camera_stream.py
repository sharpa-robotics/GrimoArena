# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""CPU regression checks for fractional camera cadence and cached RGB ownership."""

import torch
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sharpa_d01.camera.camera_stream import CAMERA_NAMES, CameraSchedule, CameraStream, camera_observation


class CameraStreamTests(unittest.TestCase):
    def test_delayed_stereo_keeps_source_time_and_skips_priming_duplicate(self):
        names = CAMERA_NAMES[:2]
        scene = {}
        buffers = tuple(torch.zeros((1, 3, 4, 3), dtype=torch.uint8) for _ in names)
        for name in names:
            renderer = SimpleNamespace(uses_delayed_capture=True, step=None)
            renderer.set_capture_step = lambda step, renderer=renderer: setattr(renderer, "step", step)
            scene[name] = SimpleNamespace(device="cpu", _renderer=renderer, data=SimpleNamespace(info={"rgb": {}}))
        sources = iter((0, 0, 2, 100, 100))

        def capture(*args):
            source = next(sources)
            for name, buffer in zip(names, buffers):
                buffer.fill_(source)
                scene[name].data.info["rgb"] = {"capture": {"arena_sim_step": source}}
            return buffers

        with patch("sharpa_d01.camera.cameras.get_rgb_images", side_effect=capture) as read:
            stream = CameraStream(scene, 30, 1 / 60)
            first = stream.update(0)
            self.assertIs(stream.update(2), first)
            self.assertIs(stream.update(2), first)
            self.assertEqual(read.call_count, 2)
            delayed = stream.update(4)
            self.assertEqual(stream.capture_step, 2)
            self.assertEqual(stream.capture_count, 2)
            self.assertEqual(scene[names[0]]._renderer.step, 4)
            torch.testing.assert_close(delayed["timestamp"], torch.tensor([[2 / 60]], dtype=torch.float64))
            self.assertTrue((first[names[0]] == 0).all())
            stream.invalidate()
            reset = stream.update(100)
            self.assertEqual(stream.capture_step, 100)
            self.assertIs(stream.update(102), reset)
            self.assertTrue((delayed[names[0]] == 2).all())

    def test_delayed_stereo_rejects_mismatched_or_missing_source_steps(self):
        names = CAMERA_NAMES[:2]
        scene = {}
        buffers = tuple(torch.zeros((1, 3, 4, 3), dtype=torch.uint8) for _ in names)
        for name, source in zip(names, (0, 1)):
            renderer = SimpleNamespace(uses_delayed_capture=True, set_capture_step=lambda step: None)
            scene[name] = SimpleNamespace(
                device="cpu",
                _renderer=renderer,
                data=SimpleNamespace(info={"rgb": {"capture": {"arena_sim_step": source}}}),
            )
        with patch("sharpa_d01.camera.cameras.get_rgb_images", return_value=buffers):
            stream = CameraStream(scene, 30, 1 / 60)
            with self.assertRaisesRegex(AssertionError, "different source steps"):
                stream.update(2)
            self.assertFalse(stream.frames)
            scene[names[1]].data.info["rgb"] = {}
            with self.assertRaisesRegex(AssertionError, "Missing source step"):
                stream.update(2)

    def test_head_only_stream_never_requests_wrist_rendering(self):
        names = CAMERA_NAMES[:2]
        scene = {name: SimpleNamespace(device="cpu") for name in names}
        buffers = tuple(torch.zeros((1, 3, 4, 3), dtype=torch.uint8) for _ in names)
        with patch("sharpa_d01.camera.cameras.get_rgb_images", return_value=buffers) as capture:
            stream = CameraStream(scene, 30, 1 / 60)
            frames = stream.update(0)
            capture.assert_called_once_with(scene, names)
            self.assertEqual(set(frames), {*names, "frame_id", "timestamp"})

    def test_thirty_hz_on_hundred_hz_control_boundaries(self):
        schedule = CameraSchedule(30.0, 0.01)
        schedule.mark(0)
        captured = []
        for step in range(1, 10001):
            if schedule.due(step):
                captured.append(step)
                schedule.mark(step)
        self.assertEqual(captured[:6], [4, 7, 10, 14, 17, 20])
        self.assertEqual(len(captured), 3000)
        self.assertEqual(captured[-1], 10000)
        for index, step in enumerate(captured, start=1):
            lateness = step * 0.01 - index / 30
            self.assertGreaterEqual(lateness, -1e-10)
            self.assertLess(lateness, 0.01)

    def test_frequency_validation_and_other_rates(self):
        for invalid in (0, -1, float("nan"), float("inf"), 101):
            with self.subTest(fps=invalid), self.assertRaises(ValueError):
                CameraSchedule(invalid, 0.01)
        for fps in (1, 20, 29.97, 60, 100):
            schedule = CameraSchedule(fps, 0.01)
            schedule.mark(0)
            count = 0
            for step in range(1, 10001):
                if schedule.due(step):
                    count += 1
                    schedule.mark(step)
            self.assertEqual(count, round(fps * 100))

    def test_one_capture_serves_all_terms_and_preserves_published_images(self):
        scene = {name: SimpleNamespace(device="cpu") for name in CAMERA_NAMES}
        buffers = tuple(torch.full((2, 3, 4, 3), index, dtype=torch.uint8) for index in range(4))
        env = SimpleNamespace(scene=scene, step_dt=0.01, common_step_counter=0)
        with patch("sharpa_d01.camera.cameras.get_rgb_images", return_value=buffers) as capture:
            for name in (*CAMERA_NAMES, "frame_id", "timestamp"):
                camera_observation(env, name, 30, "gpu")
            stream = env.d01_camera_stream
            self.assertEqual(capture.call_count, 1)
            self.assertEqual(stream.capture_step, 0)
            first = stream.frames
            for step in (1, 2, 3):
                self.assertIs(stream.update(step), first)
            buffers[0].fill_(99)
            self.assertTrue((first[CAMERA_NAMES[0]] == 0).all())
            self.assertEqual(stream.capture_step, 0)
            second = stream.update(4)
            self.assertEqual(stream.capture_step, 4)
            self.assertEqual(capture.call_count, 2)
            self.assertTrue((second["frame_id"] == 2).all())
            torch.testing.assert_close(second["timestamp"], torch.full((2, 1), 0.04, dtype=torch.float64))
            stream.invalidate()
            self.assertIsNone(stream.capture_step)
            stream.update(4)
            self.assertEqual(capture.call_count, 3)
            stream.update(6)
            self.assertEqual(capture.call_count, 3)
            stream.update(7)
            self.assertEqual(capture.call_count, 4)

    def test_cpu_output_and_invalid_delivery_mode(self):
        scene = {name: SimpleNamespace(device="cpu") for name in CAMERA_NAMES}
        with self.assertRaises(ValueError):
            CameraStream(scene, 30, 0.01, "disk")
        buffers = tuple(torch.zeros((2, 3, 4, 3), dtype=torch.uint8) for _ in CAMERA_NAMES)
        with patch("sharpa_d01.camera.cameras.get_rgb_images", return_value=buffers):
            stream = CameraStream(scene, 30, 0.01, "cpu")
            stream.measure = True
            frames = stream.update(0)
        self.assertEqual(len(stream.capture_seconds), 1)
        for frame in frames.values():
            self.assertEqual(frame.device.type, "cpu")

    def test_head_only_capture_does_not_change_other_streams(self):
        head_names = CAMERA_NAMES[:2]
        scene = {name: SimpleNamespace(device="cpu") for name in head_names}
        buffers = tuple(torch.ones((1, 3, 4, 3), dtype=torch.uint8) for _ in head_names)
        env = SimpleNamespace(scene=scene, step_dt=0.01, common_step_counter=0)
        with patch("sharpa_d01.camera.cameras.get_rgb_images", return_value=buffers) as capture:
            for name in (*head_names, "frame_id", "timestamp"):
                camera_observation(env, name, 30, "gpu", head_names)
            capture.assert_called_once_with(scene, head_names)
        self.assertEqual(set(env.d01_camera_stream.frames), {*head_names, "frame_id", "timestamp"})
        other_scene = {name: SimpleNamespace(device="cpu") for name in CAMERA_NAMES}
        self.assertEqual(CameraStream(other_scene, 30, 0.01).camera_names, CAMERA_NAMES)

    def test_test_policy_actions_depend_on_state_and_each_camera(self):
        from sharpa_d01.examples.policy import StateCameraPolicy, WholeBodyPolicy, WholeBodyPolicyCfg
        from sharpa_d01.robot.joints import POSITION_JOINTS

        policy = StateCameraPolicy(WholeBodyPolicyCfg())
        policy.trajectory = SimpleNamespace(baseline=torch.zeros((2, len(POSITION_JOINTS))))
        observation = {
            "proprio": torch.zeros((2, 158)),
            "cameras": {name: torch.zeros((2, 3, 4, 3), dtype=torch.uint8) for name in CAMERA_NAMES},
        }
        with patch.object(WholeBodyPolicy, "get_action", side_effect=lambda *_: torch.ones((2, 79))):
            baseline = policy.get_action(None, observation)
            for name in CAMERA_NAMES:
                observation["cameras"][name].fill_(255)
                changed = policy.get_action(None, observation)
                self.assertTrue((changed[:, :75] > baseline[:, :75]).all())
                self.assertTrue((changed[:, :75] <= 1).all())
                observation["cameras"][name].zero_()
            observation["proprio"].fill_(1)
            changed = policy.get_action(None, observation)
            self.assertTrue((changed[:, :75] > baseline[:, :75]).all())


if __name__ == "__main__":
    unittest.main()
