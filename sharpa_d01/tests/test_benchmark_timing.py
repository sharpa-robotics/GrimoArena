# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Check camera frame validation and the distinction between latency and throughput metrics."""

import numpy as np
import unittest
from types import SimpleNamespace

from sharpa_d01.benchmarks.run import camera_metrics
from sharpa_d01.camera.camera_stream import CAMERA_NAMES, CameraSchedule


class TestBenchmarkTiming(unittest.TestCase):
    def measure(self, mode, stale=False):
        frames_start = {name: np.array([0]) for name in CAMERA_NAMES}
        scene = {name: SimpleNamespace(frame=SimpleNamespace(torch=np.array([2]))) for name in CAMERA_NAMES}
        if stale:
            scene[CAMERA_NAMES[-1]].frame.torch[:] = 1
        base = SimpleNamespace(common_step_counter=4, step_dt=0.01, num_envs=1, scene=scene)
        stream = SimpleNamespace(
            measure=mode == "synchronized",
            capture_count=2,
            schedule=CameraSchedule(50.0, 0.01),
            frames={name: np.zeros((1, 2, 2, 3)) for name in CAMERA_NAMES},
            capture_seconds=[0.003, 0.005] if mode == "synchronized" else [],
        )
        args = SimpleNamespace(steps=4, camera_fps=50.0, camera_output_device="gpu", timing_mode=mode)
        return camera_metrics(base, stream, args, 0, frames_start, [0.01, 0.02], 0.1)

    def test_throughput_reports_completed_frames_without_latency_claims(self):
        result = self.measure("throughput")
        self.assertEqual(result["camera_fps_per_env_per_camera"], 20.0)
        self.assertTrue(result["camera_frame_counts_verified"])
        self.assertEqual(result["timing_mode"], "synchronized_interval_boundaries")
        for key in ("camera_capture_mean_ms", "camera_capture_p95_ms", "control_step_p95_ms"):
            self.assertIsNone(result[key])

    def test_synchronized_reports_latency_and_identical_frame_throughput(self):
        result = self.measure("synchronized")
        self.assertEqual(result["camera_fps_per_env_per_camera"], 20.0)
        self.assertAlmostEqual(result["camera_capture_mean_ms"], 4.0)
        self.assertAlmostEqual(result["camera_capture_p95_ms"], 4.9)
        self.assertAlmostEqual(result["control_step_p95_ms"], 19.5)

    def test_throughput_still_rejects_a_stale_camera(self):
        with self.assertRaisesRegex(AssertionError, "Stale or extra camera frames"):
            self.measure("throughput", stale=True)


if __name__ == "__main__":
    unittest.main()
