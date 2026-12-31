# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Fault evidence survives reused SDK buffers and starts afresh after recovery."""

import json
import numpy as np
import tempfile
import torch
from pathlib import Path

from sharpa_d01.control.fault_trace import ControlFaultTrace


def test_fault_trace_orders_owned_samples_and_preserves_fault_status():
    with tempfile.TemporaryDirectory() as directory:
        trace = ControlFaultTrace(step_dt=1 / 30, capacity=3, directory=directory)
        value = torch.zeros((1, 66))
        status = torch.zeros(1, dtype=torch.int32)
        for step in range(5):
            value.fill_(step)
            status.fill_(-2147483640 if step == 4 else 0)
            trace.append(step, feedback=value, status=status)
        value.zero_()
        status.zero_()
        assert not list(Path(directory).iterdir()), "Healthy control must not write diagnostics"
        path = trace.save(episode_id=2, fault_step=5)
        with np.load(path, allow_pickle=False) as data:
            np.testing.assert_array_equal(data["steps"], [2, 3, 4])
            np.testing.assert_array_equal(data["feedback"][:, 0, 0], [2, 3, 4])
            assert int(data["status"][-1, 0]) == -2147483640
            assert json.loads(str(data["metadata"]))["fault_step"] == 5
        trace.clear()
        trace.append(6, feedback=value, status=status)
        with np.load(trace.save(episode_id=3, fault_step=7), allow_pickle=False) as data:
            np.testing.assert_array_equal(data["steps"], [6])


def test_chassis_fault_trace_preserves_invalid_feedback_and_sdk_provenance():
    with tempfile.TemporaryDirectory() as directory:
        trace = ControlFaultTrace(
            step_dt=1 / 240,
            directory=directory,
            sdk_prefix="chassis_",
            joint_names=("chassis_steer_joint_1",),
        )
        feedback = torch.tensor([[float("nan"), 0, 0, 0, 0, 0, 0, 0, 0.357]])
        trace.append(2660, feedback=feedback, status=torch.tensor([-1]))
        feedback.zero_()
        with np.load(trace.save(episode_id=3, fault_step=2661), allow_pickle=False) as data:
            assert np.isnan(data["feedback"][0, 0, 0])
            assert data["status"][0, 0] == -1
            metadata = json.loads(str(data["metadata"]))
            assert metadata["joint_names"] == ["chassis_steer_joint_1"]
            assert "libsharpa_chassis_cuda.so" in metadata["sdk_manifest"]["files"]
