# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Bounded native-control history copied to the host only after a protection fault."""

import json
import numpy as np
import torch
import uuid
from pathlib import Path

from sharpa_d01.robot.joints import MOTION_JOINTS


class ControlFaultTrace:
    """Retain outer control calls on their device, including the failed call before reset."""

    def __init__(
        self,
        *,
        step_dt,
        configuration=None,
        capacity=150,
        directory="outputs/sharpa_d01/control_faults",
        sdk_prefix="",
        joint_names=MOTION_JOINTS,
    ):
        assert capacity > 0, "Fault trace capacity must be positive"
        self.step_dt = step_dt
        self.configuration = configuration or {}
        self.sdk_prefix = sdk_prefix
        self.joint_names = joint_names
        self.capacity = capacity
        self.directory = Path(directory) / uuid.uuid4().hex
        self._values = {}
        self._steps = np.empty(capacity, dtype=np.int64)
        self._count = 0

    def append(self, step, **values):
        """Copy one call's inputs and returned outputs into a fixed-size ring."""
        index = self._count % self.capacity
        if not self._values:
            for name, value in values.items():
                self._values[name] = torch.empty(
                    (self.capacity, *value.shape),
                    dtype=value.dtype,
                    device=value.device,
                )
        for name, value in values.items():
            self._values[name][index].copy_(value)
        self._steps[index] = step
        self._count += 1

    def clear(self):
        """Start a fresh history after an explicit environment reset."""
        self._count = 0

    def save(self, *, episode_id, fault_step):
        """Persist ordered calls and SDK provenance; returned outputs may be the last safe reference."""
        count = min(self._count, self.capacity)
        indices = np.arange(self._count - count, self._count) % self.capacity
        values = {name: value[indices.tolist()].cpu().numpy() for name, value in self._values.items()}
        metadata = {
            "format_version": 1,
            "episode_id": episode_id,
            "fault_step": fault_step,
            "step_dt": self.step_dt,
            "configuration": self.configuration,
            "joint_names": self.joint_names,
            "sdk_manifest": json.loads(
                (Path(__file__).parent / "native_sdk" / f"{self.sdk_prefix}manifest.json").read_text()
            ),
            "sdk_config": json.loads(
                (Path(__file__).parent / "native_sdk" / f"{self.sdk_prefix}ha12.json").read_text()
            ),
            "reference_note": "Outputs are the SDK return values, not the offending internal subtick reference.",
        }
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self.directory / f"episode_{episode_id}_step_{fault_step}.npz"
        np.savez_compressed(path, steps=self._steps[indices], metadata=json.dumps(metadata), **values)
        return path.resolve()
