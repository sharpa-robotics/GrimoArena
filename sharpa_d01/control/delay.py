# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Causal per-joint command latency using Isaac Lab's batched delay buffer."""

import math
import torch

from isaaclab.utils.buffers import DelayBuffer


class JointCommandDelay:
    """Delay position, velocity and feedforward together, with fractional-tick interpolation."""

    def __init__(self, delay_s, step_period: float, initial_position: torch.Tensor):
        seconds = torch.as_tensor(delay_s, dtype=torch.float64, device="cpu")
        if seconds.shape != initial_position.shape:
            raise ValueError("Expected one delay per environment and motion joint")
        if not torch.isfinite(seconds).all() or torch.any(seconds < 0) or torch.any(seconds > 1):
            raise ValueError("Command delays must be finite and in [0, 1] seconds")
        if not math.isfinite(step_period) or step_period <= 0:
            raise ValueError("Command delay step period must be finite and positive")
        self.num_envs, self.num_joints = initial_position.shape
        self.device = initial_position.device
        steps = seconds / step_period
        lower = torch.floor(steps + 1e-9).long()
        upper = torch.ceil(steps - 1e-9).long()
        self._lower = lower.flatten().to(self.device)
        self._upper = upper.flatten().to(self.device)
        self._fraction = (
            (steps - lower).clamp(0, 1).flatten().to(device=self.device, dtype=initial_position.dtype)[:, None]
        )
        self._seed = torch.zeros((self.num_envs, self.num_joints, 3), device=self.device, dtype=initial_position.dtype)
        self._seed[:, :, 0] = initial_position
        history = int(upper.max())
        self._buffer = DelayBuffer(history, seconds.numel(), str(self.device)) if history else None

    @torch.inference_mode()
    def compute(self, position, velocity, feedforward):
        """Record one outer control tick and return delayed actuator references."""
        if self._buffer is None:
            return position, velocity, feedforward
        packet = torch.stack((position, velocity, feedforward), dim=-1).reshape(-1, 3)
        self._buffer.time_lags.copy_(self._lower)
        near = self._buffer.compute(packet)
        self._buffer.time_lags.copy_(self._upper)
        far = self._buffer.compute(packet, update_history=False)
        seed = self._seed.reshape(-1, 3)
        # Before enough post-reset samples exist, retain the measured reset pose.
        near = torch.where((self._lower >= self._buffer.num_pushes)[:, None], seed, near)
        far = torch.where((self._upper >= self._buffer.num_pushes)[:, None], seed, far)
        output = torch.lerp(near, far, self._fraction).reshape(self.num_envs, self.num_joints, 3)
        return output[:, :, 0], output[:, :, 1], output[:, :, 2]

    @torch.inference_mode()
    def reset(self, env_ids, position):
        """Discard selected environments' history and hold their measured pose during warmup."""
        ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        self._seed[ids] = 0
        self._seed[ids, :, 0] = position[ids]
        if self._buffer is not None:
            batches = ids[:, None] * self.num_joints + torch.arange(self.num_joints, device=self.device)
            self._buffer.reset(batches.flatten())
