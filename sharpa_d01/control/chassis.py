# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0


"""Batched D01 chassis adaptation; independent of teleoperation and input devices."""

import torch
from contextlib import contextmanager
from pathlib import Path

import warp as wp

from sharpa_d01.control.native_sdk.chassis import ChassisProcessor
from sharpa_d01.robot.joints import WHEEL_JOINTS


@wp.kernel
def _gather_feedback(
    q: wp.array2d(dtype=float),
    dq: wp.array2d(dtype=float),
    steer_ids: wp.array(dtype=int),
    wheel_ids: wp.array(dtype=int),
    slider_ids: wp.array(dtype=int),
    steer_sign: float,
    feedback: wp.array2d(dtype=float),
):
    env = wp.tid()
    extension = float(0.0)
    for wheel in range(4):
        feedback[env, wheel] = steer_sign * q[env, steer_ids[wheel]]
        feedback[env, wheel + 4] = dq[env, wheel_ids[wheel]]
        extension += q[env, slider_ids[wheel]]
    # Track width uses the mean of the front and rear outward slider displacements.
    feedback[env, 8] = 0.357 + 0.5 * extension


@wp.kernel
def _limit_steering(
    output: wp.array2d(dtype=float),
    lower: wp.array2d(dtype=float),
    upper: wp.array2d(dtype=float),
    steer_ids: wp.array(dtype=int),
    steer_sign: float,
    targets: wp.array2d(dtype=float),
):
    env, wheel = wp.tid()
    joint = steer_ids[wheel]
    target = output[env, wheel] * steer_sign
    lo = lower[env, joint]
    hi = upper[env, joint]
    # Preserve nonfinite feedback/limits for downstream fault handling.
    if wp.isnan(target) or wp.isnan(lo) or wp.isnan(hi):
        targets[env, wheel] = wp.nan
    else:
        targets[env, wheel] = wp.max(lo, wp.min(hi, target))


class D01ChassisController:
    """Apply shared chassis logic at physics boundaries with independent per-environment state."""

    def __init__(self, env, backend="cuda"):
        self.env = env
        self.robot = env.scene["robot"]
        self.num_envs = env.num_envs
        self.device = torch.device(env.device if backend == "cuda" else "cpu")
        self.processor = ChassisProcessor(Path(__file__).parent / "native_sdk", env.num_envs, self.device)
        self.device = self.processor.device
        steer, _ = self.robot.find_joints(
            [f"chassis_steer_joint_{i}" for i in range(1, 5)], preserve_order=True, as_proxy=True
        )
        wheels, _ = self.robot.find_joints(WHEEL_JOINTS, preserve_order=True, as_proxy=True)
        sliders, _ = self.robot.find_joints(
            [f"chassis_slider_joint_{i}" for i in range(1, 5)], preserve_order=True, as_proxy=True
        )
        self.steer_ids, self.wheel_ids, self.slider_ids = (
            steer.torch,
            wheels.torch,
            sliders.torch,
        )
        self._steer_target_ids, self._wheel_target_ids, self._slider_ids = (
            steer.warp,
            wheels.warp,
            sliders.warp,
        )
        self._steer_targets = wp.empty((env.num_envs, 4), dtype=float, device=self.robot.device)
        # D01 USD: positive steer joint rotates about -Z; positive wheel rotation
        # rolls forward (+X). Hardware encoder signs must not be copied here.
        self.steer_sign = -1.0
        self.commands = torch.zeros((env.num_envs, 3), device=self.device)
        self.new_command = torch.zeros(env.num_envs, dtype=torch.uint8, device=self.device)
        self.enabled = torch.zeros_like(self.new_command)
        self.time = torch.zeros(env.num_envs, dtype=torch.float64, device=self.device)
        self.status = self.processor.status
        self.last_step_status = self.status.clone()
        self.output = self.processor.output
        self.source = None
        self.terminate_on_fault = True
        self.fault_trace = None

    def submit(self, commands, *, new_command=None, enabled=None):
        """Accept [N,3] body-frame velocities; no Python loop or CPU copy on CUDA."""
        if tuple(commands.shape) != (self.num_envs, 3) or commands.dtype != torch.float32:
            raise ValueError("Chassis commands must be float32 [num_envs,3]")
        for mask in (new_command, enabled):
            if mask is not None and (tuple(mask.shape) != (self.num_envs,) or mask.dtype != torch.uint8):
                raise ValueError("Chassis masks must be uint8 [num_envs]")
        if new_command is None:
            self.commands.copy_(commands)
        else:
            self.commands.copy_(
                torch.where(
                    new_command.to(self.device)[:, None] != 0,
                    commands.to(self.device),
                    self.commands,
                )
            )
        (self.new_command.copy_(new_command) if new_command is not None else self.new_command.fill_(1))
        if enabled is not None:
            self.enabled.copy_(enabled)
        else:
            self.enabled.fill_(1)

    @contextmanager
    def _torch_stream_scope(self):
        device = self._steer_targets.device
        if device.is_cpu:
            yield
            return
        simulator = device.stream
        stream = torch.cuda.current_stream(self.robot.device)
        if stream.cuda_stream == (simulator.cuda_stream or 0) or (not stream.cuda_stream and simulator.is_blocking):
            # CUDA orders the legacy default stream with blocking streams itself.
            yield
            return
        torch_stream = wp.stream_from_torch(stream) if stream.cuda_stream else device.null_stream
        torch_stream.wait_stream(simulator)
        try:
            with wp.ScopedStream(torch_stream, sync_enter=False):
                yield
        finally:
            simulator.wait_stream(torch_stream)

    def feedback(self):
        data = self.robot.data
        # Sources and fault diagnostics may retain a feedback sample after the next substep.
        values = torch.empty((self.num_envs, 9), device=self.robot.device, dtype=torch.float32)
        with self._torch_stream_scope():
            wp.launch(
                _gather_feedback,
                dim=self.num_envs,
                inputs=[
                    data.joint_pos.warp,
                    data.joint_vel.warp,
                    self._steer_target_ids,
                    self._wheel_target_ids,
                    self._slider_ids,
                    self.steer_sign,
                ],
                outputs=[values],
                device=self.robot.device,
            )
        return values.to(self.device)

    def apply(self):
        """Run after ordinary joint actions so their parked values cannot overwrite chassis targets."""
        dt = float(self.env.physics_dt)
        # A peripheral may already have sampled this same substep for its feedback channel.
        feedback = self.source.update(self, dt) if self.source is not None else None
        if feedback is None:
            feedback = self.feedback()
        self.processor.advance(self.commands, feedback, self.new_command, self.enabled, self.time, dt)
        self.last_step_status.copy_(self.status)
        if self.fault_trace is not None:
            self.fault_trace.append(
                self.env.common_step_counter,
                commands=self.commands,
                feedback=feedback,
                new_command=self.new_command,
                enabled=self.enabled,
                time=self.time,
                output=self.output,
                status=self.status,
            )
        self.new_command.zero_()
        self.time.add_(dt)
        output = self.output.to(self.robot.device)
        data = self.robot.data
        with self._torch_stream_scope():
            wp.launch(
                _limit_steering,
                dim=(self.num_envs, 4),
                inputs=[
                    output,
                    data.joint_pos_limits_lower.warp,
                    data.joint_pos_limits_upper.warp,
                    self._steer_target_ids,
                    self.steer_sign,
                ],
                outputs=[self._steer_targets],
                device=self.robot.device,
            )
            targets = self.robot.actuators.target_command
            targets.set_position_index(value=self._steer_targets, joint_ids=self._steer_target_ids)
            targets.set_velocity_index(value=output[:, 4:], joint_ids=self._wheel_target_ids)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        if isinstance(ids, torch.Tensor):
            ids = ids.to(self.device)
        mask = torch.zeros(self.num_envs, dtype=torch.uint8, device=self.device)
        mask[ids] = 1
        self.processor.reset(mask)
        self.commands[ids] = 0
        self.new_command[ids] = 0
        self.enabled[ids] = 0
        self.time[ids] = 0
        self.status[ids] = 0
        self.output[ids] = 0
        if self.source is not None:
            self.source.reset()
        if self.fault_trace is not None:
            self.fault_trace.clear()

    @property
    def effective_command(self):
        return torch.where(((self.status == 0) & (self.enabled != 0))[:, None], self.commands, 0.0)

    def close(self):
        if self.source is not None:
            self.source.close()
            self.source = None
        self.processor.close()
