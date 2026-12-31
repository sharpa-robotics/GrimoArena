# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""D01 absolute actions advanced in GPU batches over each simulation interval."""

import torch
from pathlib import Path

import warp as wp
from isaaclab.envs.mdp.actions import (
    JointPositionAction,
    JointPositionActionCfg,
    JointVelocityAction,
    JointVelocityActionCfg,
)
from isaaclab.utils import configclass

from sharpa_d01.control.delay import JointCommandDelay
from sharpa_d01.control.model import read_model
from sharpa_d01.control.native_sdk.bindings import Processor, load_config
from sharpa_d01.control.target_margin import JointTargetMargin, native_target_limits
from sharpa_d01.robot.joints import MOTION_JOINTS, WHEEL_JOINTS


class D01PositionAction(JointPositionAction):
    """Retain the 75-axis action layout and process its first 66 motion joints."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.processor = None
        self._motion_ids = slice(0, 66) if isinstance(self._joint_ids, slice) else self._joint_ids[:66]
        self.terminate_on_fault = True
        self.fault_trace = None
        self._command_masks = None
        self._command_consumed = None
        self._velocity = torch.zeros_like(self._processed_actions)
        self._feedforward = torch.zeros_like(self._processed_actions)
        self._target_joint_ids = None if isinstance(self._joint_ids, slice) else wp.from_torch(self._joint_ids)
        # These buffers are updated in place. The parent replaces processed_actions on every input.
        self._velocity_target = wp.from_torch(self._velocity)
        self._effort_target = wp.from_torch(self._feedforward)
        self.target_limits = self._asset.data.joint_pos_limits.torch[:, self._joint_ids].clone()
        """Per-environment absolute command bounds, in position-action order."""
        if cfg.control_processing:
            assert cfg.control_backend in (
                "cuda",
                "cpu",
            ), "control_backend must be cuda or cpu"
            assert (
                cfg.control_backend != "cuda" or torch.device(self.device).type == "cuda"
            ), "CUDA control processing requires a CUDA environment; select control_backend=cpu explicitly"
            device = self.device if cfg.control_backend == "cuda" else "cpu"
            model = read_model(cfg.usd_path, env.cfg.sim.gravity)
            directory = Path(__file__).parent / "native_sdk"
            self.processor = Processor(
                directory,
                model,
                self.num_envs,
                env.step_dt,
                device,
                control_period=0.001,
                command_period=env.step_dt,
                command_guard=cfg.control_command_guard,
            )
            motion_limits = self.target_limits[:, : len(MOTION_JOINTS)]
            native_limits = native_target_limits(motion_limits, load_config(directory / "ha12.json"))
            self._target_margin = JointTargetMargin(MOTION_JOINTS, native_limits, cfg.target_limit_margin_deg)
            motion_limits[..., 0] = torch.maximum(native_limits[..., 0], self._target_margin.lower)
            motion_limits[..., 1] = torch.minimum(native_limits[..., 1], self._target_margin.upper)
        self.status = torch.zeros(self.num_envs, dtype=torch.int32, device=self.device)
        # Retain the last tick's result across an automatic environment reset.
        self.last_step_status = torch.zeros_like(self.status)
        self.new_command = torch.zeros((self.num_envs, 5), dtype=torch.uint8, device=self.device)
        self.valid_parts = torch.zeros_like(self.new_command)
        self._delay = JointCommandDelay(
            [[cfg.command_delay_s.get(name, 0.0) for name in MOTION_JOINTS]] * self.num_envs,
            env.step_dt,
            self._asset.data.joint_pos.torch[:, self._motion_ids],
        )

    def set_command_masks(self, new_command, valid_parts, on_consumed=None):
        """Set arrival/part masks for the next control step."""
        self._command_masks = (new_command, valid_parts)
        self._command_consumed = on_consumed

    def _feedback(self):
        q = self._asset.data.joint_pos.torch[:, self._motion_ids]
        dq = self._asset.data.joint_vel.torch[:, self._motion_ids]
        return q.contiguous(), dq.contiguous()

    def process_actions(self, actions):
        super().process_actions(actions)
        if self.processor is None:
            self._apply_delay()
            return
        q, dq = self._feedback()
        device = self.processor.device
        if self._command_masks is None:
            new = valid = torch.ones((self.num_envs, 5), dtype=torch.uint8, device=device)
        else:
            new, valid = (mask.to(device).contiguous() for mask in self._command_masks)
            self._command_masks = None
        self.new_command.copy_(new)
        self.valid_parts.copy_(valid)
        targets = self._target_margin.apply(self._processed_actions[:, :66])
        position, velocity, feedforward, status = self.processor.step(
            targets.to(device).contiguous(),
            new,
            valid,
            q.to(device),
            dq.to(device),
            self._asset.data.root_quat_w.torch.to(device).contiguous(),
            self._env.common_step_counter * self._env.step_dt,
        )
        if self.fault_trace is not None:
            self.fault_trace.append(
                self._env.common_step_counter,
                requested=self._processed_actions[:, :66],
                targets=targets,
                feedback=q,
                feedback_velocity=dq,
                root_quat_w=self._asset.data.root_quat_w.torch,
                output_position=position,
                output_velocity=velocity,
                output_feedforward=feedforward,
                new_command=new,
                valid_parts=valid,
                status=status,
            )
        self._processed_actions[:, :66] = position.to(self.device)
        self._velocity[:, :66] = velocity.to(self.device)
        self._feedforward[:, :66] = feedforward.to(self.device)
        self.status.copy_(status.to(self.device))
        self.last_step_status.copy_(self.status)
        self._apply_delay(q)
        if self._command_consumed is not None:
            self._command_consumed()
            self._command_consumed = None

    def _apply_delay(self, measured=None):
        position, velocity, feedforward = self._delay.compute(
            self._processed_actions[:, :66],
            self._velocity[:, :66],
            self._feedforward[:, :66],
        )
        if measured is not None:
            # Fatal status takes effect immediately, even when queued commands remain.
            fault = (self.status < 0)[:, None]
            position = torch.where(fault, measured, position)
            velocity = torch.where(fault, 0.0, velocity)
            feedforward = torch.where(fault, 0.0, feedforward)
        self._processed_actions[:, :66] = position
        self._velocity[:, :66] = velocity
        self._feedforward[:, :66] = feedforward

    def apply_actions(self):
        targets = self._asset.actuators.target_command
        targets.set_position_index(value=self.processed_actions, joint_ids=self._target_joint_ids)
        if self.processor is not None:
            targets.set_velocity_index(value=self._velocity_target, joint_ids=self._target_joint_ids)
            targets.set_effort_index(value=self._effort_target, joint_ids=self._target_joint_ids)

    @torch.inference_mode()
    def reset(self, env_ids=None):
        super().reset(env_ids)
        ids = (
            torch.arange(self.num_envs, device=self.device)
            if env_ids is None or isinstance(env_ids, slice)
            else env_ids
        )
        if self.processor is None:
            self._delay.reset(ids, self._asset.data.joint_pos.torch[:, self._motion_ids])
            return
        q, dq = self._feedback()
        self._delay.reset(ids, q)
        ids = torch.as_tensor(ids, dtype=torch.int32, device=self.processor.device).contiguous()
        self.processor.reset(ids, q.to(self.processor.device), dq.to(self.processor.device))
        selected = ids.to(self.device, dtype=torch.long)
        self.status[selected] = 0
        self._velocity[selected] = 0
        self._feedforward[selected] = 0
        self._processed_actions[selected, :66] = q[selected]
        # Clear actuator target buffers immediately as well as the next apply_actions write.
        values = torch.zeros((len(selected), self.action_dim), device=self.device)
        self._asset.set_joint_velocity_target(values, joint_ids=self._joint_ids, env_ids=selected)
        self._asset.set_joint_effort_target(values, joint_ids=self._joint_ids, env_ids=selected)
        self._command_masks = None
        self._command_consumed = None


@configclass
class D01PositionActionCfg(JointPositionActionCfg):
    class_type: type = D01PositionAction
    control_processing: bool = True
    control_command_guard: bool = False
    """Enable torso/arm catch-up and Hold, and arm position tracking-error protection."""
    control_backend: str = "cuda"
    usd_path: str = ""
    command_delay_s: dict[str, float] = {}
    target_limit_margin_deg: dict[str, float] = {}


def control_fault(env):
    """Terminate only environments whose native control processor latched a fatal fault."""
    action = env.action_manager.get_term("joint_positions")
    failed = action.status < 0 if action.terminate_on_fault else torch.zeros_like(action.status, dtype=torch.bool)
    chassis = getattr(env, "d01_chassis", None)
    if chassis is not None and chassis.terminate_on_fault:
        failed |= chassis.status.to(failed.device) < 0
    return failed


class D01WheelVelocityAction(JointVelocityAction):
    """Optionally apply the body-command controller after all parked joint targets."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.chassis = None
        self._chassis_writes_all_targets = False
        if cfg.chassis_control:
            from sharpa_d01.control.chassis import D01ChassisController

            self.chassis = D01ChassisController(env, cfg.control_backend)
            self._chassis_writes_all_targets = self._asset is self.chassis.robot and set(self._joint_names).issubset(
                WHEEL_JOINTS
            )
            env.d01_chassis = self.chassis

    def apply_actions(self):
        # The chassis writes all four wheel targets, including fault/disabled states,
        # before the physics backend consumes the action buffers.
        if self.chassis is None or not self._chassis_writes_all_targets:
            super().apply_actions()
        if self.chassis is not None:
            self.chassis.apply()

    def reset(self, env_ids=None):
        super().reset(env_ids)
        if self.chassis is not None:
            self.chassis.reset(env_ids)


@configclass
class D01WheelVelocityActionCfg(JointVelocityActionCfg):
    class_type: type = D01WheelVelocityAction
    chassis_control: bool = False
    control_backend: str = "cuda"
