# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Arena policy adapter for the simulation-time whole-body motion."""

from dataclasses import dataclass

from isaaclab_arena.assets.register import register_policy
from isaaclab_arena.policy.policy_base import PolicyBase, PolicyCfg
from sharpa_d01.examples.motion import WholeBodyTrajectory
from sharpa_d01.robot.joints import POSITION_JOINTS


@dataclass
class WholeBodyPolicyCfg(PolicyCfg):
    transition: float = 4.0
    hold: float = 2.0
    settle: float = 2.0
    stagger: bool = False
    hand_scale: float = 1.0


@register_policy
class WholeBodyPolicy(PolicyBase[WholeBodyPolicyCfg]):
    """Produce deterministic demonstration targets from each environment's episode clock."""

    name = "sharpa_d01_whole_body_motion"

    def __init__(self, config):
        super().__init__(config)
        self.trajectory = None

    def get_action(self, env, observation):
        base = env.unwrapped
        if self.trajectory is None:
            robot = base.scene["robot"]
            indices, names = robot.find_joints(POSITION_JOINTS, preserve_order=True)
            assert names == POSITION_JOINTS, "Joint order differs from the motion definition"
            baseline = robot.data.default_joint_pos.torch[:, indices]
            self.trajectory = WholeBodyTrajectory(
                baseline,
                transition=self.config.transition,
                hold=self.config.hold,
                settle=self.config.settle,
                stagger=self.config.stagger,
                hand_scale=self.config.hand_scale,
            )
            limits = robot.data.joint_pos_limits.torch[:, indices]
            for target in (self.trajectory.baseline, self.trajectory.raised, self.trajectory.thumb):
                if ((target < limits[..., 0] - 1e-5) | (target > limits[..., 1] + 1e-5)).any():
                    raise ValueError("Demonstration target exceeds this D01 asset's joint limits")
        return self.trajectory.actions(base.episode_length_buf.float() * base.step_dt)


class StateCameraPolicy(WholeBodyPolicy):
    """Exercise state and all four image inputs with a small bounded motion-amplitude adjustment."""

    def get_action(self, env, observation):
        import torch

        from sharpa_d01.camera.camera_stream import CAMERA_NAMES

        actions = super().get_action(env, observation)
        state = observation["proprio"]
        brightness = torch.zeros(state.shape[0], device=state.device)
        for name in CAMERA_NAMES:
            rgb = observation["cameras"][name]
            brightness += rgb.mean(dim=(1, 2, 3), dtype=torch.float32).to(state.device) / (4 * 255)
        scale = 0.98 + 0.02 * torch.sigmoid(state.mean(dim=1) + brightness)
        baseline = self.trajectory.baseline
        actions[:, : len(POSITION_JOINTS)] = baseline + (actions[:, : len(POSITION_JOINTS)] - baseline) * scale[:, None]
        return actions
