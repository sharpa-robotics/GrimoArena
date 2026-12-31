# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0


"""Run independent planar commands in D01 environments, without a peripheral or teleop session."""

import argparse

from sharpa_d01.runtime import launch_d01


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num_envs", type=int, default=4)
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--control_backend", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--viz", choices=("none", "ovrtx"), default="none")
    parser.add_argument("--robot_usd")
    parser.add_argument("--robot_config")
    parser.add_argument("--scene_config")
    parser.set_defaults(
        device="cuda:0", window_width=1280, window_height=720, env_spacing=10.0, seed=42, chassis_control=True
    )
    args = parser.parse_args()
    if args.num_envs < 1 or args.steps < 1:
        parser.error("num_envs and steps must be positive")
    import torch

    from sharpa_d01.robot.joints import POSITION_JOINTS

    with launch_d01(args) as env:
        env.reset()
        base = env.unwrapped
        chassis = base.d01_chassis
        robot = base.scene["robot"]
        indices, _ = robot.find_joints(POSITION_JOINTS, preserve_order=True)
        joint_action = torch.zeros(args.num_envs, 79, device=base.device)
        joint_action[:, :75] = robot.data.default_joint_pos.torch[:, indices]
        patterns = torch.tensor([[0.2, 0, 0], [-0.2, 0, 0], [0, 0.15, 0], [0, 0, 0.3]], device=chassis.device)
        commands = patterns[torch.arange(args.num_envs, device=chassis.device) % len(patterns)]
        for _ in range(args.steps):
            # A policy replaces commands with its own float32 [N,3] batch.
            chassis.submit(commands)
            _, _, terminated, truncated, _ = env.step(joint_action)
            if terminated.any() or truncated.any():
                raise RuntimeError("An environment reset during the chassis demonstration")
        for _ in range(30):
            chassis.submit(torch.zeros_like(commands))
            env.step(joint_action)


if __name__ == "__main__":
    main()
