# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0


"""Bounded native motion and partial reset checks for the chassis adapter."""

import argparse
import json
from types import SimpleNamespace

from sharpa_d01.runtime import launch_d01


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control_backend", choices=("cpu", "cuda"), default="cuda")
    cli = parser.parse_args()
    import torch

    from sharpa_d01.robot.joints import POSITION_JOINTS

    args = SimpleNamespace(
        viz="none",
        window_width=800,
        window_height=600,
        robot_config=None,
        device="cuda:0",
        robot_usd=None,
        num_envs=4,
        env_spacing=10.0,
        seed=42,
        control_backend=cli.control_backend,
        chassis_control=True,
    )
    with launch_d01(args) as env:
        env.reset()
        base = env.unwrapped
        robot = base.scene["robot"]
        chassis = base.d01_chassis
        indices, _ = robot.find_joints(POSITION_JOINTS, preserve_order=True)
        action = torch.zeros(4, 79, device=base.device)
        action[:, :75] = robot.data.default_joint_pos.torch[:, indices]
        command = torch.tensor([[0.2, 0, 0], [-0.2, 0, 0], [0, 0.15, 0], [0, 0, 0.3]], device=chassis.device)
        for _ in range(30):
            env.step(action)
        start = robot.data.root_pos_w.torch.clone()
        start_q = robot.data.root_quat_w.torch.clone()
        # Stop before reaching the default scene's table; this checks control, not collision response.
        for _ in range(60):
            chassis.submit(command)
            _, _, terminated, truncated, _ = env.step(action)
            assert not terminated.any(), (chassis.last_step_status, terminated)
            assert not truncated.any()
        displacement = robot.data.root_pos_w.torch - start
        # The asset starts aligned to +X; signed world displacement verifies USD wheel/steer signs.
        assert displacement[0, 0] > 0.05, displacement
        assert displacement[1, 0] < -0.05, displacement
        assert displacement[2, 1] > 0.03, displacement
        assert displacement[:, 2].abs().max() < 0.03, displacement
        q = robot.data.root_quat_w.torch
        yaw = torch.atan2(2 * (q[:, 3] * q[:, 2] + q[:, 0] * q[:, 1]), 1 - 2 * (q[:, 1] ** 2 + q[:, 2] ** 2))
        start_yaw = torch.atan2(
            2 * (start_q[:, 3] * start_q[:, 2] + start_q[:, 0] * start_q[:, 1]),
            1 - 2 * (start_q[:, 1] ** 2 + start_q[:, 2] ** 2),
        )
        assert yaw[3] - start_yaw[3] > 0.05, (yaw, start_yaw)
        before_time = chassis.time.clone()
        before_output = chassis.output.clone()
        base._reset_idx(torch.tensor([1], device=base.device))
        torch.testing.assert_close(chassis.time[[0, 2, 3]], before_time[[0, 2, 3]])
        torch.testing.assert_close(chassis.output[[0, 2, 3]], before_output[[0, 2, 3]])
        assert chassis.time[1] == 0 and chassis.enabled[1] == 0
        for _ in range(50):
            chassis.submit(torch.zeros_like(command))
            env.step(action)
        assert chassis.output[:, 4:].abs().max() < 1e-5
        print(
            json.dumps({
                "backend": cli.control_backend,
                "num_envs": 4,
                "motion_and_reset": "passed",
                "displacement": displacement.cpu().tolist(),
                "yaw_delta": (yaw - start_yaw).cpu().tolist(),
            })
        )


if __name__ == "__main__":
    main()
