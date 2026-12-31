# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Bounded native checks; run in a fresh process with the robot configuration."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from sharpa_d01.runtime import assert_no_kit, launch_d01


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot_usd")
    parser.add_argument("--robot_config")
    # A Grimo scene places the robot itself; the empty ground keeps the robot_config start pose checked below.
    parser.add_argument("--scene_config", default=str(Path(__file__).parents[1] / "control/fixtures/ground_only.json"))
    cli = parser.parse_args()
    import torch
    from scipy.spatial.transform import Rotation

    from sharpa_d01.config import asset_path, load_robot_config, read_joint_parameters
    from sharpa_d01.robot.joints import ALL_JOINTS, POSITION_JOINTS

    config = load_robot_config(cli.robot_config)
    usd_parameters = read_joint_parameters(asset_path(cli.robot_usd, config))
    args = SimpleNamespace(
        viz="none",
        window_width=800,
        window_height=600,
        robot_config=cli.robot_config,
        device="cuda:0",
        robot_usd=cli.robot_usd,
        num_envs=2,
        env_spacing=10.0,
        seed=42,
        scene_config=cli.scene_config,
    )
    with launch_d01(args) as env:
        from sharpa_d01.examples.policy import WholeBodyPolicy, WholeBodyPolicyCfg

        base = env.unwrapped
        robot = base.scene["robot"]
        observation, _ = env.reset()
        all_ids, names = robot.find_joints(ALL_JOINTS, preserve_order=True)
        assert names == ALL_JOINTS
        position_ids, _ = robot.find_joints(POSITION_JOINTS, preserve_order=True)
        assert env.action_space.shape == (2, 79)
        assert observation["proprio"].shape == (2, 158)
        assert not robot.is_fixed_base
        assert base.cfg.sim.dt == config.physics.dt
        assert base.cfg.decimation == config.physics.decimation
        for actual, values in (
            (robot.data.joint_stiffness.torch, config.control.kp),
            (robot.data.joint_damping.torch, config.control.kd),
            (robot.data.default_joint_pos.torch, config.initial_state.joint_pos),
        ):
            expected = torch.tensor([values[name] for name in ALL_JOINTS], device=base.device)
            torch.testing.assert_close(actual[:, all_ids], expected.expand(2, -1))
        expected_effort = torch.tensor(
            [config.control.joint_parameters(name, usd_parameters[name])[2] for name in ALL_JOINTS],
            device=base.device,
        )
        torch.testing.assert_close(robot.data.joint_effort_limits.torch[:, all_ids], expected_effort.expand(2, -1))
        expected_t_E_B = torch.tensor(config.initial_state.t_E_B, device=base.device)
        torch.testing.assert_close(robot.data.default_root_state.torch[:, :3], expected_t_E_B.expand(2, -1))
        # Compare rotations, not raw arrays: JSON uses wxyz and Isaac Lab uses xyzw.
        expected_R_E_B = torch.tensor(
            Rotation.from_quat(config.initial_state.q_E_B, scalar_first=True).as_matrix(),
        )

        def check_root_rotation(q_E_B_xyzw):
            R_E_B = torch.tensor(Rotation.from_quat(q_E_B_xyzw.cpu().numpy()).as_matrix())
            torch.testing.assert_close(R_E_B, expected_R_E_B.expand(len(q_E_B_xyzw), -1, -1))

        check_root_rotation(robot.data.default_root_state.torch[:, 3:7])
        check_root_rotation(robot.data.root_quat_w.torch)
        policy = WholeBodyPolicy(WholeBodyPolicyCfg())
        for _ in range(10):
            action = policy.get_action(env, observation)
            observation, *_ = env.step(action)
        torch.testing.assert_close(observation["proprio"][:, :79], robot.data.joint_pos.torch[:, all_ids])
        torch.testing.assert_close(observation["proprio"][:, 79:], robot.data.joint_vel.torch[:, all_ids])
        positions = base.action_manager.get_term("joint_positions")
        torch.testing.assert_close(positions.raw_actions, action[:, :75])
        torch.testing.assert_close(positions.processed_actions[:, :66], positions.processor.position)
        torch.testing.assert_close(positions.processed_actions[:, 66:], action[:, 66:75])
        assert torch.all(positions.status >= 0)
        torch.testing.assert_close(base.action_manager.get_term("wheel_velocities").processed_actions, action[:, 75:])
        # Exercise actual partial reset writes and per-environment policy clocks.
        base.episode_length_buf[:] = torch.tensor([500, 500], device=base.device)
        before_action = policy.get_action(env, observation).clone()
        before_root = robot.data.root_state_w.torch.clone()
        before_joints = robot.data.joint_pos.torch.clone()
        before_vel = robot.data.joint_vel.torch.clone()
        base._reset_idx(torch.tensor([0], device=base.device))
        check_root_rotation(robot.data.root_quat_w.torch[:1])
        after_action = policy.get_action(env, observation)
        torch.testing.assert_close(after_action[1], before_action[1])
        torch.testing.assert_close(after_action[0, :75], robot.data.default_joint_pos.torch[0, position_ids])
        torch.testing.assert_close(robot.data.root_state_w.torch[1], before_root[1])
        torch.testing.assert_close(robot.data.joint_pos.torch[1], before_joints[1])
        torch.testing.assert_close(robot.data.joint_vel.torch[1], before_vel[1])
        assert base.episode_length_buf.tolist() == [0, 500]
        assert_no_kit()
        print(
            json.dumps({
                "contract": "passed",
                "action_shape": [2, 79],
                "observation_shape": [2, 158],
                "reset_isolation": True,
                "json_parameters_applied": True,
                "kit_loaded": False,
            })
        )


if __name__ == "__main__":
    main()
