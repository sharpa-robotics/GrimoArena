# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Reset events scoped to the D01 scene entity."""


def reset_robot_state(env, env_ids, asset_name: str = "robot", reset_root: bool = True) -> None:
    """Restore only the selected robot instances to their configured root and joint defaults."""
    if env_ids is None:
        env_ids = slice(None)
    robot = env.scene[asset_name]
    if reset_root:
        root_state = robot.data.default_root_state.torch[env_ids].clone()
        root_state[:, :3] += env.scene.env_origins[env_ids]
        robot.write_root_pose_to_sim(root_state[:, :7], env_ids=env_ids)
        robot.write_root_velocity_to_sim(root_state[:, 7:], env_ids=env_ids)
    robot.write_joint_state_to_sim(
        robot.data.default_joint_pos.torch[env_ids].clone(),
        robot.data.default_joint_vel.torch[env_ids].clone(),
        env_ids=env_ids,
    )

    stream = getattr(env, "d01_camera_stream", None)
    if stream is not None:
        stream.invalidate()
