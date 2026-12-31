# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Conversion between the D01 Arena environment and benchmark ObsFrames / ActionFrames."""

from __future__ import annotations

import numpy as np
import torch

from sharpa_d01.robot.joints import ACTION_NAMES, ALL_JOINTS, PARK_JOINTS
from sharpa_policy_protocol.frames import TACTILE_DEFORM3_SHAPE, TACTILE_IMAGE_SHAPE, make_obs_frame
from sharpa_policy_protocol.spec import (
    BASE,
    CAM_HEAD,
    CAM_HEAD_RIGHT,
    CAM_LEFT_WRIST,
    CAM_RIGHT_WRIST,
    D01,
    TACTILE_INPUTS,
    InterfaceSpec,
)

# D01 scene camera that provides each benchmark camera key.
CAMERA_SOURCES = {
    CAM_HEAD: "head_camera_left",
    CAM_HEAD_RIGHT: "head_camera_right",
    CAM_LEFT_WRIST: "wrist_camera_left",
    CAM_RIGHT_WRIST: "wrist_camera_right",
}


class D01InterfaceAdapter:
    """Build ObsFrames from D01 observations and write ActionFrames into the 79-dimensional D01 action.

    Joints outside the interface keep fixed targets: park joints hold their default positions and the
    wheel velocities are zero. On tracks with the base, the measured base velocity is that of the root link
    origin in the root link frame, [vx, vy, wz], as the recordings' ``chassis/vel``, and the commanded base
    velocity goes to the environment's chassis controller, which then drives the steering and wheels.
    On tactile tracks each ObsFrame carries exactly the fingertip inputs in ``tactile_inputs``.
    """

    def __init__(self, env, interface: InterfaceSpec, tactile_inputs: tuple[str, ...] = ("force",)):
        base = env.unwrapped
        robot = base.scene["robot"]
        self.interface = interface
        self.tactile_inputs = tactile_inputs
        """Fingertip inputs sent on tactile tracks, from ``TACTILE_INPUTS``; set from the policy's handshake."""
        self.num_envs = base.num_envs
        self.device = base.device
        self.stereo_calibration = None
        if CAM_HEAD_RIGHT in interface.camera_keys:
            from sharpa_d01.camera.cameras import stereo_calibration

            self.stereo_calibration = stereo_calibration(
                base.scene["head_camera_left"].cfg, base.scene["head_camera_right"].cfg
            )
        self._robot = robot
        self._chassis = None
        if BASE in interface.part_keys:
            self._chassis = getattr(base, "d01_chassis", None)
            assert (
                self._chassis is not None
            ), f"Track {interface.track!r} commands the base; build the environment with chassis_control=true"
            assert interface.part_keys[-1] == BASE, "The base velocity must follow the joints"
        joint_keys = [key for key in interface.part_keys if key != BASE]
        joint_names = [name for key in joint_keys for name in D01.part(key).joint_names]
        observation_index = {name: index for index, name in enumerate(ALL_JOINTS)}
        action_index = {name: index for index, name in enumerate(ACTION_NAMES)}
        self._state_columns = np.array([observation_index[name] for name in joint_names])
        self._action_columns = torch.tensor([action_index[name] for name in joint_names], device=self.device)
        self._park_columns = torch.tensor([action_index[name] for name in PARK_JOINTS], device=self.device)
        park_indices, park_names = robot.find_joints(PARK_JOINTS, preserve_order=True)
        assert list(park_names) == list(PARK_JOINTS), "Park joint order differs from the D01 definition"
        self._park_targets = robot.data.default_joint_pos.torch[:, park_indices].clone()

    def obs_frames(self, observation: dict, instruction: str) -> list[dict]:
        """Return one ObsFrame per environment from the ``proprio``, ``cameras`` and ``tactile`` groups."""
        assert "cameras" in observation, "The benchmark interface requires enable_cameras=true"
        # The proprio group concatenates joint positions then velocities, both in ALL_JOINTS order.
        positions = observation["proprio"][:, : len(ALL_JOINTS)].detach().cpu().numpy()
        vector = positions[:, self._state_columns]
        if self._chassis is not None:
            vector = np.concatenate([vector, self._measured_base_velocity()], axis=1)
        states = self.interface.split(vector, D01)
        images = {}
        for key in self.interface.camera_keys:
            rgb = observation["cameras"][CAMERA_SOURCES[key]].detach()
            assert rgb.dtype == torch.uint8 and rgb.shape[-1] == 3, f"{key} must be RGB uint8, got {rgb.shape}"
            images[key] = rgb.cpu().numpy()
        force6d_batch = None
        deform3_batch = None
        image_batch = None
        if self.interface.tactile_keys:
            assert "tactile" in observation, f"Track {self.interface.track!r} requires enable_tactile=true"
            assert self.tactile_inputs, f"Track {self.interface.track!r} needs at least one tactile input"
            assert set(self.tactile_inputs) <= set(TACTILE_INPUTS), f"Unknown tactile inputs {self.tactile_inputs}"
            tactile_obs = observation["tactile"]
            batch_shape = (self.num_envs, len(self.interface.tactile_keys))
            if "force" in self.tactile_inputs:
                force6d = tactile_obs["force6d"]
                if force6d.shape == (self.num_envs, self.interface.tactile_dim(D01)):
                    force6d = force6d.view(*batch_shape, 6)
                force_shape = (*batch_shape, 6)
                assert force6d.shape == force_shape, f"force6d must be {force_shape}, got {force6d.shape}"
                force6d_batch = force6d.detach().cpu().numpy()
            if "deform3" in self.tactile_inputs:
                deform3_batch = self._tactile_maps(tactile_obs, "deform3", (*batch_shape, *TACTILE_DEFORM3_SHAPE))
            if "gray" in self.tactile_inputs:
                image_batch = self._tactile_maps(tactile_obs, "image", (*batch_shape, *TACTILE_IMAGE_SHAPE))
        frames = []
        for env_idx in range(self.num_envs):
            frames.append(
                make_obs_frame(
                    env_idx,
                    instruction,
                    {key: image[env_idx] for key, image in images.items()},
                    {key: value[env_idx] for key, value in states.items()},
                    tactile=self._readings_by_fingertip(force6d_batch, env_idx),
                    tactile_deform3=self._readings_by_fingertip(deform3_batch, env_idx),
                    tactile_image=self._readings_by_fingertip(image_batch, env_idx),
                )
            )
            if self.stereo_calibration is not None:
                frames[-1]["stereo_calibration"] = self.stereo_calibration
        return frames

    def _tactile_maps(self, tactile_obs: dict, key: str, shape: tuple[int, ...]) -> np.ndarray:
        """Return the ``(num_envs, sensors, ...)`` uint8 fingertip maps stored under ``key`` of the tactile group."""
        if key not in tactile_obs:
            raise RuntimeError(f"The policy reads tactile_{key}; enable fingertip deformation (no_deform=false)")
        maps = tactile_obs[key]
        assert (
            maps.dtype == torch.uint8 and maps.shape == shape
        ), f"tactile_{key} must be {shape} uint8, got {maps.shape} {maps.dtype}"
        return maps.detach().cpu().numpy()

    def _readings_by_fingertip(self, batch: np.ndarray | None, env_idx: int) -> dict[str, np.ndarray] | None:
        """Key one environment's readings by fingertip in D01 sensor order."""
        if batch is None:
            return None
        return dict(zip(self.interface.tactile_keys, batch[env_idx], strict=True))

    def _measured_base_velocity(self) -> np.ndarray:
        """Return the root link origin's velocity in the root link frame, ``(num_envs, 3)`` [vx, vy, wz]."""
        data = self._robot.data
        linear = data.root_link_lin_vel_b.torch[:, :2]
        angular = data.root_link_ang_vel_b.torch[:, 2:3]
        return torch.cat([linear, angular], dim=1).detach().cpu().numpy()

    def actions_to_tensor(self, frames: list[dict]) -> torch.Tensor:
        """Write one ActionFrame per environment into a ``(num_envs, 79)`` D01 action tensor.

        On tracks with the base, the base velocity commands are submitted to the chassis controller instead.
        """
        assert len(frames) == self.num_envs, f"Expected {self.num_envs} ActionFrames, got {len(frames)}"
        targets = np.stack([self.interface.concat(frame, D01) for frame in frames])
        assert np.isfinite(targets).all(), "Policy returned non-finite targets"
        joint_targets = targets[:, : len(self._action_columns)]
        actions = torch.zeros((self.num_envs, len(ACTION_NAMES)), dtype=torch.float32, device=self.device)
        actions[:, self._park_columns] = self._park_targets
        actions[:, self._action_columns] = torch.from_numpy(joint_targets).to(self.device)
        if self._chassis is not None:
            commands = torch.from_numpy(targets[:, len(self._action_columns) :].astype(np.float32))
            self._chassis.submit(commands.to(self.device))
        return actions
