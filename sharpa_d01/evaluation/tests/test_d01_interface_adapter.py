# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""CPU test of the D01 ObsFrame / ActionFrame conversion with a stand-in environment."""

import numpy as np
import torch
from types import SimpleNamespace

import pytest

from sharpa_d01.evaluation.d01_interface_adapter import CAMERA_SOURCES, D01InterfaceAdapter
from sharpa_d01.robot.joints import ACTION_NAMES, ALL_JOINTS, PARK_JOINTS
from sharpa_policy_protocol.frames import validate_obs_frame
from sharpa_policy_protocol.spec import CORE, D01, MOBILE_TACTILE


class _Robot:
    def __init__(self, num_envs):
        default = torch.arange(len(ALL_JOINTS), dtype=torch.float32).repeat(num_envs, 1) / 100
        self.data = SimpleNamespace(default_joint_pos=SimpleNamespace(torch=default))

    def find_joints(self, names, preserve_order=True):
        return [ALL_JOINTS.index(name) for name in names], list(names)


def _env(num_envs):
    base = SimpleNamespace(scene={"robot": _Robot(num_envs)}, num_envs=num_envs, device="cpu")
    return SimpleNamespace(unwrapped=base)


def _mobile_env(num_envs):
    env = _env(num_envs)
    env.unwrapped.d01_chassis = object()
    zero = SimpleNamespace(torch=torch.zeros(num_envs, 3))
    env.unwrapped.scene["robot"].data.root_link_lin_vel_b = zero
    env.unwrapped.scene["robot"].data.root_link_ang_vel_b = zero
    return env


def test_adapter_maps_joints_cameras_and_fixed_targets():
    num_envs = 2
    adapter = D01InterfaceAdapter(_env(num_envs), CORE)
    positions = torch.arange(len(ALL_JOINTS), dtype=torch.float32).repeat(num_envs, 1)
    positions[1] += 1000
    velocities = torch.zeros_like(positions)
    cameras = {}
    for key, source in CAMERA_SOURCES.items():
        camera = D01.camera(key)
        cameras[source] = torch.full((num_envs, camera.height, camera.width, 3), 7, dtype=torch.uint8)
    observation = {"proprio": torch.cat([positions, velocities], dim=1), "cameras": cameras}

    frames = adapter.obs_frames(observation, "pick")
    assert [frame["env_idx"] for frame in frames] == [0, 1]
    for frame in frames:
        validate_obs_frame(frame, CORE, D01)
    neck = ALL_JOINTS.index("neck_joint_3")
    assert frames[1]["state"]["torso_joint_state"][-1] == neck + 1000
    assert frames[0]["state"]["left_ee_joint_state"][0] == ALL_JOINTS.index("left_thumb_CMC_FE")

    targets = [{key: frame["state"][key] + 0.5 for key in CORE.part_keys} for frame in frames]
    actions = adapter.actions_to_tensor(targets)
    assert actions.shape == (num_envs, len(ACTION_NAMES))
    right_index = ALL_JOINTS.index("right_index_PIP")
    np.testing.assert_allclose(actions[1, ACTION_NAMES.index("right_index_PIP")].item(), right_index + 1000.5)
    park = PARK_JOINTS[0]
    np.testing.assert_allclose(actions[0, ACTION_NAMES.index(park)].item(), ALL_JOINTS.index(park) / 100, rtol=1e-6)
    assert torch.all(actions[:, -4:] == 0), "Wheel velocities stay zero on the core track"


def _tactile_observation(num_envs):
    positions = torch.zeros(num_envs, len(ALL_JOINTS))
    cameras = {}
    for key, source in CAMERA_SOURCES.items():
        camera = D01.camera(key)
        cameras[source] = torch.zeros((num_envs, camera.height, camera.width, 3), dtype=torch.uint8)
    force6d = torch.arange(num_envs * 10 * 6, dtype=torch.float32).reshape(num_envs, 10, 6)
    return {
        "proprio": torch.cat([positions, positions], dim=1),
        "cameras": cameras,
        "tactile": {"force6d": force6d},
    }


@pytest.mark.parametrize("flatten", [False, True])
def test_adapter_passes_tactile_force_and_torque_in_sensor_order(flatten):
    num_envs = 2
    adapter = D01InterfaceAdapter(_mobile_env(num_envs), MOBILE_TACTILE)
    observation = _tactile_observation(num_envs)
    force6d = observation["tactile"]["force6d"].double()
    observation["tactile"]["force6d"] = force6d.flatten(1) if flatten else force6d
    observation["tactile"]["deform3"] = torch.zeros(num_envs, 10, 60, 60, 3, dtype=torch.uint8)
    frames = adapter.obs_frames(observation, "pick")
    for frame in frames:
        validate_obs_frame(frame, MOBILE_TACTILE, D01)
        assert "tactile_deform3" not in frame and "tactile_image" not in frame
        assert frame["tactile"]["right_thumb"].dtype == np.float32
    # Sensor 6 is the right thumb; its torque follows its force.
    np.testing.assert_array_equal(frames[1]["tactile"]["right_thumb"], force6d[1, 5].numpy())
    assert MOBILE_TACTILE.tactile_keys[5] == "right_thumb"


@pytest.mark.parametrize("shape", [(2, 6, 10), (10, 2, 6)])
def test_adapter_rejects_misordered_force6d(shape):
    observation = _tactile_observation(2)
    observation["tactile"]["force6d"] = observation["tactile"]["force6d"].reshape(shape)
    with pytest.raises(AssertionError, match="force6d"):
        D01InterfaceAdapter(_mobile_env(2), MOBILE_TACTILE).obs_frames(observation, "pick")


def test_adapter_passes_tactile_deform3_per_environment_and_fingertip_only_on_tactile_tracks():
    num_envs = 2
    observation = _tactile_observation(num_envs)
    maps = torch.arange(num_envs * 10 * 3, dtype=torch.uint8).reshape(num_envs, 10, 1, 1, 3)
    observation["tactile"]["deform3"] = maps.expand(-1, -1, 60, 60, -1)
    observation["tactile"]["image"] = torch.zeros(num_envs, 10, 60, 60, dtype=torch.uint8)

    inputs = ("force", "deform3")
    frames = D01InterfaceAdapter(_mobile_env(num_envs), MOBILE_TACTILE, inputs).obs_frames(observation, "pick")
    for env_idx, frame in enumerate(frames):
        validate_obs_frame(frame, MOBILE_TACTILE, D01, inputs)
        assert "deform3" not in frame and "tactile_image" not in frame
        for sensor_idx, key in enumerate(MOBILE_TACTILE.tactile_keys):
            force6d = observation["tactile"]["force6d"][env_idx, sensor_idx]
            np.testing.assert_array_equal(frame["tactile"][key], force6d.numpy())
            expected = observation["tactile"]["deform3"][env_idx, sensor_idx]
            np.testing.assert_array_equal(frame["tactile_deform3"][key], expected.numpy())

    core_frames = D01InterfaceAdapter(_env(num_envs), CORE, inputs).obs_frames(observation, "pick")
    for frame in core_frames:
        assert "tactile_deform3" not in frame and "tactile" not in frame


def test_adapter_sends_only_the_grayscale_image_to_gray_policies():
    observation = _tactile_observation(2)
    observation["tactile"]["deform3"] = torch.zeros(2, 10, 60, 60, 3, dtype=torch.uint8)
    adapter = D01InterfaceAdapter(_mobile_env(2), MOBILE_TACTILE, ("gray",))
    with pytest.raises(RuntimeError, match="tactile_image"):
        adapter.obs_frames(observation, "pick")
    observation["tactile"]["image"] = (
        torch.arange(2 * 10, dtype=torch.uint8).reshape(2, 10, 1, 1).expand(-1, -1, 60, 60)
    )
    for env_idx, frame in enumerate(adapter.obs_frames(observation, "pick")):
        validate_obs_frame(frame, MOBILE_TACTILE, D01, ("gray",))
        assert "tactile" not in frame and "tactile_deform3" not in frame
        np.testing.assert_array_equal(frame["tactile_image"]["right_thumb"], np.full((60, 60), env_idx * 10 + 5))


@pytest.mark.parametrize("shape,dtype", [((1, 10, 60, 60), torch.uint8), ((1, 10, 60, 60, 3), torch.float32)])
def test_adapter_rejects_invalid_tactile_deform3(shape, dtype):
    observation = _tactile_observation(1)
    observation["tactile"]["deform3"] = torch.zeros(shape, dtype=dtype)
    with pytest.raises(AssertionError, match="tactile_deform3"):
        D01InterfaceAdapter(_mobile_env(1), MOBILE_TACTILE, ("deform3",)).obs_frames(observation, "pick")


def test_mobile_stereo_exposes_only_fixed_calibration_and_rgb():
    from sharpa_d01.camera.cameras import HeadCamera
    from sharpa_policy_protocol import codec
    from sharpa_policy_protocol.spec import MOBILE, MOBILE_STEREO, MOBILE_STEREO_TACTILE

    env = _env(2)
    env.unwrapped.d01_chassis = object()
    zero = SimpleNamespace(torch=torch.zeros(2, 3))
    env.unwrapped.scene["robot"].data.root_link_lin_vel_b = zero
    env.unwrapped.scene["robot"].data.root_link_ang_vel_b = zero
    head = HeadCamera()
    head.config["image_size"] = [640, 480]
    for side in ("left", "right"):
        source = head.config[side]
        _, _, fx, fy, cx, cy = head.scale_intrinsics_to_image_size(side)
        lens = dict(zip(("k1", "k2", "p1", "p2", "k3"), source["distortion_coefficients"]))
        cfg = SimpleNamespace(
            prim_path="neck/" + side,
            renderer_cfg=SimpleNamespace(async_rendering=False),
            offset=SimpleNamespace(pos=source["translation_m"], rot=source["quaternion_xyzw"], convention="ros"),
            spawn=SimpleNamespace(distortion=SimpleNamespace(fx=fx, fy=fy, cx=cx, cy=cy, **lens)),
        )
        env.unwrapped.scene["head_camera_" + side] = SimpleNamespace(cfg=cfg)
    cameras = {}
    for i, (key, source) in enumerate(CAMERA_SOURCES.items()):
        c = D01.camera(key)
        cameras[source] = torch.full((2, c.height, c.width, 3), i, dtype=torch.uint8)
    obs = {
        "proprio": torch.zeros(2, 2 * len(ALL_JOINTS)),
        "cameras": cameras,
        "secret": "private scene",
        "tactile": {"force6d": torch.zeros(2, 10, 6)},
    }
    agent_inputs = ("force", "deform3")
    with pytest.raises(RuntimeError, match="deform3"):
        D01InterfaceAdapter(env, MOBILE_STEREO_TACTILE, agent_inputs).obs_frames(obs, "pick")
    obs["tactile"]["deform3"] = torch.zeros(2, 10, 60, 60, 3, dtype=torch.uint8)
    for track in (MOBILE, MOBILE_STEREO, MOBILE_STEREO_TACTILE):
        frames = D01InterfaceAdapter(env, track, agent_inputs).obs_frames(obs, "pick")
        for frame in frames:
            frame = codec.obs_frame_from_wire(codec.unpack(codec.pack(codec.obs_frame_to_wire(frame))))
            validate_obs_frame(frame, track, D01, agent_inputs)
            assert set(frame["vision"]) == set(track.camera_keys)
            assert ("tactile" in frame) == ("tactile_deform3" in frame) == bool(track.tactile_keys)
            if track in (MOBILE_STEREO, MOBILE_STEREO_TACTILE):
                cal = frame["stereo_calibration"]
                assert -0.063 < cal["t_right_left_m"][0] < -0.060
                np.testing.assert_allclose(cal["K_left"][0, 0], head.scale_intrinsics_to_image_size("left")[2])
                np.testing.assert_allclose(cal["R_right_left"].T @ cal["R_right_left"], np.eye(3), atol=1e-9)
                assert (
                    frame["vision"]["cam_head_right"]["color"][0, 0, 0] != frame["vision"]["cam_head"]["color"][0, 0, 0]
                )
                with pytest.raises(AssertionError):
                    validate_obs_frame({**frame, "world_pose": np.eye(4)}, track, D01, agent_inputs)
            else:
                assert "stereo_calibration" not in frame
