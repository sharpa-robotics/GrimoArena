# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Check force-only tactile capture and reset without starting a simulation."""

import torch
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from sharpa_d01.interface.simulator_interface import D01SimulatorInterface
from sharpa_d01.tactile.config import load_tactile_config, make_tactile_observation_cfg
from sharpa_d01.tactile.contact import read_tactile_force6d
from sharpa_d01.tactile.manager import TactileManager
from sharpa_d01.tests.test_simulator_interface import FakeEnv


def test_batched_wrenches_match_individual_rotations_in_each_environment():
    import warp as wp
    from isaaclab.utils.math import quat_apply_inverse

    wp.init()
    generator = torch.Generator().manual_seed(21)

    def rotations(shape):
        return torch.nn.functional.normalize(torch.randn(*shape, 4, generator=generator), dim=-1)

    q_W_DP = rotations((3, 2))
    q_DP_S = rotations((2,))
    body_q = wp.from_torch(torch.cat((torch.zeros(3, 2, 3), q_W_DP), dim=-1).reshape(-1, 7), dtype=wp.transform)
    body_ids = torch.arange(6).view(3, 2)
    scene, sites = {}, {}
    expected = []
    for finger, count in enumerate((1, 4)):
        matrix = torch.randn(3, 2, count, 3, generator=generator)
        name = str(finger)
        scene[f"tactile_{name}"] = SimpleNamespace(data=SimpleNamespace(force_matrix_w=SimpleNamespace(torch=matrix)))
        sites[name] = {"q_DP_S": q_DP_S[finger].tolist()}
        force_DP = quat_apply_inverse(q_W_DP[:, finger], matrix.sum(dim=(1, 2)))
        expected.append(quat_apply_inverse(q_DP_S[finger], force_DP))
    cfg = SimpleNamespace(sites=sites)
    wrench = read_tactile_force6d(scene, cfg, body_ids, body_q, q_DP_S=q_DP_S)
    assert torch.equal(wrench, read_tactile_force6d(scene, cfg, wp.from_torch(body_ids.int()), body_q))
    torch.testing.assert_close(wrench[..., :3], torch.stack(expected, dim=1), atol=0, rtol=0)
    assert torch.equal(wrench[..., 3:], torch.zeros_like(wrench[..., 3:]))


def make_manager(deform_enabled, num_envs=1):
    cfg = load_tactile_config()
    cfg.deform_enabled = deform_enabled
    cfg.sites = {"right_thumb": cfg.sites["right_thumb"]}
    env = FakeEnv()
    env.num_envs = num_envs
    sensor = Mock(device="cpu", names=tuple(cfg.sites), metadata={})
    sensor.scene = {"tactile_right_thumb": Mock()}
    sensor.read_force6d.return_value = torch.tensor([[[1.0, 2.0, 3.0, 0.0, 0.0, 0.0]]])
    height = 240 // cfg.resolution_step
    sensor.sample_maps.return_value = {
        "image": torch.ones((1, 1, height, height), dtype=torch.uint8),
        "deform3": torch.ones((1, 1, height, height, 3), dtype=torch.uint8),
        "normal_distance_m": torch.ones((1, 1, height, height)),
        "surface_contact_mask": torch.ones((1, 1, height, height), dtype=torch.bool),
    }
    sensor.to_reference_frame.side_effect = lambda time_s, data: {"time_s": time_s}
    with patch("sharpa_d01.tactile.manager.TactileSensor.from_env", return_value=sensor):
        env.d01_tactile_manager = TactileManager(cfg, env)
    return env, sensor


def test_geometry_frames_survive_full_updates_and_partial_reset():
    env, sensor = make_manager(True, num_envs=2)
    manager = env.d01_tactile_manager
    value = 0

    def sample(active):
        nonlocal value
        value += 1
        assert active.tolist() == ([False, True] if value == 2 else [True, True])
        shape = (2, 1, 2, 2)
        return {
            "image": torch.full(shape, value, dtype=torch.uint8),
            "deform3": torch.full((*shape, 3), value, dtype=torch.uint8),
            "normal_distance_m": torch.full(shape, float(value)),
            "surface_contact_mask": torch.full(shape, value % 2 == 1, dtype=torch.bool),
        }

    sensor.sample_maps.side_effect = sample
    manager._capture_if_due(0.04)
    first = dict(manager.data)
    manager.reset([1], time_s=0.04)
    assert manager.data["deform3"][1].eq(torch.tensor([128, 128, 64])).all()
    assert manager.data["deform3"][0].eq(1).all()
    manager._capture_if_due(0.05)
    partial = dict(manager.data)
    manager._capture_if_due(0.08)
    assert sensor.sample_maps.call_count == 3
    for key in ("image", "deform3", "normal_distance_m", "surface_contact_mask", "geometry_time_s"):
        torch.testing.assert_close(first[key][0], first[key][1])
        torch.testing.assert_close(partial[key][0], first[key][0])
    assert first["image"].eq(1).all() and first["surface_contact_mask"].all()
    assert partial["image"][1].eq(2).all() and not partial["surface_contact_mask"][1].any()
    assert partial["deform3"][1].eq(2).all()
    assert partial["normal_distance_m"][1].eq(2).all()
    assert partial["geometry_time_s"].flatten().tolist() == [0.04, 0.05]
    assert manager.data["image"].eq(3).all() and manager.data["geometry_time_s"].eq(0.08).all()


@pytest.mark.parametrize("deform_enabled", [False, True])
def test_force_sampling_survives_reset_without_deform_work(deform_enabled):
    env, sensor = make_manager(deform_enabled)
    manager = env.d01_tactile_manager
    observations = make_tactile_observation_cfg(manager.tactile_cfg)
    assert hasattr(observations, "image") == deform_enabled
    assert hasattr(observations, "deform3") == deform_enabled
    if deform_enabled:
        assert manager.data["deform3"].shape == (1, 1, 60, 60, 3)
        assert manager.data["deform3"].eq(torch.tensor([128, 128, 64])).all()
    for step in range(1, 5):
        manager.update(step)
        manager.update(step)
    assert sensor.read_force6d.call_count == 4
    torch.testing.assert_close(manager.data["force6d"], sensor.read_force6d.return_value)
    previous_force = manager.data["force6d"]
    manager.reset(time_s=0.04)
    assert manager.data["force6d"].count_nonzero() == 0
    assert previous_force.count_nonzero() == 3
    manager.update(4)
    assert manager.data["force6d"].count_nonzero() == 0
    assert manager.data["force_time_s"].item() == -1
    manager.update(5)
    torch.testing.assert_close(manager.data["force6d"], sensor.read_force6d.return_value)
    assert manager.data["force_time_s"].item() == 0.05
    if deform_enabled:
        assert sensor.sample_maps.called
        assert manager.capture_count > 0
    else:
        sensor.sample_maps.assert_not_called()
        sensor.to_reference_frame.assert_not_called()
        assert manager.capture_count == 0
        assert set(manager.data) == {"force6d", "force_time_s"}


def test_force_only_tactile_frames_have_no_deform():
    env, sensor = make_manager(False)
    manager = env.d01_tactile_manager
    interface = D01SimulatorInterface(env)
    actions, _ = interface.build_step_actions()
    env.step(actions)
    manager.update(env.common_step_counter)
    sensor.read_force6d.assert_called_once()
    frame = interface.get_tactile()[0]["right_thumb"]
    assert frame.deform is None and frame.geometry_step is None
    assert frame.deform3 is None
    torch.testing.assert_close(frame.force6d, manager.data["force6d"][0, 0])
    assert frame.force_step == 1
    sensor.sample_maps.assert_not_called()


def test_pad_contact_reduction_filters_shapes_and_preserves_side_and_friction():
    import warp as wp

    from sharpa_d01.tactile.contact import _sum_pad_contacts

    wp.init()

    def indices(values):
        return wp.array(values, dtype=int, device="cpu")

    # Shapes 0 and 1 are fragments on one pad, shape 2 belongs to the other pad,
    # shape 3 is a permitted target and shape 4 is outside the filter.
    a = indices([0, 3, 3, 0, 2, -1, 2])
    b = indices([3, 1, 2, 4, 0, 2, 3])
    f = wp.array([(1, 2, 3, 7, 8, 9)] * 7, dtype=wp.spatial_vector, device="cpu")
    forces = wp.zeros(2, dtype=wp.vec3, device="cpu")
    wp.launch(
        _sum_pad_contacts,
        dim=7,
        inputs=[
            indices([6]),
            a,
            b,
            f,
            indices([0, 0, 1, -1, -1]),
            wp.array([False] * 3 + [True, False], dtype=bool, device="cpu"),
        ],
        outputs=[forces],
        device="cpu",
    )
    torch.testing.assert_close(wp.to_torch(forces), torch.tensor([[0.0, 0.0, 0.0], [-1.0, -2.0, -3.0]]))
