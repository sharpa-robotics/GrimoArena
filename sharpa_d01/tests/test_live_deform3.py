# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Exercise live TacMap sampling on flat pads and moving plates with CPU Warp."""

import numpy as np
import torch
from unittest.mock import patch

import newton
import warp as wp

from sharpa_d01.tactile.config import load_tactile_config
from sharpa_d01.tactile.sensor import TactileMaps, TactileSensor


def _flat_pad_sensor(num_envs, *, calibrated=True, deform_enabled=True, static_plate_x_W=None):
    """Place a flat thumb above a movable or fixed plate in each overlapping environment."""
    cfg = load_tactile_config()
    cfg.deform_enabled = deform_enabled
    if not calibrated:
        cfg.calibrated_profiles = {}
    cfg.sites = {"left_thumb": dict(cfg.sites["left_thumb"], q_DP_S=[0, 0, 0, 1])}
    builder = newton.ModelBuilder()
    plates = []
    for env in range(num_envs):
        root = f"/World/envs/env_{env}"
        pad = builder.add_body()
        builder.add_shape_box(
            pad,
            hx=0.01,
            hy=0.01,
            hz=0.001,
            label=f"{root}/Robot/hand/left_thumb_DP/PreciseCollisions/elastomer",
        )
        if static_plate_x_W is None:
            plate = builder.add_body()
            T_B_G = wp.transform_identity()
        else:
            plate = -1
            T_B_G = wp.transform(wp.vec3(static_plate_x_W, 0, -0.002), wp.quat_identity())
        builder.add_shape_box(plate, hx=0.02, hy=0.02, hz=0.002, label=f"{root}/plate", xform=T_B_G)
        plates.append(plate)
    model = builder.finalize(device="cpu")
    state = model.state()
    # Rays point into the pad from its lower face at z = -1 mm.
    x_S, y_S = np.mgrid[-0.005:0.005:60j, -0.005:0.005:60j]
    points_S = np.stack((x_S, y_S, np.zeros_like(x_S)), axis=-1).reshape(-1, 3).astype(np.float32)
    normals_S = np.zeros_like(points_S)
    normals_S[:, 2] = 1
    valid = np.ones(len(points_S), dtype=bool)
    clearance = np.zeros(len(points_S), dtype=np.float32)
    maps = {"TH": (points_S, normals_S, valid, clearance)}
    with patch("sharpa_d01.tactile.taxel_surface.load_tactile_surface_maps", return_value=(maps, "test", "flat")):
        sensor = TactileSensor(model, lambda: state, None, cfg, num_envs)
    return sensor, wp.to_torch(state.body_q), plates


def test_stationary_pad_far_from_world_origin_has_no_shear():
    sensor, body_q, _ = _flat_pad_sensor(1, static_plate_x_W=50.0)
    body_q[0, 0] = 50.0
    active = torch.ones(1, dtype=torch.bool)
    for _ in range(2):
        maps = sensor.sample_maps(active)
        assert maps["surface_contact_mask"].all()
        assert maps["deform3"][..., :2].eq(128).all()
    body_q[0, 0] += 0.00035
    assert sensor.sample_maps(active)["deform3"][..., 0].lt(128).all()


def test_legacy_calibration_keeps_the_same_depth_and_grayscale():
    active = torch.ones(1, dtype=torch.bool)
    sensor, body_q, (plate,) = _flat_pad_sensor(1, calibrated=False)
    body_q[plate, 2] = -0.002
    legacy = sensor.sample_maps(active)
    assert "deform3" not in legacy and "deform3" not in sensor.tactile_cfg.observation_fields
    sensor, body_q, (plate,) = _flat_pad_sensor(1)
    body_q[plate, 2] = -0.002
    live = sensor.sample_maps(active)
    for key in ("normal_distance_m", "surface_contact_mask", "image"):
        torch.testing.assert_close(live[key], legacy[key])


def test_maps_use_supplied_poses_and_preserve_previous_sample():
    sensor, body_q, (plate,) = _flat_pad_sensor(1)
    maps = TactileMaps(sensor.surface, sensor.raycast, sensor.tactile_cfg)
    active = torch.ones(1, dtype=torch.bool)
    body_q[plate, 2] = -0.004  # The live plate is clear of the pad.
    pressed_q = wp.clone(sensor.get_state().body_q)
    wp.to_torch(pressed_q)[plate, 2] = -0.002

    pressed = maps.compute(pressed_q, active)
    depth, xyz = pressed["normal_distance_m"].clone(), pressed["deform3"].clone()
    assert depth.gt(0).all() and xyz[..., 2].gt(64).all()
    released = maps.compute(sensor.get_state().body_q, active)
    assert released["normal_distance_m"].eq(0).all()
    assert released["deform3"].eq(torch.tensor([128, 128, 64])).all()
    assert torch.equal(pressed["normal_distance_m"], depth)
    assert torch.equal(pressed["deform3"], xyz)


def test_deform3_partial_reset_preserves_other_environments_contact():
    sensor, body_q, plates = _flat_pad_sensor(2)
    active = torch.ones(2, dtype=torch.bool)
    body_q[plates, 2] = -0.002
    pressed = sensor.sample_maps(active)["deform3"]
    body_q[plates, 0] = torch.tensor([0.00035, -0.00035])
    moved = sensor.sample_maps(active)["deform3"]
    assert (moved[0, ..., 0] > 128).all() and (moved[1, ..., 0] < 128).all()
    with patch.object(sensor, "reset_forces") as reset_forces:
        sensor.reset([1])
        reset_forces.assert_called_once_with([1])
    sensor.sample_maps(torch.tensor([False, True]))
    after_reset = sensor.sample_maps(active)["deform3"]
    torch.testing.assert_close(after_reset[0], moved[0])
    torch.testing.assert_close(after_reset[1], pressed[1])
