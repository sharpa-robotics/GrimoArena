# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Check the fingertip force magnitude limit in live sampling."""

import numpy as np
import torch
from dataclasses import asdict, replace

import pytest

from sharpa_d01.tactile.config import load_tactile_config
from sharpa_d01.tactile.force_clip import clip_force6d, validate_force_clip
from sharpa_d01.tests.test_no_deform import make_manager

# |F| = 100 N along (0.6, 0.8, 0), 30 N along -z, exactly 48 N, and no contact; the torque terms are nonzero.
WRENCHES = [
    [60.0, 80.0, 0.0, 0.1, 0.2, 0.3],
    [0.0, 0.0, -30.0, 0.0, 0.0, 0.0],
    [0.0, 48.0, 0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
]
CLIPPED = [
    [28.8, 38.4, 0.0, 0.1, 0.2, 0.3],
    [0.0, 0.0, -30.0, 0.0, 0.0, 0.0],
    [0.0, 48.0, 0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
]


@pytest.mark.parametrize("as_array", [np.asarray, torch.tensor])
def test_clip_keeps_direction_torque_dtype_and_small_forces(as_array):
    wrench = as_array(np.asarray(WRENCHES, np.float32))
    clipped = clip_force6d(wrench, 48.0)
    assert type(clipped) is type(wrench) and clipped.dtype == wrench.dtype and clipped.shape == wrench.shape
    np.testing.assert_allclose(np.asarray(clipped), CLIPPED, rtol=1e-6, atol=1e-6)
    # The input is not modified in place.
    np.testing.assert_array_equal(np.asarray(wrench), np.asarray(WRENCHES, np.float32))
    assert clip_force6d(wrench, None) is wrench


def test_force_limit_validation_and_packaged_default():
    assert load_tactile_config().force_clip_n == 48.0
    assert validate_force_clip(None) is None and validate_force_clip(48) == 48.0
    for bad in (0, -1.0, float("inf"), float("nan"), True, "48"):
        with pytest.raises(ValueError, match="force_clip_n"):
            validate_force_clip(bad)
    # Trajectories recorded before the limit existed keep loading, without a limit.
    config = asdict(load_tactile_config())
    del config["force_clip_n"]
    assert type(load_tactile_config())(**config).force_clip_n is None


def test_live_manager_publishes_clipped_force():
    env, sensor = make_manager(False)
    sensor.read_force6d.return_value = torch.tensor([[WRENCHES[0]]])
    manager = env.d01_tactile_manager
    manager.update(1)
    torch.testing.assert_close(manager.data["force6d"], torch.tensor([[CLIPPED[0]]]))
    assert manager.data["force_time_s"].item() == pytest.approx(env.step_dt)

    manager.tactile_cfg = replace(manager.tactile_cfg, force_clip_n=None)
    manager.update(2)
    torch.testing.assert_close(manager.data["force6d"], torch.tensor([[WRENCHES[0]]]))
