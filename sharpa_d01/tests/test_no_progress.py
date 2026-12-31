# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""CPU test of the termination for episodes that complete no new task stage."""

import torch
from types import SimpleNamespace

from sharpa_d01.evaluation.scene_task import no_progress


def test_the_count_restarts_at_every_completed_stage():
    events = [[], [SimpleNamespace(step=40)], [SimpleNamespace(step=40), SimpleNamespace(step=90)]]
    env = SimpleNamespace(
        device="cpu",
        update_task_progress=lambda: None,
        progress_tracker=SimpleNamespace(get_events=lambda: events),
        episode_length_buf=torch.tensor([100, 139, 190]),
    )
    assert no_progress(env, max_steps=100).tolist() == [True, False, True]
