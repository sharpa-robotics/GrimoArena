# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

# Copyright (c) 2026, The Isaac Lab Arena Project Developers.
# SPDX-License-Identifier: Apache-2.0
"""Independent schedule horizon and resumable mid-epoch batch position."""


class ClampedScheduler:
    """Follow the official scheduler through its horizon, then hold its minimum LR."""

    def __init__(self, scheduler, optimizer, horizon, minimum_lr):
        self.scheduler, self.optimizer = scheduler, optimizer
        self.horizon, self.minimum_lr = horizon, minimum_lr
        self.steps = 0

    def step(self, **kwargs):
        if self.steps < self.horizon:
            self.scheduler.step(**kwargs)
        self.steps += 1
        if self.steps >= self.horizon:
            for group in self.optimizer.param_groups:
                group["lr"] = self.minimum_lr

    def get_last_lr(self):
        return [group["lr"] for group in self.optimizer.param_groups]

    def state_dict(self):
        return dict(
            scheduler=self.scheduler.state_dict(), steps=self.steps, horizon=self.horizon, minimum_lr=self.minimum_lr
        )

    def load_state_dict(self, state):
        if state["horizon"] != self.horizon or state["minimum_lr"] != self.minimum_lr:
            raise ValueError("Resume schedule horizon or floor differs")
        self.scheduler.load_state_dict(state["scheduler"])
        self.steps = state["steps"]
        if self.steps >= self.horizon:
            for group in self.optimizer.param_groups:
                group["lr"] = self.minimum_lr


class OffsetBatchSampler:
    """Skip previously committed batch indices without reading their feature files."""

    def __init__(self, sampler):
        self.sampler = sampler
        self.offset = 0

    def __iter__(self):
        for index, batch in enumerate(self.sampler):
            if index >= self.offset:
                yield batch

    def __len__(self):
        return len(self.sampler) - self.offset
