# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The native shuffle/resume order without millions of Python integer objects."""


def compact_epoch_sampler_class(native_class):
    class CompactEpochSampler(native_class):
        def __iter__(self):
            import torch

            generator = torch.Generator(device="cpu")
            generator.manual_seed(self.seed + self.epoch + self.epoch_offset)
            indices = torch.randperm(len(self.dataset), generator=generator).numpy()
            offset = self.resume_batch_offset * self.batch_size * self.num_processes if self.epoch == 0 else 0
            return (int(index) for index in indices[offset:])

    return CompactEpochSampler
