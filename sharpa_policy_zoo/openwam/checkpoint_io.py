# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Bound CPU memory for native ZeRO-2 checkpoint save and restore."""

import ctypes
import fcntl
import gc
import torch
from pathlib import Path
from types import MethodType


def configure_checkpoint_io(engine, save_lock=None):
    checkpoint = engine.checkpoint_engine
    if checkpoint.name != "TorchCheckpointEngine" or not checkpoint.zipfile_serialization:
        raise ValueError("Memory-bounded resume requires ZIP TorchCheckpointEngine checkpoints")

    def load(self, path, map_location=None):
        return torch.load(path, map_location=map_location, weights_only=False, mmap=True)

    # Per-engine override; the installed DeepSpeed package and other jobs stay unchanged.
    checkpoint.load = MethodType(load, checkpoint)
    if save_lock is not None:
        if engine.zero_optimization_stage() != 2:
            raise ValueError("Serialized checkpoint I/O requires the pinned ZeRO-2 engine")
        original_save = checkpoint.save
        lock_path = Path(save_lock)

        def fragment(self, param):
            # Stage 2 otherwise duplicates every frozen VAE/T5 tensor on CPU
            # in every rank *before* checkpoint_engine.save acquires the lock.
            # Keep detached GPU views until the serialized writer stages them.
            return (param.ds_tensor if hasattr(param, "ds_id") else param).detach()

        engine._get_param_fragment_func = MethodType(fragment, engine)

        def save(self, state_dict, path):
            # torch.save stages CUDA storages through host RAM. Concurrent ranks
            # can exhaust a 64GiB host even when every GPU has ample memory.
            with lock_path.open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                try:
                    return original_save(state_dict, path)
                finally:
                    gc.collect()
                    ctypes.CDLL(None).malloc_trim(0)

        checkpoint.save = MethodType(save, checkpoint)
