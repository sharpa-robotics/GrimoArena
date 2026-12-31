# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Memory-bounded checkpoint IO, scoped to the adaptation/training subprocess."""

import gc
import os
import zipfile
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def mmap_checkpoints():
    import torch

    original = torch.load

    def load(path, *args, **kwargs):
        if isinstance(path, (str, os.PathLike)) and Path(path).is_file() and zipfile.is_zipfile(path):
            kwargs.setdefault("mmap", True)
        return original(path, *args, **kwargs)

    torch.load = load
    try:
        yield
    finally:
        torch.load = original


def release_cpu_temporaries():
    gc.collect()
    try:
        import ctypes

        libc = ctypes.CDLL(None)
        if hasattr(libc, "malloc_trim"):
            libc.malloc_trim(0)
    except OSError:
        pass
