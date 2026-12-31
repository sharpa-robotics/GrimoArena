# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Explicit boundary before any real Phoenix model or accelerator work."""

import os


def require_gpu(device="cuda"):
    # Check authorization before importing CUDA consumers or touching weights.
    if os.environ.get("PHOENIX_ALLOW_GPU") != "1":
        raise RuntimeError("GPU stage pending: no GPU assigned. Set PHOENIX_ALLOW_GPU=1 only after allocation.")
    if not str(device).startswith("cuda"):
        raise ValueError("Real Phoenix model loading is an assigned-GPU stage")
    import torch

    if torch.__version__.split("+")[0] != "2.7.1":
        raise RuntimeError("Real Phoenix runtime must use the pinned torch 2.7.1 environment")
    if not torch.cuda.is_available():
        raise RuntimeError("An assigned CUDA device is required")


LOAD_BUDGET_GIB = 120
"""Host RAM reserved for one concurrent model construction or non-ZIP checkpoint read."""


def host_memory_bytes():
    """Return usable host RAM: physical memory, capped by the cgroup memory limit when one is set."""
    total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    for path in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            with open(path) as limit:
                raw = limit.read().strip()
        except OSError:
            continue
        if raw.isdigit():
            total = min(total, int(raw))
        break
    return total


def host_load_slots():
    """Return how many local ranks may build a model or read a checkpoint on the host at once.

    ``PHOENIX_LOAD_SLOTS`` sets the count explicitly. Otherwise one slot per ``LOAD_BUDGET_GIB`` of usable
    host RAM, capped at the ranks on this node: 2 on 256 GiB nodes, 8 on 1 TiB pods.
    """
    local_world = int(os.environ.get("LOCAL_WORLD_SIZE", "8"))
    explicit = os.environ.get("PHOENIX_LOAD_SLOTS")
    if explicit:
        slots = int(explicit)
        assert slots >= 1, "PHOENIX_LOAD_SLOTS must be at least 1"
    else:
        slots = host_memory_bytes() // (LOAD_BUDGET_GIB << 30)
    return max(1, min(local_world, slots))
