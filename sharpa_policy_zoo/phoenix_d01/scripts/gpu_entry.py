# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""GPU entry for ``precompute`` or ``train`` with host-RAM-bounded model loading and per-rank exit caches.

Usage: ``torchrun ... scripts/gpu_entry.py {precompute,train} <module arguments>``.
"""

import fcntl
import json
import os
import runpy
import sys
from pathlib import Path


def main():
    mode = sys.argv.pop(1)
    if mode not in ("precompute", "train"):
        raise ValueError(mode)
    from phoenix_d01.gpu import require_gpu

    require_gpu()
    if mode == "precompute":
        import phoenix_d01.d01_policy as policy

        original = policy.build_d01_model

        from phoenix_d01.gpu import host_load_slots

        def bounded_load(*args, **kwargs):
            local = int(os.environ.get("LOCAL_RANK", "0"))
            folder = Path("/tmp/phoenix-full-cache-model-load")
            folder.mkdir(exist_ok=True)
            with (folder / f"slot_{local % host_load_slots()}.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                print(json.dumps(dict(stage="loading_cache_encoder", rank=os.environ.get("RANK"))), flush=True)
                model = original(*args, **kwargs)
                print(json.dumps(dict(stage="cache_encoder_loaded", rank=os.environ.get("RANK"))), flush=True)
                return model

        # This only serializes host construction; encoder source, weights,
        # attention, features and the validated cache contract remain identical.
        policy.build_d01_model = bounded_load
    cache = os.environ.get("TRITON_CACHE_DIR")
    try:
        runpy.run_module("phoenix_d01." + mode, run_name="__main__")
    finally:
        if cache:
            os.environ["TRITON_CACHE_DIR"] = str(Path(cache) / "exit_autotune" / os.environ.get("RANK", "0"))


if __name__ == "__main__":
    main()
