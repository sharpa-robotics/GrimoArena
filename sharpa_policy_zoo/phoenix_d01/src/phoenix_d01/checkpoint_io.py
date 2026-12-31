# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Keep native DeepSpeed math/state handling while bounding CPU checkpoint reads."""

import os
import torch
import zipfile
from pathlib import Path

IO_SCHEMA = "phoenix.deepspeed.mmap_checkpoint_reader.v1"


def install_mmap_checkpoint_reader():
    """Patch only this process's reader; never edit an installed package.

    ZIP tensor storages are file-backed and shared across local ranks. Native
    DeepSpeed validation, model/optimizer loading and saved bytes are unchanged.
    Reads of non-ZIP files are limited per node by host RAM (see ``host_load_slots``).
    """
    from deepspeed.runtime.checkpoint_engine.torch_checkpoint_engine import TorchCheckpointEngine

    if getattr(TorchCheckpointEngine.load, "_phoenix_io_schema", None) == IO_SCHEMA:
        return
    original = TorchCheckpointEngine.load

    def load(self, path, map_location=None):
        if zipfile.is_zipfile(path):
            return torch.load(path, map_location=map_location, weights_only=False, mmap=True)
        import fcntl

        from phoenix_d01.gpu import host_load_slots

        root = Path("/tmp/phoenix-d01-checkpoint-read")
        root.mkdir(exist_ok=True)
        slot = int(os.environ.get("LOCAL_RANK", "0")) % host_load_slots()
        with (root / f"slot_{slot}.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            return original(self, path, map_location=map_location)

    load._phoenix_io_schema = IO_SCHEMA
    TorchCheckpointEngine.load = load


CLIENT_SCHEMA = "phoenix.deepspeed.client_metadata.v1"
INTERNAL_CLIENT_FIELDS = frozenset({
    "buffer_names",
    "param_shapes",
    "frozen_param_shapes",
    "shared_params",
    "frozen_param_fragments",
    "ds_config",
    "ds_version",
})


def training_client_metadata(client, checkpoint_path):
    """Validate DS internal metadata separately from the exact training identity."""
    import json

    path = Path(checkpoint_path)
    expected = json.loads((path / "checkpoint_metadata.json").read_text())
    if not isinstance(client, dict) or set(client) - set(expected) - INTERNAL_CLIENT_FIELDS:
        raise ValueError("Unexpected DeepSpeed client metadata fields")
    if any(key not in client or client[key] != value for key, value in expected.items()):
        raise ValueError("Restored training metadata differs from the sealed checkpoint")
    extras = set(client) - set(expected)
    if extras:
        models = list(path.glob("*model_states.pt"))
        if len(models) != 1:
            raise ValueError("Expected exactly one model metadata file")
        raw = torch.load(models[0], map_location="cpu", weights_only=False, mmap=zipfile.is_zipfile(models[0]))
        if any(key not in raw or client[key] != raw[key] for key in extras):
            raise ValueError("DeepSpeed internal metadata differs from saved values")
    return expected


def install_training_client_adapter():
    """Make DeepSpeed return the client metadata in one schema, after the saved values are validated."""
    from deepspeed.runtime.engine import DeepSpeedEngine

    if getattr(DeepSpeedEngine.load_checkpoint, "_phoenix_client_schema", None) == CLIENT_SCHEMA:
        return
    original = DeepSpeedEngine.load_checkpoint

    def load_checkpoint(self, load_dir, tag=None, *args, **kwargs):
        loaded, client = original(self, load_dir, tag=tag, *args, **kwargs)
        if loaded and tag and (Path(load_dir) / tag / "checkpoint_metadata.json").exists():
            meta = training_client_metadata(client, Path(load_dir) / tag)
            if (
                self.global_steps != meta["step"]
                or self.global_samples != meta["global_samples"]
                or self.skipped_steps != 0
            ):
                raise ValueError("Native engine optimizer/sample counters did not restore")
            client = meta
        return loaded, client

    load_checkpoint._phoenix_client_schema = CLIENT_SCHEMA
    DeepSpeedEngine.load_checkpoint = load_checkpoint
