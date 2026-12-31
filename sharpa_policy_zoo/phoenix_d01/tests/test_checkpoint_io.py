# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import hashlib
import sys
import torch
import types

import pytest
from phoenix_d01.checkpoint_io import IO_SCHEMA, install_mmap_checkpoint_reader


@pytest.mark.parametrize("zip_serialization", [False, True])
def test_reader_preserves_values_and_source_bytes_and_is_idempotent(tmp_path, monkeypatch, zip_serialization):
    names = [
        "deepspeed",
        "deepspeed.runtime",
        "deepspeed.runtime.checkpoint_engine",
        "deepspeed.runtime.checkpoint_engine.torch_checkpoint_engine",
    ]
    for name in names:
        module = types.ModuleType(name)
        module.__path__ = []
        monkeypatch.setitem(sys.modules, name, module)
    calls = []

    class Native:
        def load(self, path, map_location=None):
            calls.append(path)
            return torch.load(path, map_location=map_location, weights_only=False)

    sys.modules[names[-1]].TorchCheckpointEngine = Native
    path = tmp_path / "state.pt"
    torch.save(
        {"weights": torch.arange(128, dtype=torch.float32), "step": 2},
        path,
        _use_new_zipfile_serialization=zip_serialization,
    )
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    install_mmap_checkpoint_reader()
    installed = Native.load
    install_mmap_checkpoint_reader()
    assert Native.load is installed and installed._phoenix_io_schema == IO_SCHEMA
    value = Native().load(path, map_location="cpu")
    assert value["step"] == 2 and torch.equal(value["weights"], torch.arange(128, dtype=torch.float32))
    value["weights"].add_(1)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before
    assert len(calls) == (0 if zip_serialization else 1)
    assert not torch.cuda.is_initialized()


def test_native_metadata_is_checked_separately_without_weakening_training_identity(tmp_path):
    import json

    from phoenix_d01.checkpoint_io import training_client_metadata

    meta = {"step": 2, "global_samples": 128, "world_size": 32, "recipe_sha256": "expected"}
    (tmp_path / "checkpoint_metadata.json").write_text(json.dumps(meta))
    extras = {
        "buffer_names": ["mot.frozen_table"],
        "param_shapes": [{"mot.weight": torch.Size([2, 3])}],
        "frozen_param_shapes": None,
        "frozen_param_fragments": None,
        "shared_params": {},
        "ds_config": {"zero_optimization": {"stage": 2}},
        "ds_version": "0.18.9",
    }
    torch.save({"module": {"mot.weight": torch.ones(2, 3)}, **meta, **extras}, tmp_path / "mp_rank_00_model_states.pt")
    client = {**meta, **extras}
    assert training_client_metadata(client, tmp_path) == meta
    for damage in [{"step": 3}, {"global_samples": 64}, {"unexpected_field": 1}, {"ds_version": "different"}]:
        with pytest.raises(ValueError):
            training_client_metadata({**client, **damage}, tmp_path)
