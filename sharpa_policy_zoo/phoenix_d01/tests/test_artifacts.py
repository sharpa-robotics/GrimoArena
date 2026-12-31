# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import json
import torch

import pytest
from phoenix_d01.artifacts import export_checkpoint, read_export, restore_export
from phoenix_d01.d01_policy import build_d01_model
from phoenix_d01.gpu import require_gpu
from phoenix_d01.io import file_sha256
from phoenix_d01.prepare import prepare
from test_training import fixture_checkpoint, recipe


@pytest.mark.parametrize("zip_serialization", [False, True])
def test_tiny_trained_export_roundtrip_and_tamper_rejection(data, tmp_path, zip_serialization):
    prep = tmp_path / "prepared"
    prepare(data["path"], prep)
    r = {**recipe(), "prepared_sha256": file_sha256(prep / "COMPLETE.json")}
    checkpoint = fixture_checkpoint(tmp_path, r, zip_serialization=zip_serialization)
    output = tmp_path / "export"
    meta = export_checkpoint(checkpoint, prep, output, r)
    assert read_export(output)["step"] == meta["step"] == 2
    payload = torch.load(output / "policy.pt", weights_only=True, map_location="cpu")
    assert torch.equal(payload["mot"]["weight"], torch.ones(2, 3))
    assert torch.equal(payload["proprio_encoder"]["weight"], torch.zeros(2, 3))
    with pytest.raises(FileExistsError):
        export_checkpoint(checkpoint, prep, output, r)
    (output / "normalization.json").write_text("{}")
    with pytest.raises(ValueError, match="checksum"):
        read_export(output)


def test_step_zero_initialization_is_not_a_trained_export(tmp_path):
    (tmp_path / "COMPLETE.json").write_text(json.dumps(dict(schema="phoenix.d01.initialization.v1", step=0)))
    with pytest.raises(ValueError):
        read_export(tmp_path)


def test_gpu_boundary_precedes_upstream_import_and_weight_access(monkeypatch):
    monkeypatch.delenv("PHOENIX_ALLOW_GPU", raising=False)
    with pytest.raises(RuntimeError, match="GPU stage pending"):
        require_gpu()
    with pytest.raises(RuntimeError, match="GPU stage pending"):
        build_d01_model("/nonexistent/config.json", "/nonexistent/upstream", device="cpu")
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize("parameter_dtype", ["float32", "bfloat16"])
def test_actual_reload_path_strictly_restores_tiny_model_and_prompt_buffer(data, tmp_path, parameter_dtype):
    from types import SimpleNamespace

    from phoenix_d01.d01_policy import install_d01_prompt
    from phoenix_d01.training_state import capture_rng, publish_checkpoint

    def tiny_model():
        mot = torch.nn.Module()
        mot.mixtures = torch.nn.Module()
        mot.mixtures.action = torch.nn.Module()
        mot.mixtures.action.embodiment_prompt = torch.nn.Module()
        mot.mixtures.action.embodiment_prompt.embedding = torch.nn.Embedding(28, 4)
        return SimpleNamespace(mot=mot, proprio_encoder=torch.nn.Linear(80, 4), action_expert=mot.mixtures.action)

    prep = tmp_path / "prepared"
    prepare(data["path"], prep)
    r = {**recipe(), "prepared_sha256": file_sha256(prep / "COMPLETE.json")}
    if parameter_dtype == "bfloat16":
        r.update(parameter_dtype="bfloat16", attention_backend="flex", zero_stage=1)
    original = tiny_model()
    install_d01_prompt(original, seed=42)
    with torch.no_grad():
        original.action_expert.embodiment_prompt.embedding.d01_row.fill_(0.25)
    groups = {"mot": original.mot, "proprio_encoder": original.proprio_encoder}
    if parameter_dtype == "bfloat16":
        for module in groups.values():
            module.to(dtype=torch.bfloat16)
    state = {name + "." + k: v for name, module in groups.items() for k, v in module.state_dict().items()}
    partial = tmp_path / "step_00000002.partial"
    partial.mkdir()
    torch.save(dict(module=state), partial / "mp_rank_00_model_states.pt")
    for rank in range(r["world_size"]):
        torch.save(dict(dummy=True), partial / f"rank_{rank}_optim_states.pt")
        torch.save(dict(rng=capture_rng()), partial / f"rank_{rank}.pt")
    checkpoint = publish_checkpoint(partial, r, 2)
    output = tmp_path / "export"
    export_checkpoint(checkpoint, prep, output, r)
    restored = tiny_model()
    restore_export(restored, output)
    for name, module in groups.items():
        for key, value in module.state_dict().items():
            actual = getattr(restored, name).state_dict()[key]
            assert actual.dtype == torch.float32
            assert torch.equal(value.float(), actual)
    assert read_export(output)["parameter_dtype"] == parameter_dtype
