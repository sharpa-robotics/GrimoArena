# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Standalone trained exports, distinct from step-zero initialization packages."""

import json
import shutil
import torch
import zipfile
from pathlib import Path

from phoenix_d01.checkpoint import GROUPS, install_d01_prompt, validate_state
from phoenix_d01.contract import CONTRACT, semantics
from phoenix_d01.io import atomic_json, file_sha256, publish, verify
from phoenix_d01.normalization import D01Normalization
from phoenix_d01.prepare import PREPARED_SCHEMA
from phoenix_d01.training_state import verify_checkpoint

EXPORT_SCHEMA = "phoenix.d01.trained_export.v1"


def export_checkpoint(checkpoint, prepared, output, recipe):
    marker = verify_checkpoint(checkpoint, recipe)
    prepared, output = Path(prepared), Path(output)
    verify(prepared, PREPARED_SCHEMA)
    if recipe["prepared_sha256"] != file_sha256(prepared / "COMPLETE.json"):
        raise ValueError("Checkpoint and prepared dataset differ")
    models = list(Path(checkpoint).glob("*model_states.pt"))
    if len(models) != 1:
        raise ValueError("Expected one ZeRO model-state file")
    payload = torch.load(models[0], map_location="cpu", mmap=zipfile.is_zipfile(models[0]), weights_only=False)
    state = payload["module"]
    groups = {
        name: {key[len(name) + 1 :]: value for key, value in state.items() if key.startswith(name + ".")}
        for name in GROUPS
    }
    if sum(len(v) for v in groups.values()) != len(state) or any(not v for v in groups.values()):
        raise ValueError("Unknown or missing trained checkpoint groups")
    source_dtype = torch.bfloat16 if recipe.get("parameter_dtype", "float32") == "bfloat16" else torch.float32
    for group in groups.values():
        for key, tensor in group.items():
            if not torch.is_tensor(tensor) or tensor.dtype != source_dtype or not torch.isfinite(tensor).all():
                raise ValueError("Trained export requires finite model tensors matching recipe precision")
            # The existing serving loader consumes canonical FP32 groups.
            # BF16 -> FP32 is exact; native training checkpoints stay untouched.
            group[key] = tensor.float()
    stage = output.with_name(output.name + ".partial")
    if output.exists() or stage.exists():
        raise FileExistsError("Export path already exists")
    stage.mkdir(parents=True)
    for name in ("core.json", "d01_registry.json", "source_registry.json", "normalization.json", "manifest.json"):
        shutil.copyfile(prepared / name, stage / name)
    metadata = dict(
        schema=EXPORT_SCHEMA,
        contract=CONTRACT,
        semantics=semantics(),
        step=marker["step"],
        trained=True,
        recipe=recipe,
        parameter_dtype=recipe.get("parameter_dtype", "float32"),
        export_dtype="float32",
        exporter_source_sha256=file_sha256(__file__),
        prepared_sha256=recipe["prepared_sha256"],
        checkpoint_complete_sha256=file_sha256(Path(checkpoint) / "COMPLETE.json"),
        config_sha256=file_sha256(stage / "core.json"),
        normalization_sha256=file_sha256(stage / "normalization.json"),
    )
    atomic_json(stage / "metadata.json", metadata)
    torch.save(dict(metadata=metadata, **groups), stage / "policy.pt")
    publish(stage, output, dict(schema=EXPORT_SCHEMA, step=marker["step"], contract=CONTRACT, trained=True))
    return metadata


def read_export(path, *, deep=True):
    path = Path(path)
    marker = verify(path, EXPORT_SCHEMA, deep=deep)
    meta = json.loads((path / "metadata.json").read_text())
    if (
        marker.get("contract") != CONTRACT
        or marker.get("trained") is not True
        or marker.get("step", 1) <= 0
        or meta.get("schema") != EXPORT_SCHEMA
        or meta.get("contract") != CONTRACT
        or meta.get("semantics") != semantics()
        or meta.get("step") != marker.get("step")
        or meta.get("config_sha256") != file_sha256(path / "core.json")
        or meta.get("normalization_sha256") != file_sha256(path / "normalization.json")
    ):
        raise ValueError("Not a compatible trained mobile69 export")
    D01Normalization.load(path / "normalization.json")
    return meta


def restore_export(model, path):
    meta = read_export(path)
    path = Path(path)
    install_d01_prompt(model, seed=42)
    payload = torch.load(path / "policy.pt", map_location="cpu", mmap=True, weights_only=True)
    if payload.get("metadata") != meta or set(payload) != {"metadata", *GROUPS}:
        raise ValueError("Trained payload metadata or keys differ")
    for name in GROUPS:
        validate_state(getattr(model, name), payload[name], group=name, dtype=torch.float32)
    for name in GROUPS:
        getattr(model, name).load_state_dict(payload[name], strict=True)
    return meta


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    recipe = json.loads((args.checkpoint / "recipe.json").read_text())
    print(json.dumps(export_checkpoint(args.checkpoint, args.prepared, args.output, recipe)))


if __name__ == "__main__":
    main()
