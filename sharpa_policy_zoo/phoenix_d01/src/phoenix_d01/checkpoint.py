# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Explicit official-pretrain transfer and strict D01 initialization artifacts."""

from __future__ import annotations

import copy
import hashlib
import json
import shutil
import torch
from pathlib import Path

from phoenix_d01.contract import CONTRACT
from phoenix_d01.d01_policy import EMBODIMENT_ID, install_d01_prompt, precision_report, read_config

SCHEMA = "phoenix.d01.initialization.v1"
GROUPS = ("mot", "proprio_encoder")
PROMPT_KEY = "mixtures.action.embodiment_prompt.embedding.weight"
ACTION_IO = "inherited_from_pretrain"
"""v3/v3mix keep the pretrained action encoder/head and proprio encoder (official delta80 slot transfer style);
only the new D01 prompt row is initialized."""


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(16 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_sha256(value) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def validate_registry_transition(source: dict, target: dict, *, manifest_sha: str, normalization_sha: str):
    from wam.embodiment_registry import EmbodimentRegistry

    for registry in (source, target):
        EmbodimentRegistry.validate(registry)
    if source["num_embodiments"] != 28 or source["slot_status"][EMBODIMENT_ID] != "reserved":
        raise ValueError("D01 slot is not reserved in this source checkpoint")
    expected = copy.deepcopy(source)
    expected.update(
        version="sharpa.d01.mobile69.capacity28.v1",
        assigned_count=source["assigned_count"] + 1,
        parent_registry_sha256=json_sha256(source),
        parent_package_contract=source["package_contract"],
        d01_contract=CONTRACT,
        package_contract={
            "kind": "sharpa.dataset_manifest.v1",
            "package_sha256": manifest_sha,
            "norm_sha256": normalization_sha,
        },
    )
    expected["embodiments"][EMBODIMENT_ID] = "sharpa_d01"
    expected["slot_status"][EMBODIMENT_ID] = "assigned"
    expected["profile_to_embodiment_id"]["sharpa_d01_mobile"] = EMBODIMENT_ID
    if expected != target:
        raise ValueError("Unexpected D01 registry change; existing IDs/profiles must be preserved")


def model_identity(model) -> dict:
    from wam.training.checkpoint import _joint96_identity, joint96_checkpoint_metadata
    from wam.utils.runtime_contract import semantic_contract

    return semantic_contract(_joint96_identity(joint96_checkpoint_metadata(model)))


def validate_source_identity(model, payload, config_path):
    from wam.training.checkpoint import _joint96_identity
    from wam.utils.runtime_contract import semantic_contract

    config = read_config(config_path)
    allowed_top = {
        "mot",
        "step",
        "torch_dtype",
        "proprio_encoder",
        "joint96_metadata",
        "release_export",
        "metadata_cleanup",
    }
    if set(payload) != allowed_top or payload["step"] != config["source"]["step"]:
        raise ValueError("Unexpected source payload/step; use pinned official pretrain")
    if payload["torch_dtype"] != "torch.bfloat16":
        raise ValueError("Unexpected source parameter dtype")
    metadata = payload["joint96_metadata"]
    registry = metadata["soft_prompt"]["registry"]
    expected_source = json.loads((Path(config_path).parent / "source_registry.json").read_text())
    if registry != expected_source or json_sha256(registry) != metadata["soft_prompt"]["registry_sha256"]:
        raise ValueError("Source registry identity mismatch")
    target_registry = model.action_expert.embodiment_prompt.registry.content
    package = target_registry["package_contract"]
    validate_registry_transition(
        registry, target_registry, manifest_sha=package["package_sha256"], normalization_sha=package["norm_sha256"]
    )
    incoming = semantic_contract(_joint96_identity(metadata))
    expected = model_identity(model)
    # Only these two semantic changes are authorized. Source metadata is never
    # mutated and upstream's checkpoint validator is never monkey-patched.
    if "current_conditioning" in incoming or expected.get("current_conditioning") != "independent_single_frame_v1":
        raise ValueError("Only legacy_clip_prefix -> independent_single_frame_v1 transfer is supported")
    expected.pop("current_conditioning")
    expected["soft_prompt"]["registry"] = copy.deepcopy(incoming["soft_prompt"]["registry"])
    if incoming != expected:
        raise ValueError(f"Incompatible frozen encoder/model identity: {incoming!r} != {expected!r}")


def validate_state(module, state: dict, *, group: str, dtype: torch.dtype):
    expected = module.state_dict()
    if not isinstance(state, dict) or set(state) != set(expected):
        missing = sorted(set(expected) - set(state or {}))
        extra = sorted(set(state or {}) - set(expected))
        raise ValueError(f"Strict keys mismatch {group}: missing={missing}, extra={extra}")
    for key, value in state.items():
        if not torch.is_tensor(value) or value.shape != expected[key].shape or value.dtype != dtype:
            raise ValueError(f"Strict tensor shape/dtype mismatch: {group}.{key}")
        if not bool(torch.isfinite(value).all()):
            raise ValueError(f"Nonfinite source tensor: {group}.{key}")


@torch.no_grad()
def migrate_pretrain(model, source_path, config_path) -> dict:
    config = read_config(config_path)
    source_sha = file_sha256(source_path)
    if source_sha != config["source"]["sha256"]:
        raise ValueError("Source file SHA256 does not match pinned official pretrain")
    payload = torch.load(source_path, map_location="cpu", mmap=True, weights_only=True)
    validate_source_identity(model, payload, config_path)
    if model.action_proprio_encoder is not None:
        raise ValueError("Unreviewed additional action/state interface")
    for name in GROUPS:
        validate_state(getattr(model, name), payload[name], group=name, dtype=torch.bfloat16)
    for name in GROUPS:
        getattr(model, name).load_state_dict(payload[name], strict=True)
    inherited = []
    for name in GROUPS:
        state = getattr(model, name).state_dict()
        for key, source in payload[name].items():
            qualified = f"{name}.{key}"
            target = state[key]
            if not torch.equal(target, source.to(device=target.device, dtype=target.dtype)):
                raise ValueError(f"Inherited tensor changed: {qualified}")
            inherited.append(qualified)
    install_d01_prompt(model, seed=config["seed"])
    precision_report(model)
    return dict(
        schema="phoenix.d01.migration_report.v1",
        source={**config["source"], "path": str(Path(source_path).resolve()), "sha256": source_sha},
        source_metadata=payload["joint96_metadata"],
        action_io=ACTION_IO,
        reset=[],
        inherited=inherited,
        inherited_tensor_count=len(inherited),
        reset_tensor_count=0,
        additional_action_proprio_encoder="absent in both pinned source and target",
        prompt=dict(
            id=EMBODIMENT_ID, source_status="reserved", new_row_seed=config["seed"], other_rows="frozen buffer"
        ),
        conditioning_transition=["legacy_clip_prefix", "independent_single_frame_v1"],
        strict_keys_and_shapes=True,
        inherited_tensors_exact=True,
        upstream_factory_normal_wan_initialization=True,
        d01_step=0,
        training_started=False,
    )


def save_initialization(model, output, config_path, normalization_path, manifest_path, report) -> dict:
    from phoenix_d01.normalization import D01Normalization

    D01Normalization.load(normalization_path)
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite artifact: {output}")
    config_path = Path(config_path)
    registry = model.action_expert.embodiment_prompt.registry.content
    package = registry["package_contract"]
    if package["norm_sha256"] != file_sha256(normalization_path) or package["package_sha256"] != file_sha256(
        manifest_path
    ):
        raise ValueError("D01 normalization/manifest differs from registry")
    output.mkdir(parents=True)
    for name in ("core.json", "d01_registry.json", "source_registry.json"):
        shutil.copyfile(config_path if name == "core.json" else config_path.parent / name, output / name)
    shutil.copyfile(normalization_path, output / "normalization.json")
    shutil.copyfile(manifest_path, output / "manifest.json")
    write_json(output / "load_report.json", report)
    write_json(output / "precision_report.json", precision_report(model))
    metadata = dict(
        schema=SCHEMA,
        contract=CONTRACT,
        step=0,
        purpose="untrained D01 initialization; not an optimizer-resume checkpoint",
        parent=report["source"],
        config_sha256=file_sha256(output / "core.json"),
        normalization_sha256=package["norm_sha256"],
        manifest_sha256=package["package_sha256"],
        registry_sha256=json_sha256(registry),
        model_identity=model_identity(model),
        prompt_storage="frozen_table_plus_d01_parameter_v1",
    )
    state = {
        name: {key: value.detach().cpu() for key, value in getattr(model, name).state_dict().items()} for name in GROUPS
    }
    torch.save(dict(metadata=metadata, **state), output / "policy.pt")
    del state  # Release the large CPU copy before streaming artifact checksums.
    write_json(output / "metadata.json", metadata)
    hashes = {file.name: file_sha256(file) for file in sorted(output.iterdir()) if file.is_file()}
    complete = dict(schema=SCHEMA, files=hashes, training_started=False, step=0)
    write_json(output / "COMPLETE.json", complete)
    return complete


def verify_bundle(path) -> dict:
    path = Path(path)
    complete = json.loads((path / "COMPLETE.json").read_text())
    required = {
        "policy.pt",
        "metadata.json",
        "core.json",
        "d01_registry.json",
        "source_registry.json",
        "normalization.json",
        "manifest.json",
        "load_report.json",
        "precision_report.json",
    }
    if (
        complete.get("schema") != SCHEMA
        or complete.get("step") != 0
        or complete.get("training_started") is not False
        or set(complete.get("files", {})) != required
    ):
        raise ValueError("Not a complete D01 initialization artifact")
    for name, expected in complete["files"].items():
        if file_sha256(path / name) != expected:
            raise ValueError(f"D01 artifact checksum mismatch: {name}")
    return complete


def load_initialization(model, path) -> dict:
    from phoenix_d01.normalization import D01Normalization

    path = Path(path)
    verify_bundle(path)
    config = read_config(path / "core.json")
    D01Normalization.load(path / "normalization.json")
    validate_registry_transition(
        json.loads((path / "source_registry.json").read_text()),
        json.loads((path / "d01_registry.json").read_text()),
        manifest_sha=file_sha256(path / "manifest.json"),
        normalization_sha=file_sha256(path / "normalization.json"),
    )
    payload = torch.load(path / "policy.pt", map_location="cpu", mmap=True, weights_only=True)
    if set(payload) != {"metadata", *GROUPS}:
        raise ValueError("D01 checkpoint keys mismatch; raw official/domain weights cannot be used here")
    metadata = payload["metadata"]
    if (
        metadata != json.loads((path / "metadata.json").read_text())
        or metadata.get("schema") != SCHEMA
        or metadata.get("contract") != CONTRACT
        or metadata.get("step") != 0
        or any(metadata.get("parent", {}).get(key) != value for key, value in config["source"].items())
        or metadata.get("config_sha256") != file_sha256(path / "core.json")
        or metadata.get("normalization_sha256") != file_sha256(path / "normalization.json")
        or metadata.get("manifest_sha256") != file_sha256(path / "manifest.json")
        or metadata.get("registry_sha256") != json_sha256(json.loads((path / "d01_registry.json").read_text()))
        or metadata.get("model_identity") != model_identity(model)
        or metadata.get("prompt_storage") != "frozen_table_plus_d01_parameter_v1"
    ):
        raise ValueError("Incompatible D01 checkpoint/data/model identity")
    install_d01_prompt(model, seed=config["seed"])
    for name in GROUPS:
        validate_state(getattr(model, name), payload[name], group=name, dtype=torch.float32)
    for name in GROUPS:
        getattr(model, name).load_state_dict(payload[name], strict=True)
    precision_report(model)
    return metadata
