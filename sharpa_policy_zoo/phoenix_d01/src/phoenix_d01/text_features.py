# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Frozen T5 prompt features for online-visual training, published as one small artifact."""

import json
import shutil
import torch
from pathlib import Path

from phoenix_d01.cache import _check_text
from phoenix_d01.contract import PROMPT_TEMPLATE, semantics
from phoenix_d01.io import file_sha256, json_sha256, publish, verify
from phoenix_d01.prepare import PREPARED_SCHEMA

TEXT_SCHEMA = "phoenix.d01.text_features.v1"


def prepared_instructions(prepared):
    """Return the sorted unique task instructions of a prepared dataset (train and val)."""
    episodes = json.loads((Path(prepared) / "episodes.json").read_text())
    return sorted({episode["instruction"] for episode in episodes})


def text_contract(prepared):
    """Return the identity of the text features for ``prepared`` in the current runtime."""
    verify(prepared, PREPARED_SCHEMA)
    code = Path(__file__).parent
    return dict(
        schema=TEXT_SCHEMA,
        semantics=semantics(),
        prepared_sha256=file_sha256(Path(prepared) / "COMPLETE.json"),
        config_sha256=file_sha256(Path(prepared) / "core.json"),
        prompt_template=PROMPT_TEMPLATE,
        instructions=prepared_instructions(prepared),
        text_shape=[1, 128, 4096],
        encoder_autocast="disabled",
        runtime=dict(torch=torch.__version__, cuda=torch.version.cuda),
        implementation={
            name: file_sha256(code / name) for name in ["text_features.py", "contract.py", "d01_policy.py"]
        },
    )


def encode_text_features(model, instruction):
    """Encode one instruction with the pinned T5 path; padded tokens are zero and the mask is all ones."""
    context, mask = model.encode_prompt([PROMPT_TEMPLATE.format(task=instruction)])
    value = dict(
        context=context.detach().cpu().to(torch.bfloat16),
        context_mask=torch.ones_like(mask, dtype=torch.bool, device="cpu"),
    )
    _check_text(value)
    return value


def write_text_features(prepared, output, contract, encode):
    """Encode every instruction with ``encode(instruction)`` and publish the artifact at ``output``."""
    output = Path(output)
    stage = output.with_name(output.name + ".partial")
    if output.exists():
        raise FileExistsError(output)
    if stage.exists():
        shutil.rmtree(stage)
    (stage / "text").mkdir(parents=True)
    (stage / "contract.json").write_text(json.dumps(contract, indent=2, sort_keys=True) + "\n")
    for instruction in contract["instructions"]:
        value = encode(instruction)
        _check_text(value)
        torch.save(value, stage / "text" / (json_sha256(instruction) + ".pt"))
    return publish(stage, output, dict(schema=TEXT_SCHEMA, contract_sha256=json_sha256(contract)))


class TextFeatures:
    """Read-only prompt features keyed by instruction, checked against one prepared dataset."""

    def __init__(self, root, prepared):
        self.root = Path(root)
        self.marker = verify(self.root, TEXT_SCHEMA)
        self.contract = json.loads((self.root / "contract.json").read_text())
        if (
            self.marker.get("contract_sha256") != json_sha256(self.contract)
            or self.contract.get("semantics") != semantics()
        ):
            raise ValueError("Text feature contract mismatch")
        if self.contract["prepared_sha256"] != file_sha256(Path(prepared) / "COMPLETE.json"):
            raise ValueError("Text features belong to another prepared dataset")
        if self.contract["instructions"] != prepared_instructions(prepared):
            raise ValueError("Prepared instructions differ from the encoded prompts")
        self.values = {}
        for instruction in self.contract["instructions"]:
            path = self.root / "text" / (json_sha256(instruction) + ".pt")
            value = torch.load(path, map_location="cpu", weights_only=True)
            _check_text(value)
            self.values[instruction] = value

    def sample_fields(self, instruction):
        """Return ``context`` [128,4096] and ``context_mask`` [128] for one training sample."""
        return {key: value[0].clone() for key, value in self.values[instruction].items()}
