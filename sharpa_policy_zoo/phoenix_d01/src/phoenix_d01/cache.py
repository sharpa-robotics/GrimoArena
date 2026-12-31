# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Versioned frozen Joint96/T5 shards with complete publication and bounded readers."""

import json
import numpy as np
import shutil
import torch
import uuid
from collections import OrderedDict
from contextlib import contextmanager
from pathlib import Path
from torch.utils.data import Dataset

from phoenix_d01.contract import CONTRACT, semantics
from phoenix_d01.io import atomic_json, file_sha256, json_sha256, publish, verify
from phoenix_d01.prepare import PREPARED_SCHEMA, validate_sources

CACHE_SCHEMA = "phoenix.d01.mobile69.cache.v1"
LATENT_SHAPE = (96, 3, 16, 48)


def encoder_sdpa_settings():
    return {
        name: bool(getattr(torch.backends.cuda, name + "_sdp_enabled")())
        for name in ("flash", "mem_efficient", "math", "cudnn")
    }


@contextmanager
def encoder_attention(settings):
    """Frozen encoding keeps its producer backend even inside a math-only loss."""
    previous = encoder_sdpa_settings()
    if set(settings) != set(previous) or any(type(v) is not bool for v in settings.values()):
        raise ValueError("Invalid encoder attention backend settings")
    try:
        for name, enabled in settings.items():
            getattr(torch.backends.cuda, "enable_" + name + "_sdp")(enabled)
        yield
    finally:
        for name, enabled in previous.items():
            getattr(torch.backends.cuda, "enable_" + name + "_sdp")(enabled)


def cache_contract(prepared, *, shard_size=128, pilot_windows=None):
    marker = verify(prepared, PREPARED_SCHEMA)
    if type(shard_size) is not int or not 1 <= shard_size <= 2048:
        raise ValueError("Invalid shard size")
    if pilot_windows is not None and (type(pilot_windows) is not int or not 1 <= pilot_windows <= 64):
        raise ValueError("Pilot cache is bounded to 1..64 windows per split")
    selections = (
        {
            s: np.linspace(0, n - 1, min(n, pilot_windows), dtype=np.int64).tolist() if n else []
            for s, n in marker["windows"].items()
        }
        if pilot_windows
        else None
    )
    counts = {s: len(v) for s, v in selections.items()} if selections is not None else marker["windows"]
    code = Path(__file__).parent
    return dict(
        schema=CACHE_SCHEMA,
        semantics=semantics(),
        prepared_sha256=file_sha256(Path(prepared) / "COMPLETE.json"),
        config_sha256=file_sha256(Path(prepared) / "core.json"),
        counts=counts,
        source_counts=marker["windows"],
        scope="pilot" if selections is not None else "full",
        selections=selections,
        latent_shape=list(LATENT_SHAPE),
        logical_dtype="bfloat16",
        shard_size=shard_size,
        text_shape=[1, 128, 4096],
        conditioning="independent_single_frame_v1",
        encoder_sdpa=encoder_sdpa_settings(),
        encoder_autocast=dict(vision="bfloat16", text="disabled"),
        runtime=dict(torch=torch.__version__, cuda=torch.version.cuda),
        implementation={
            name: file_sha256(code / name)
            for name in [
                "cache.py",
                "data.py",
                "contract.py",
                "normalization.py",
                "d01_policy.py",
                "indexed_data.py",
                "precompute.py",
            ]
        },
    )


def plan_shards(contract):
    result = []
    for split in ("train", "val"):
        total = contract["counts"][split]
        for start in range(0, total, contract["shard_size"]):
            result.append(
                dict(
                    split=split,
                    start=start,
                    count=min(contract["shard_size"], total - start),
                    path=f"{split}/{start:09d}",
                )
            )
    return result


def _check_latent(value):
    if value.shape != LATENT_SHAPE or value.dtype != torch.bfloat16 or not torch.isfinite(value).all():
        raise ValueError("Invalid Joint96 latent tensor")


def _check_text(value):
    if (
        set(value) != {"context", "context_mask"}
        or value["context"].shape != (1, 128, 4096)
        or value["context"].dtype != torch.bfloat16
        or not torch.isfinite(value["context"]).all()
        or value["context_mask"].shape != (1, 128)
        or value["context_mask"].dtype != torch.bool
        or not value["context_mask"].all()
    ):
        raise ValueError("Invalid frozen text features")


def begin_cache(prepared, output, contract):
    output, prepared = Path(output), Path(prepared)
    stage = output.with_name(output.name + ".partial")
    if output.exists():
        raise FileExistsError(output)
    if stage.exists():
        if json.loads((stage / "contract.json").read_text()) != contract:
            raise ValueError("Partial cache belongs to a different dataset or encoder contract")
        return stage
    stage.mkdir(parents=True)
    atomic_json(stage / "contract.json", contract)
    shutil.copytree(prepared, stage / "prepared")
    return stage


def write_shard(stage, contract, shard, values):
    target = Path(stage) / shard["path"]
    identity = dict(schema=CACHE_SCHEMA, contract_sha256=json_sha256(contract), shard=shard)
    if target.exists():
        marker = verify(target, CACHE_SCHEMA)
        if any(marker.get(k) != v for k, v in identity.items()):
            raise ValueError("Cached shard identity mismatch")
        return
    partial = target.with_name(target.name + ".partial")
    if partial.exists():
        abandoned = Path(stage) / "quarantine" / (uuid.uuid4().hex + "-" + target.name)
        abandoned.parent.mkdir(parents=True, exist_ok=True)
        partial.rename(abandoned)
    partial.mkdir(parents=True, exist_ok=False)
    count = 0
    mapped = np.memmap(partial / "visual.uint16", mode="w+", dtype="<u2", shape=(shard["count"], *LATENT_SHAPE))
    try:
        for value in values:
            _check_latent(value)
            if count >= shard["count"]:
                raise ValueError("Too many windows for shard")
            mapped[count] = value.detach().cpu().contiguous().view(torch.uint16).numpy()
            count += 1
        mapped.flush()
    finally:
        del mapped
    if count != shard["count"]:
        raise ValueError("Incomplete shard; no completion marker published")
    publish(partial, target, identity)


def finish_cache(stage, output, contract, *, producer_scope="synthetic_fixture", pilot_report_sha256=None):
    if producer_scope not in ("synthetic_fixture", "assigned_gpu"):
        raise ValueError("Unknown feature producer scope")
    for shard in plan_shards(contract):
        marker = verify(Path(stage) / shard["path"], CACHE_SCHEMA)
        if marker.get("contract_sha256") != json_sha256(contract) or marker.get("shard") != shard:
            raise ValueError("Shard belongs to another cache")
    prompts = sorted({e["instruction"] for e in json.loads((Path(stage) / "prepared/episodes.json").read_text())})
    for prompt in prompts:
        text = torch.load(Path(stage) / "text" / (json_sha256(prompt) + ".pt"), weights_only=True, map_location="cpu")
        _check_text(text)
    # Root inventory excludes nested COMPLETE names, which are checked above by their own hashes.
    publish(
        stage,
        output,
        dict(
            schema=CACHE_SCHEMA,
            contract=CONTRACT,
            contract_sha256=json_sha256(contract),
            counts=contract["counts"],
            encoder_validation="pilot_verified" if pilot_report_sha256 else "pending_real_GPU_pilot",
            pilot_report_sha256=pilot_report_sha256,
            producer_scope=producer_scope,
            gpu_features=producer_scope == "assigned_gpu",
        ),
    )


class CachedDataset(Dataset):
    def __init__(self, cache, numeric_dataset, split="train", *, deep=True):
        self.root = Path(cache)
        marker = verify(cache, CACHE_SCHEMA, deep=deep)
        self.marker = marker
        self.contract = json.loads((self.root / "contract.json").read_text())
        if self.contract.get("semantics") != semantics() or marker.get("contract_sha256") != json_sha256(self.contract):
            raise ValueError("Cache contract mismatch")
        if file_sha256(self.root / "prepared/COMPLETE.json") != self.contract["prepared_sha256"]:
            raise ValueError("Cache preparation identity mismatch")
        validate_sources(self.root / "prepared")
        numeric_dataset.normalization.check_manifest(numeric_dataset.manifest)
        expected = json.loads((self.root / "prepared/normalization.json").read_text())
        # Compare the manifest and ranges without mutating or reopening dataset artifacts.
        if (
            numeric_dataset.normalization.manifest_signature != expected["manifest_signature"]
            or numeric_dataset.normalization.state.to_dict() != expected["state"]
            or numeric_dataset.normalization.action.to_dict() != expected["action"]
        ):
            raise ValueError("Numeric dataset normalization differs from cache")
        if len(numeric_dataset) != self.contract["source_counts"][split]:
            raise ValueError("Cache and numeric window counts differ")
        self.numeric, self.split, self.texts = numeric_dataset, split, OrderedDict()
        self.maps = OrderedDict()

    def __len__(self):
        return self.contract["counts"][self.split]

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        source_index = self.contract["selections"][self.split][index] if self.contract["selections"] else index
        sample = self.numeric.numeric_sample(source_index)
        size = self.contract["shard_size"]
        start, offset = index // size * size, index % size
        if start not in self.maps:
            shard = self.root / f"{self.split}/{start:09d}"
            marker = verify(shard, CACHE_SCHEMA, deep=False)
            expected = dict(
                split=self.split, start=start, count=min(size, len(self) - start), path=f"{self.split}/{start:09d}"
            )
            if marker.get("shard") != expected or marker.get("contract_sha256") != json_sha256(self.contract):
                raise ValueError("Shard index or cache identity mismatch")
            self.maps[start] = np.memmap(
                shard / "visual.uint16", mode="r", dtype="<u2", shape=(expected["count"], *LATENT_SHAPE)
            )
            if len(self.maps) > 2:
                self.maps.popitem(last=False)
        self.maps.move_to_end(start)
        value = torch.from_numpy(np.array(self.maps[start][offset], copy=True)).view(torch.bfloat16)
        _check_latent(value)
        sample["video_latents"] = value
        key = json_sha256(sample["instruction"])
        if key not in self.texts:
            self.texts[key] = torch.load(self.root / "text" / (key + ".pt"), map_location="cpu", weights_only=True)
            _check_text(self.texts[key])
            if len(self.texts) > 32:
                self.texts.popitem(last=False)
        sample.update({k: v[0].clone() for k, v in self.texts[key].items()})
        return sample
