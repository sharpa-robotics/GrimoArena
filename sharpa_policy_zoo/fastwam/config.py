# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Compose and audit configuration as data, never Hydra-instantiate a model."""

import ast
import hashlib
import json
import subprocess
from pathlib import Path

from omegaconf import OmegaConf

from .spec import dim_for_track

ROOT = Path(__file__).resolve().parent


def upstream_root():
    import os

    return Path(os.environ.get("SHARPA_POLICY_UPSTREAM", ROOT / ".upstream")).resolve()


def compose_config(upstream=None, overlay=None):
    upstream = Path(upstream).resolve() if upstream is not None else upstream_root()
    base = OmegaConf.load(upstream / "configs/train.yaml")
    del base["defaults"]
    base["output_dir"] = "/REQUIRED/run/train"
    model = OmegaConf.load(upstream / "configs/model/fastwam.yaml")
    config = OmegaConf.merge(
        base,
        {"model": model},
        OmegaConf.load(overlay or ROOT / "configs/d01_mobile.yaml"),
    )
    OmegaConf.resolve(config)
    track = config.track
    dim = dim_for_track(track)
    if (
        config.model.action_dit_config.action_dim != dim
        or config.model.video_dit_config.action_dim != dim
        or config.model.proprio_dim != dim
    ):
        raise ValueError(f"D01 {track} model dimensions must be {dim}")
    for split in ("train", "val"):
        data = config.data[split]
        if split == "val" and config.get("validation_mode") == "none":
            if data is not None or config.eval_every != 0:
                raise ValueError("Train-only requires val=None and eval_every=0")
            continue
        if (
            data.horizon != 32
            or data.video_stride != 4
            or data.track != track
            or data.processor.action_output_dim != dim
            or data.processor.proprio_output_dim != dim
        ):
            raise ValueError("Unsupported D01 training cadence or action width")
        if data.text_mode == "prompt" and not config.model.load_text_encoder:
            raise ValueError(
                "Prompt mode requires a text encoder; a cache cannot be silently replaced by zero embeddings"
            )
    return config


def source_audit(upstream=None):
    upstream = Path(upstream).resolve() if upstream is not None else upstream_root()
    lock = json.loads((ROOT / "upstream.lock.json").read_text())
    checks = []
    try:
        if not (upstream / ".git").exists():
            raise FileNotFoundError("Exported snapshot; source hashes checked below")
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=upstream, text=True).strip()
        checks.append({
            "check": "upstream_commit",
            "ok": commit == lock["commit"],
            "value": commit,
        })
    except (OSError, subprocess.CalledProcessError) as error:
        checks.append({
            "check": "upstream_commit",
            "ok": not (upstream / ".git").exists(),
            "verification": "pinned-file-hashes" if not (upstream / ".git").exists() else "git-failed",
            "detail": str(error),
        })
    for name, expected in lock["source_hashes"].items():
        path = upstream / name
        actual = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
        checks.append({"check": name, "ok": actual == expected})
    from sharpa_policy_protocol.spec import CORE, D01, MOBILE

    checks.append({"check": "shared_mobile_contract", "ok": CORE.dim(D01) == 66 and MOBILE.dim(D01) == 69})
    for path in sorted(ROOT.glob("*.py")):
        ast.parse(path.read_text(), filename=str(path))
    checks.append({"check": "adapter_python_syntax", "ok": True})
    # Check a real upstream model contract without importing its runtime.
    model_path = upstream / "src/fastwam/models/wan22/fastwam.py"
    tree = ast.parse(model_path.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "FastWAM")
    infer = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "infer_action")
    names = {a.arg for a in infer.args.args}
    checks.append({
        "check": "infer_action_signature",
        "ok": {
            "prompt",
            "input_image",
            "action_horizon",
            "proprio",
            "context",
            "context_mask",
            "sigma_shift",
        }.issubset(names),
    })
    return checks
