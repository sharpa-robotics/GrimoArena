# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The pinned TouchWAM checkout and how the D01 entry points run its scripts and Hydra configs.

Only the standard library is imported here, so ``policy_model`` can use it before TouchWAM is imported.
"""

from __future__ import annotations

import importlib.util
import os
import shutil
from pathlib import Path
from types import ModuleType

UPSTREAM_DIR = Path(os.environ.get("SHARPA_POLICY_UPSTREAM") or Path(__file__).resolve().parent / ".upstream")
"""TouchWAM checkout made by setup_env.sh (``scripts/`` and ``configs/`` are not part of the installed package).
``SHARPA_POLICY_UPSTREAM`` selects the checkout built into a shared environment instead."""

CONFIGS = Path(__file__).resolve().parent / "configs"
"""D01 Hydra configs: ``<track>.yaml`` (composed on top of TouchWAM's ``touchwam/posttrain``) and
``dataloader/d01_grimo24.yaml``."""


def run_paths(run_dir: Path) -> dict[str, Path]:
    """Files ``prepare`` writes into a run directory and ``train`` reads."""
    run_dir = Path(run_dir)
    return {
        "prepared_dir": run_dir / "prepared",
        "stats_path": run_dir / "prepared" / "normalization_stats.json",
        "text_cache_dir": run_dir / "text_cache",
    }


def dataloader_overrides(run_dir: Path) -> list[str]:
    """Hydra overrides that point the dataloader config at a run directory's prepared data."""
    return [f"dataloader.{key}={path}" for key, path in run_paths(run_dir).items()]


def set_runtime_env(pretrained: Path | None = None) -> None:
    """Environment of TouchWAM's own launch scripts; ``pretrained`` is the TouchWAM-Pretrain directory.

    The posttrain recipe reads the initial weights from ``TOUCHWAM_PRETRAIN_CKPT`` and the frozen tactile encoder
    (bundled with the checkpoint) from ``TOUCHWAM_TACTILE_ENCODER_ROOT``.
    """
    if pretrained is not None:
        pretrained = Path(pretrained).resolve()
        os.environ["TOUCHWAM_PRETRAIN_CKPT"] = str(pretrained)
        os.environ["TOUCHWAM_TACTILE_ENCODER_ROOT"] = str(pretrained / "tactile_encoder")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    # DeepSpeed probes nvcc on import; runtime-only CUDA images have none (TouchWAM uses a torch optimizer).
    cuda_home = os.environ.get("CUDA_HOME", "/usr/local/cuda")
    if not (Path(cuda_home) / "bin" / "nvcc").exists() and shutil.which("nvcc") is None:
        os.environ.setdefault("DS_IGNORE_CUDA_DETECTION", "1")


def load_script(relative: str) -> ModuleType:
    """Load one of TouchWAM's scripts (e.g. ``scripts/train.py``) from the checkout as a module."""
    path = UPSTREAM_DIR / relative
    assert path.is_file(), f"{path} not found; run sharpa_policy_zoo/touchwam/setup_env.sh"
    spec = importlib.util.spec_from_file_location(f"touchwam_upstream_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def compose(config_name: str, overrides: list[str]):
    """Compose a D01 config (``CONFIGS``) with TouchWAM's own configs on the search path, as ``train`` does."""
    from hydra import compose as hydra_compose
    from hydra import initialize_config_dir

    with initialize_config_dir(config_dir=str(CONFIGS), version_base=None):
        return hydra_compose(
            config_name=config_name, overrides=[f"hydra.searchpath=[file://{UPSTREAM_DIR / 'configs'}]", *overrides]
        )
