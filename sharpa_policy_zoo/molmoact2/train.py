# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Fine-tune MolmoAct2 on a dataset manifest with MolmoAct2's own launcher; always run under torchrun.

Example (one node, 8 GPUs)::

    torchrun --standalone --nproc_per_node 8 -m sharpa_policy_zoo.molmoact2.train \
        --run_config sharpa_policy_zoo/molmoact2/configs/core.json --manifest manifest.json \
        --run_dir runs/molmoact2_core --pretrained /path/to/MolmoAct2

Rank 0 writes the run settings, the manifest and the H5 source file (episode lengths and LeRobot statistics) into
the run directory. Every rank then registers the D01 mixture, presents the training sessions as a LeRobot dataset
(``data.install_h5_source``) and runs ``launch_scripts/train_lerobot.py`` from the pinned MolmoAct2 checkout with
the README's full fine-tuning arguments. The launcher, trainer and checkpoints are MolmoAct2's own:
``<run_dir>/checkpoints/step<N>/`` holds the sharded model, optimizer and trainer state, and training resumes from
the latest one when relaunched with ``--resume``. ``export_checkpoint`` converts a step to Hugging Face format.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import os
import sys
import time
from pathlib import Path

from sharpa_policy_protocol.dataset import DatasetManifest
from sharpa_policy_zoo.molmoact2.d01_policy import (
    EXPERIMENTS_DIR,
    MolmoRunConfig,
    RunPaths,
    build_mixture,
    mixture_name,
    train_arguments,
)
from sharpa_policy_zoo.molmoact2.data import SOURCE_ENV, install_h5_source, write_source

logger = logging.getLogger(__name__)

# Command-line overrides of MolmoRunConfig fields, applied on top of --run_config.
_RUN_OVERRIDES = (
    "max_duration",
    "global_batch_size",
    "device_batch_size",
    "num_flow_timesteps",
    "num_workers",
    "save_interval",
    "frame_loading_backend",
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run_config", type=Path, default=None, help="MolmoRunConfig JSON; defaults if unset")
    parser.add_argument("--manifest", type=Path, default=None, help="Dataset manifest; required unless resuming")
    parser.add_argument("--data_root", type=Path, default=None, help="Relocate the manifest's session root")
    parser.add_argument("--run_dir", type=Path, required=True)
    parser.add_argument("--pretrained", type=Path, default=None, help="MolmoAct2 checkpoint (allenai/MolmoAct2)")
    parser.add_argument("--resume", action="store_true", help="Continue from the latest checkpoint of run_dir")
    parser.add_argument("--max_duration", type=int, default=None)
    parser.add_argument("--global_batch_size", type=int, default=None)
    parser.add_argument("--device_batch_size", type=int, default=None)
    parser.add_argument("--num_flow_timesteps", type=int, default=None)
    parser.add_argument("--num_workers", type=int, default=None)
    parser.add_argument("--save_interval", type=int, default=None)
    parser.add_argument("--frame_loading_backend", default=None)
    return parser.parse_args(argv)


def run_config_from_args(args) -> MolmoRunConfig:
    """Return the run settings: the saved ones when resuming, otherwise ``--run_config``; overrides apply to both."""
    if args.resume:
        run = MolmoRunConfig.load(args.run_dir.resolve())
    elif args.run_config is not None:
        run = MolmoRunConfig.from_json(args.run_config)
    else:
        run = MolmoRunConfig()
    overrides = {name: getattr(args, name) for name in _RUN_OVERRIDES if getattr(args, name) is not None}
    return dataclasses.replace(run, **overrides)


def has_checkpoints(paths: RunPaths) -> bool:
    folder = paths.save_folder
    return folder.is_dir() and any(path.name.startswith("step") for path in folder.iterdir())


def prepare_run_dir(args, run: MolmoRunConfig, paths: RunPaths) -> None:
    """Write the run's settings, manifest and H5 source file into the run directory."""
    if args.resume:
        assert has_checkpoints(paths), f"No checkpoint to resume in {paths.run_dir}"
        if args.data_root is not None:
            source = json.loads(paths.source.read_text())
            source["data_root"] = str(args.data_root.resolve())
            paths.source.write_text(json.dumps(source) + "\n")
        return
    assert args.manifest is not None, "--manifest is required unless resuming"
    assert not has_checkpoints(paths), f"{paths.run_dir} already has checkpoints; use --resume"
    paths.run_dir.mkdir(parents=True, exist_ok=True)
    run.save(paths.run_dir)
    paths.save()
    DatasetManifest.load(args.manifest, root=args.data_root).save(paths.manifest)
    logger.info("Computing statistics of the training sessions (%s quantiles)", run.quantiles)
    write_source(paths.source, paths.manifest, None, run.quantiles, run.track, run.relative_parts, run.action_horizon)


def wait_for_rank_zero(marker: Path, launch_id: str, timeout_s: float = 3600.0) -> None:
    """Wait until rank 0 has written ``launch_id`` to ``marker``; MolmoAct2 sets up the process group only later."""
    deadline = time.monotonic() + timeout_s
    while not (marker.is_file() and marker.read_text().strip() == launch_id):
        assert time.monotonic() < deadline, f"Rank 0 did not prepare the run directory within {timeout_s} s"
        time.sleep(5.0)


def use_upstream_launcher(run: MolmoRunConfig, paths: RunPaths):
    """Make MolmoAct2's launch_scripts importable, present the H5 source and register the D01 mixture.

    Returns:
        The ``launch_scripts.train_lerobot`` module.
    """
    assert (
        EXPERIMENTS_DIR / "launch_scripts" / "train_lerobot.py"
    ).is_file(), f"{EXPERIMENTS_DIR} is missing; run sharpa_policy_zoo/molmoact2/setup_env.sh"
    # Spawned DataLoader workers inherit sys.path; relative entries such as PYTHONPATH=. must stay valid.
    sys.path[:] = [str(Path(entry).resolve()) if entry else entry for entry in sys.path]
    if str(EXPERIMENTS_DIR) not in sys.path:
        sys.path.insert(0, str(EXPERIMENTS_DIR))
    os.environ["PYTHONPATH"] = os.pathsep.join(entry for entry in sys.path if entry)
    os.environ[SOURCE_ENV] = str(paths.source)
    # Paths the README configures; MOLMO_DATA_DIR is read for every dataset name, but only VLM data lives there.
    os.environ.setdefault("MOLMO_DATA_DIR", str(paths.run_dir / "molmo_data"))
    os.environ.setdefault("LEROBOT_VIDEO_BACKEND", "pyav")
    # All nodes already share the run directory (see wait_for_rank_zero); OLMo refuses multi-node saves without this.
    os.environ.setdefault("OLMO_SHARED_FS", "1")
    install_h5_source()
    import launch_scripts.data_mixtures as data_mixtures
    import launch_scripts.train_lerobot as train_lerobot

    data_mixtures.MOLMOACT2_LEROBOT_MIXTURES[mixture_name(run.track)] = lambda: build_mixture(run)
    return train_lerobot


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", force=True)
    args = parse_args(argv)
    assert "LOCAL_RANK" in os.environ, "Run under torchrun, as MolmoAct2's launcher requires"
    rank = int(os.environ["RANK"])
    run_dir = args.run_dir.resolve()
    run = run_config_from_args(args)
    if args.resume:
        paths = RunPaths.load(run_dir)
    else:
        assert args.pretrained is not None, "--pretrained is required unless resuming"
        paths = RunPaths(run_dir, args.pretrained.resolve())
    launch_id = json.dumps([os.environ.get("TORCHELASTIC_RUN_ID", ""), os.environ.get("MASTER_PORT", "")])
    marker = run_dir / "prepared"
    if rank == 0:
        prepare_run_dir(args, run, paths)
        if args.resume:
            run.save(run_dir)
        marker.write_text(launch_id + "\n")
    else:
        wait_for_rank_zero(marker, launch_id)
    train_lerobot = use_upstream_launcher(run, paths)
    sys.argv = [str(EXPERIMENTS_DIR / "launch_scripts" / "train_lerobot.py"), *train_arguments(run, paths)]
    train_lerobot.main()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
