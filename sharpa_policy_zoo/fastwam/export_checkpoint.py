# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Export a trained FastWAM checkpoint and its normalization as an inference package."""

import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

from omegaconf import OmegaConf

from sharpa_policy_protocol.spec import D01

from .data import Normalization
from .spec import dim_for_track


def export_checkpoint(config_path, checkpoint, output):
    """Publish weights and the exact training normalization without loading a model."""
    output = Path(output).resolve()
    assert not output.exists(), f"Output already exists: {output}"
    config = OmegaConf.load(config_path)
    stats_path = Path(config.paths.norm_stats)
    stats = json.loads(stats_path.read_text())
    normalization = Normalization(stats)
    if config.track != normalization.track or any(
        dimension != dim_for_track(config.track)
        for dimension in (
            config.model.proprio_dim,
            config.model.action_dit_config.action_dim,
            config.model.video_dit_config.action_dim,
        )
    ):
        raise ValueError("Track/model dimensions differ from the normalization")
    normalization_sha256 = hashlib.sha256(stats_path.read_bytes()).hexdigest()
    binding = OmegaConf.to_container(config.eval_binding, resolve=True) if config.get("eval_binding") else {}
    if binding.get("norm_stats_sha256") not in (None, normalization_sha256):
        raise ValueError("Normalization differs from the training binding")
    config.eval_binding = {**binding, "norm_stats_sha256": normalization_sha256}
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".fastwam-export-", dir=output.parent) as temporary:
        staging = Path(temporary) / "policy"
        staging.mkdir()
        shutil.copy2(checkpoint, staging / "weights.pt")
        shutil.copy2(stats_path, staging / "norm_stats.json")
        config.paths.norm_stats = str(output / "norm_stats.json")
        # Text embeddings are small and required by inference; pretrained VAE assets stay external.
        shutil.copytree(config.paths.text_cache, staging / "text_cache")
        config.paths.text_cache = str(output / "text_cache")
        OmegaConf.save(config, staging / "config.yaml")
        metadata = {
            "schema_version": "sharpa.v1",
            "embodiment": D01.name,
            "track": config.track,
            "action_representation": stats["action_mode"],
            "wire_actions": "absolute",
            "normalization_sha256": normalization_sha256,
            "pretrained_weights_root": str(config.paths.weights_root),
        }
        (staging / "EXPORT_COMPLETE.json").write_text(json.dumps(metadata, indent=2) + "\n")
        staging.rename(output)
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    export_checkpoint(args.config, args.checkpoint, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
