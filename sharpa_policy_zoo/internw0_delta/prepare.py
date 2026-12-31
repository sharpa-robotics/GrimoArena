# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Prepare a D01 InternW0-delta run: source identity, train-only statistics, Hydra configs and text cache.

Writes under ``--out``: ``d01_source/`` (manifest copy and H5 inventory that bind statistics and caches),
``statistics.json``, ``hydra/{data,task}/d01.yaml`` and, unless ``--skip-text-cache``, the T5 prompt cache
``text_embed/``.
"""

from __future__ import annotations

import argparse
import json
import os
import runpy
import sys
from pathlib import Path

from sharpa_policy_zoo.internw0_delta.contract import ACTION_MODES, MIXED_ACTION_MODE


def prepared_paths(out: Path) -> dict[str, Path]:
    out = Path(out).resolve()
    return dict(
        source=out / "d01_source",
        stats=out / "statistics.json",
        hydra=out / "hydra",
        text_cache=out / "text_embed",
    )


def upstream_root(path: str | Path | None) -> Path:
    """Upstream InternW0-Delta checkout: the given path, $SHARPA_POLICY_UPSTREAM, or this package's .upstream."""
    candidates = [path, os.environ.get("SHARPA_POLICY_UPSTREAM"), Path(__file__).with_name(".upstream")]
    for candidate in candidates:
        if candidate and (Path(candidate) / "scripts" / "train.py").is_file():
            return Path(candidate).resolve()
    raise FileNotFoundError("InternW0-Delta checkout not found; run setup_env.sh or pass --upstream")


def run_upstream_script(upstream: Path, script: str, overrides: list[str], environment: dict[str, str]) -> None:
    """Run an upstream Hydra entry point in this process with ``overrides`` as its command line."""
    os.environ.update(environment)
    for path in (upstream / "src", upstream):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    previous = sys.argv
    sys.argv = [str(upstream / script), *overrides]
    try:
        runpy.run_path(str(upstream / script), run_name="__main__")
    finally:
        sys.argv = previous


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", "--data_root", type=Path, default=None)
    parser.add_argument("--track", choices=("core", "mobile"), default="mobile")
    parser.add_argument("--action-mode", choices=ACTION_MODES, default=MIXED_ACTION_MODE)
    parser.add_argument("--weights-root", type=Path, default=None, help="Backbone layout of upstream docs/models.md")
    parser.add_argument("--upstream", type=Path, default=None)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--skip-text-cache", action="store_true")
    args = parser.parse_args(argv)

    from sharpa_policy_zoo.internw0_delta.recipe import weight_environment, write_hydra_configs
    from sharpa_policy_zoo.internw0_delta.source import write_source_identity
    from sharpa_policy_zoo.internw0_delta.stats import write_statistics

    paths = prepared_paths(args.out)
    info = write_source_identity(paths["source"], args.manifest, args.data_root, args.track, args.action_mode)
    stats = write_statistics(paths["source"], paths["stats"])
    write_hydra_configs(
        paths["hydra"],
        track=args.track,
        source_dir=paths["source"],
        stats_path=paths["stats"],
        text_cache_dir=paths["text_cache"],
    )
    print(json.dumps({"source": info, "statistics": stats["d01"]}, indent=1), flush=True)
    if not args.skip_text_cache:
        assert args.weights_root is not None, "--weights-root is required for the text cache"
        upstream = upstream_root(args.upstream)
        overrides = [f"hydra.searchpath=[file://{paths['hydra'].resolve()}]", "task=d01"]
        run_upstream_script(upstream, "tools/text_cache.py", overrides, weight_environment(args.weights_root))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
