# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Migrate the pinned official checkpoint into a new mobile69 initialization bundle."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--upstream-root", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    from phoenix_d01.gpu import require_gpu

    require_gpu(args.device)
    from phoenix_d01.checkpoint import migrate_pretrain, save_initialization
    from phoenix_d01.d01_policy import build_d01_model
    from phoenix_d01.io import verify
    from phoenix_d01.prepare import PREPARED_SCHEMA

    verify(args.prepared, PREPARED_SCHEMA)
    config = args.prepared / "core.json"
    model = build_d01_model(config, args.upstream_root, device=args.device, load_text_encoder=False)
    report = migrate_pretrain(model, args.source, config)
    marker = save_initialization(
        model, args.output, config, args.prepared / "normalization.json", args.prepared / "manifest.json", report
    )
    print(json.dumps(marker))


if __name__ == "__main__":
    main()
