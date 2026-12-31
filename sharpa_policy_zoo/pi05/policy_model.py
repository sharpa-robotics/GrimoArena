# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Serve a fine-tuned PyTorch pi0.5 run directory or export as a benchmark policy.

Arguments are those of ``sharpa_policy_zoo.pi0.policy_model``, which serves both models; the run directory
must hold a pi0.5 run config.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from sharpa_policy_zoo.pi0 import policy_model as pi0_policy_model
from sharpa_policy_zoo.pi0.d01_policy import Pi0RunConfig


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--run_dir", type=Path, default=None)
    run_dir = parser.parse_known_args(argv)[0].run_dir
    if run_dir is not None:
        assert Pi0RunConfig.load(run_dir).pi05, f"{run_dir} is not a pi0.5 run"
    return pi0_policy_model.main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
