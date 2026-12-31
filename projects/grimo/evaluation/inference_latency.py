# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Print the measured inference latency of a benchmark policy in seconds.

python -m projects.grimo.evaluation.inference_latency pi0
"""

from __future__ import annotations

import argparse
import yaml
from pathlib import Path

LATENCIES = Path(__file__).with_name("inference_latency.yaml")


def inference_latency_s(policy: str) -> float:
    """Return the latency recorded in inference_latency.yaml for a policy name as in ``run.json``."""
    latencies = yaml.safe_load(LATENCIES.read_text())["policies"]
    assert policy in latencies, (
        f"No inference latency for {policy!r} in {LATENCIES.name}: measure it with sharpa_bench.offline_eval and add"
        " it, or give eval_checkpoint.sh the seconds in INFERENCE_LATENCY_S (0 pauses the simulation during inference)"
    )
    return float(latencies[policy])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("policy")
    print(inference_latency_s(parser.parse_args().policy))
