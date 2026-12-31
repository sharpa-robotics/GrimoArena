# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Fine-tune PyTorch pi0.5 on a dataset manifest; runs single-process or under torchrun.

Example (one node, 8 GPUs)::

    torchrun --nproc_per_node 8 -m sharpa_policy_zoo.pi05.train \
        --run_config sharpa_policy_zoo/pi05/configs/core.json \
        --manifest manifest.json --run_dir runs/pi05_core --pretrained pi05_base_pytorch

Arguments, checkpoints and ``--resume`` are those of ``sharpa_policy_zoo.pi0.train``, which trains both
models; the run config, or the saved one when resuming, must set ``"pi05": true``.
"""

from __future__ import annotations

from sharpa_policy_zoo.pi0 import train as pi0_train


def main(argv: list[str] | None = None) -> int:
    run = pi0_train.run_config_from_args(pi0_train.parse_args(argv))
    assert run.pi05, 'pi0.5 training needs a run config with "pi05": true'
    return pi0_train.main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
