# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Check the shared simulation CUDA runtime without teleoperation or a scene."""

import json


def check_cuda_runtime() -> dict:
    """Exercise the CUDA fusion compiler used by simulation coordinate transforms."""
    try:
        import torch

        from sharpa_d01.runtime import load_cuda_compiler_libraries

        load_cuda_compiler_libraries()
        from isaaclab.utils.math import quat_apply_inverse

        q_W_S = torch.tensor([[0.0, 0.0, 0.0, 1.0]], device="cuda")
        force_W = torch.tensor([[1.0, 2.0, 3.0]], device="cuda")
        # Repeated calls trigger TorchScript's CUDA fusion compiler.
        for _ in range(5):
            force_S = quat_apply_inverse(q_W_S, force_W)
        torch.testing.assert_close(force_S, force_W)
        torch.cuda.synchronize()
        return {"simulation_cuda_compile": True}
    except Exception as error:
        return {"simulation_cuda_error": str(error)}


def main() -> int:
    checks = check_cuda_runtime()
    print(json.dumps(checks, indent=2))
    return int("simulation_cuda_error" in checks)


if __name__ == "__main__":
    raise SystemExit(main())
