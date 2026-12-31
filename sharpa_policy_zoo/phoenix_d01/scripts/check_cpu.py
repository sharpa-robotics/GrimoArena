# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Run local CPU checks with CUDA hidden; no real architecture or checkpoint is loaded."""

import argparse
import ast
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=ROOT / "evidence")
    output = parser.parse_args().output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ.pop("PHOENIX_ALLOW_GPU", None)
    env = {
        **os.environ,
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPATH": str(ROOT / "src"),
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }
    paths = list((ROOT / "src").rglob("*.py")) + list((ROOT / "scripts").glob("*.py"))
    for path in paths:
        ast.parse(path.read_text(), filename=str(path))
    entries = ["prepare", "plan", "initialize", "precompute", "pilot", "train", "artifacts", "server"]
    helps = []
    for name in entries:
        result = subprocess.run(
            [sys.executable, "-B", "-m", "phoenix_d01." + name, "--help"],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        if result.returncode:
            raise RuntimeError(result.stderr)
        helps.append(name)
    result = subprocess.run(
        [sys.executable, "-B", "-m", "pytest", "-q", "tests", "--junitxml=" + str(output / "cpu-tests.xml")],
        cwd=ROOT,
        env=env,
        text=True,
    )
    if result.returncode:
        raise SystemExit(result.returncode)
    import importlib.metadata as metadata

    report = dict(
        passed=True,
        scope="CPU synthetic H5/tiny optimizer/export/protocol checks only",
        ast_files=len(paths),
        cli_help=helps,
        gpu_visible=False,
        real_model_loaded=False,
        versions={
            name: metadata.version(name) for name in ["torch", "torchvision", "numpy", "h5py", "pytest", "websockets"]
        },
        runtime_note="CPU packages borrowed read-only; this is not the pinned GPU runtime",
        timestamp=time.time(),
    )
    (output / "cpu-verification.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
