# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Performance memory sampling and finite JSON diagnostics."""

import math
import os
import signal
import subprocess
import threading
import time
from pathlib import Path


def run_benchmark_process(command: list[str], log_path: Path, timeout: float) -> tuple[int, bool]:
    """Run one benchmark, terminating its process group on timeout or interruption.

    Args:
        command: Child command and arguments.
        log_path: File receiving the child's standard output and errors.
        timeout: Maximum runtime in seconds.
    Returns:
        Exit code and whether the child timed out.
    """
    with log_path.open("w") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            return process.wait(timeout=timeout), False
        except (subprocess.TimeoutExpired, KeyboardInterrupt) as exc:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            if isinstance(exc, KeyboardInterrupt):
                raise
            return -1, True


class MemorySampler:
    """Sample this PID's NVIDIA allocation; includes Warp and OVRTX, unlike Torch stats."""

    def __init__(self):
        self.samples = []
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self.stop_event.is_set():
            try:
                output = subprocess.check_output(
                    ["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"],
                    text=True,
                    timeout=3,
                )
                values = [
                    float(line.split(",")[1])
                    for line in output.splitlines()
                    if line.split(",")[0].strip() == str(os.getpid())
                ]
                if values:
                    self.samples.append((time.perf_counter(), sum(values)))
            except (OSError, ValueError, subprocess.SubprocessError):
                pass
            self.stop_event.wait(0.5)

    def peak(self, start=0):
        return max((mb for timestamp, mb in self.samples if timestamp >= start), default=None)


def json_finite(value):
    """Keep diagnostic reports writable even when a simulation diverges."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: json_finite(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_finite(item) for item in value]
    return value
