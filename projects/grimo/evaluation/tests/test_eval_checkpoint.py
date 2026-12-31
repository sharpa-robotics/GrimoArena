# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Tests of eval_checkpoint.sh with stand-ins for the policy server, the simulation and the evaluation modules."""

import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "eval_checkpoint.sh"

ARENA_PYTHON = """
import json, os, pathlib, sys, time
if sys.argv[1] != "-m":
    os.execv(sys.executable, [sys.executable, *sys.argv[1:]])
module, args = sys.argv[2].rsplit(".", 1)[-1], sys.argv[3:]
with open(os.environ["CALLS"], "a") as calls:
    calls.write(json.dumps([module, *args, os.getpid()]) + "\\n")
if module == "eval_store" and args[0] == "scope":
    print("_T21")
elif module == "grimo_eval":
    run = {"environment_builder": {"num_envs": 1}, "policy": {}}
    pathlib.Path(args[args.index("--out") + 1]).write_text(json.dumps({"runs": {"T21_A_l00": run}}))
elif module == "experiment_runner":
    pathlib.Path(args[args.index("--output_dir") + 1]).mkdir(parents=True)
    time.sleep(float(os.environ["RUNNER_SECONDS"]))
"""
SERVER_PYTHON = """
import socket, sys, time
listener = socket.create_server(("127.0.0.1", int(sys.argv[sys.argv.index("--port") + 1])))
while True:
    listener.accept()[0].close()
"""


def _executable(path: Path, source: str) -> None:
    path.parent.mkdir(parents=True)
    path.write_text(f"#!{sys.executable}\n{source}")
    path.chmod(0o755)


def _checkout(root: Path) -> list[str]:
    """Write a checkout and a trained run around stand-ins and return the command that evaluates the run."""
    script = root / "arena/projects/grimo/evaluation/eval_checkpoint.sh"
    script.parent.mkdir(parents=True)
    shutil.copy(SCRIPT, script)
    _executable(root / "arena/.venv/bin/python", ARENA_PYTHON)
    _executable(root / "env dir/project/.venv/bin/python", SERVER_PYTHON)
    run = root / "runs/pi0/run"
    (run / "train/checkpoints/5").mkdir(parents=True)
    (run / "source").mkdir()
    record = {"policy": "pi0", "track": "mobile", "env_dir": str(root / "env dir"), "upstream": None, "data_root": "/d"}
    (run / "run.json").write_text(json.dumps(record))
    return ["bash", str(script), str(run), "5", "h25"]


def _free_gpu() -> int:
    """Return a GPU index whose server port, 8100 + index, is free."""
    for gpu in range(400, 900):
        with socket.socket() as listener:
            if listener.connect_ex(("127.0.0.1", 8100 + gpu)):
                return gpu
    raise AssertionError("No free port")


def _environment(root: Path, runner_seconds: float) -> dict:
    return {
        **os.environ,
        "SHARPA_BENCH_ROOT": str(root / "bench"),
        "CALLS": str(root / "calls"),
        "RUNNER_SECONDS": str(runner_seconds),
    }


def _calls(root: Path) -> dict[str, list]:
    path = root / "calls"
    lines = path.read_text().splitlines() if path.is_file() else []
    return {call[0]: call[1:] for call in map(json.loads, lines)}


def test_refuses_a_port_that_another_server_uses(tmp_path):
    command = _checkout(tmp_path)
    gpu = _free_gpu()
    with socket.create_server(("127.0.0.1", 8100 + gpu)):
        result = subprocess.run(
            [*command, str(gpu)], env=_environment(tmp_path, 0), capture_output=True, text=True, timeout=60
        )
    assert result.returncode == 1 and f"Port {8100 + gpu} of GPU {gpu} is in use" in result.stdout
    assert not _calls(tmp_path)


def test_evaluates_into_a_directory_named_after_the_selected_tasks(tmp_path):
    gpu = _free_gpu()
    command = [*_checkout(tmp_path), str(gpu), "T21"]
    result = subprocess.run(command, env=_environment(tmp_path, 0), capture_output=True, text=True, timeout=60)
    assert result.returncode == 0 and "EVAL_DONE" in result.stdout, result.stdout + result.stderr
    calls = _calls(tmp_path)
    assert calls["eval_store"][:3] == ["finish", "--eval_dir", calls["eval_store"][2]]
    assert calls["eval_store"][2].endswith("bench/evals/pi0/run/grimo24_v1_step5_h25_T21")
    with socket.socket() as probe:
        assert probe.connect_ex(("127.0.0.1", 8100 + gpu)), "The server still runs"


def test_an_interrupt_stops_the_server_and_the_runner(tmp_path):
    gpu = _free_gpu()
    command = [*_checkout(tmp_path), str(gpu)]
    script = subprocess.Popen(command, env=_environment(tmp_path, 300), stdout=subprocess.PIPE, text=True)
    deadline = time.monotonic() + 60
    while "experiment_runner" not in _calls(tmp_path):
        assert script.poll() is None and time.monotonic() < deadline
        time.sleep(0.1)
    runner = _calls(tmp_path)["experiment_runner"][-1]
    script.send_signal(signal.SIGINT)
    assert script.wait(timeout=30) == 130
    with socket.socket() as probe:
        assert probe.connect_ex(("127.0.0.1", 8100 + gpu)), "The server still runs"
    assert not Path(f"/proc/{runner}").exists(), "The runner still runs"
