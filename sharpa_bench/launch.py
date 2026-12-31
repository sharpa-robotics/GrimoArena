# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Build policy environments, train benchmark policies and check them end to end.

    .venv/bin/python -m sharpa_bench.launch env <policy> [--rebuild_incomplete]
    .venv/bin/python -m sharpa_bench.launch smoke <policy> --track core --manifest <manifest> [--gpus 1] [--pretrained <dir>]
    .venv/bin/python -m sharpa_bench.launch train <policy> --track core --manifest <manifest> [--gpus 8] [--name tag] [--detach]
        [-- <train args>]
    .venv/bin/python -m sharpa_bench.launch node <run_dir>
    .venv/bin/python -m sharpa_bench.launch status [<policy>]

State lives under ``$SHARPA_BENCH_ROOT`` (default ``~/sharpa_bench``). The root holds ``python/`` (uv-managed interpreters), ``envs/<env>/<hash>/`` (one
immutable environment per environment definition), ``pretrained/``, ``wheels/<env>/`` (slow downloads used by
setup_env.sh), ``runs/<policy>/<run_id>/`` and ``evals/``.
An environment is identified by the hash of its definition files, so changing a
dependency builds a new directory and old runs keep theirs.
``train`` snapshots this checkout's benchmark packages into the run directory, writes ``run.json`` and then runs
``node`` on this machine; the other nodes of a multi-node job run ``node`` on the same run directory.
``smoke`` builds the environment if needed, trains a few steps on the first sessions of a manifest, serves the
result and replays the start of one recorded episode through the policy server.
"""

from __future__ import annotations

import argparse
import datetime
import fcntl
import getpass
import hashlib
import json
import os
import shlex
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("SHARPA_BENCH_ROOT") or Path.home() / "sharpa_bench").absolute()
ENV_FILES = ("pyproject.toml", "uv.lock", "setup_env.sh", "requirements.txt", ".python-version")
SOURCE_DIRS = ("sharpa_policy_protocol", "sharpa_policy_zoo", "sharpa_bench")
UPSTREAM_DIRS = (".upstream", "Isaac-GR00T")
"""Upstream checkouts created by ``setup_env.sh``, looked up in this order inside an environment's project directory."""


def lock_mirrors() -> list[tuple[str, str]]:
    """Return the download mirrors in ``SHARPA_BENCH_LOCK_MIRRORS`` as (original URL prefix, mirror URL prefix) pairs.

    The variable holds ``<original>=<mirror>`` entries separated by spaces, for nodes that cannot reach the URLs in
    uv.lock. uv still checks every downloaded file against the hash in the lock.
    """
    pairs = [entry.partition("=") for entry in os.environ.get("SHARPA_BENCH_LOCK_MIRRORS", "").split()]
    for original, _, mirror in pairs:
        assert original and mirror, "SHARPA_BENCH_LOCK_MIRRORS takes <original URL prefix>=<mirror URL prefix> entries"
    return [(original, mirror) for original, _, mirror in pairs]


def load_registry() -> dict:
    """Return the ``policies`` mapping of ``sharpa_policy_zoo/registry.yaml``."""
    import yaml

    return yaml.safe_load((REPO / "sharpa_policy_zoo" / "registry.yaml").read_text())["policies"]


def policy_entry(policy: str) -> dict:
    """Return the registry entry of a policy that has a training command."""
    registry = load_registry()
    assert policy in registry, f"unknown policy {policy!r}; registered: {', '.join(registry)}"
    entry = registry[policy]
    assert "train" in entry, f"{policy} has no train command in registry.yaml (status: {entry.get('status')})"
    return entry


def env_name(policy: str) -> str:
    """Return the environment definition directory used by ``policy`` (``env`` in the registry, else its own)."""
    entry = load_registry().get(policy, {})
    if entry.get("category") != "Agent" or "env" not in entry:
        entry = policy_entry(policy)
    return entry.get("env", policy)


def env_definition_dir(env: str) -> Path:
    """Locate a shared agent runtime or a policy-specific environment definition."""
    if env == "agent_program":
        return REPO / "sharpa_bench" / "agents"
    return REPO / "sharpa_policy_zoo" / env


def env_definition_files(env: str) -> list[Path]:
    """Return the files that define its environment."""
    source = env_definition_dir(env)
    files = [source / name for name in ENV_FILES if (source / name).is_file()]
    assert source / "setup_env.sh" in files, f"{source}/setup_env.sh is missing"
    return files


def env_hash(env: str) -> str:
    """Return the 12-character hash of an environment definition (file names and contents)."""
    digest = hashlib.sha256()
    for path in env_definition_files(env):
        digest.update(path.name.encode() + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()[:12]


def env_dir(env: str) -> Path:
    """Return the shared directory of the current definition of ``env``."""
    return ROOT / "envs" / env / env_hash(env)


def venv_python(directory: Path) -> Path:
    """Return the interpreter of the environment built in ``directory``."""
    return directory / "project" / ".venv" / "bin" / "python"


def packages_fingerprint(directory: Path) -> str:
    """Return a hash of the installed distributions (dist-info names) of an environment."""
    names = []
    for site_packages in sorted((directory / "project" / ".venv" / "lib").glob("python*/site-packages")):
        names += sorted(p.name for p in site_packages.iterdir() if p.name.endswith((".dist-info", ".egg-info")))
    return hashlib.sha256("\n".join(names).encode()).hexdigest()[:16]


def locked_versions(lock: Path) -> dict[str, str]:
    """Return the package versions recorded in a uv.lock file, keyed by package name."""
    import tomllib

    packages = tomllib.loads(lock.read_text()).get("package", [])
    return {package["name"]: package.get("version", "") for package in packages}


def upstream_dir(directory: Path) -> Path | None:
    """Return the upstream checkout inside an environment, if it has one."""
    for name in UPSTREAM_DIRS:
        if (directory / "project" / name).is_dir():
            return directory / "project" / name
    return None


def git_output(*args: str) -> str:
    """Return the stripped output of a git command run in this checkout."""
    return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True, check=True).stdout.strip()


def utc_now() -> str:
    """Return the current UTC time as an ISO 8601 string."""
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def build_env(policy: str, rebuild_incomplete: bool) -> Path:
    """Build the shared environment of ``policy`` unless a complete one exists, and return its directory.

    The environment is built in place because virtual environments record absolute paths. A directory without
    ``READY`` is a failed or running build: it is only removed with ``rebuild_incomplete``.
    """
    env = env_name(policy)
    target = env_dir(env)
    if (target / "READY").is_file():
        print(f"{env}: {target} is ready")
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target.parent / ".build.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if target.exists():
            assert rebuild_incomplete, f"{target} exists without READY (failed build?); rerun with --rebuild_incomplete"
            assert target.parent.parent == ROOT / "envs" and len(target.name) == 12
            shutil.rmtree(target)
        project = target / "project"
        project.mkdir(parents=True)
        for path in env_definition_files(env):
            shutil.copy2(path, project / path.name)
        lock = project / "uv.lock"
        if lock.is_file():
            text = lock.read_text()
            for original, mirror in lock_mirrors():
                text = text.replace(f'url = "{original}', f'url = "{mirror}')
            lock.write_text(text)
        environment = dict(os.environ)
        # Wheels that download slowly are kept in wheels/<env>/; setup scripts take flash-attn through this variable.
        for wheel in sorted((ROOT / "wheels" / env).glob("flash_attn-*.whl")):
            environment.setdefault("FLASH_ATTN_WHEEL", str(wheel))
        environment.pop("UV_PROJECT_ENVIRONMENT", None)
        environment.pop("VIRTUAL_ENV", None)
        environment.update(
            UV_PYTHON_INSTALL_DIR=str(ROOT / "python"),
            UV_PYTHON_PREFERENCE="only-managed",
            UV_LINK_MODE="copy",
            # Install exactly the locked versions; never re-resolve against whichever index is configured.
            UV_FROZEN="1",
            # Upstream checkouts only need code; their Git LFS media download slowly from GitHub.
            GIT_LFS_SKIP_SMUDGE="1",
        )
        print(f"{env}: building {target} (log: {target / 'setup.log'})", flush=True)
        with open(target / "setup.log", "w") as log:
            result = subprocess.run(
                ["bash", str(project / "setup_env.sh")],
                cwd=project,
                env=environment,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        assert (
            result.returncode == 0
        ), f"setup_env.sh failed with exit code {result.returncode}; see {target / 'setup.log'}"
        source_lock = env_definition_dir(env) / "uv.lock"
        if source_lock.is_file():
            # uv re-locks when the build's package index differs from the one recorded in uv.lock; the versions
            # must still be the locked ones.
            expected, built = locked_versions(source_lock), locked_versions(project / "uv.lock")
            changed = sorted(name for name in expected.keys() | built.keys() if expected.get(name) != built.get(name))
            assert not changed, "installed versions differ from uv.lock: " + ", ".join(
                f"{name} {expected.get(name)} -> {built.get(name)}" for name in changed
            )
        probe = (
            "import json, platform, torch; print(json.dumps({'python': platform.python_version(),"
            " 'torch': torch.__version__, 'cuda': torch.version.cuda, 'gpus': torch.cuda.device_count()}))"
        )
        if env == "agent_program":
            probe = (
                "import json, platform, cv2, msgpack, numpy, PIL, requests, scipy, yaml, websockets;"
                " print(json.dumps({'python': platform.python_version()}))"
            )
        check = subprocess.run(
            [str(venv_python(target)), "-c", probe],
            capture_output=True,
            text=True,
        )
        assert check.returncode == 0, f"environment check failed:\n{check.stderr[-2000:]}"
        info = json.loads(check.stdout.strip().splitlines()[-1])
        info.update(
            env=env,
            hash=target.name,
            files=[path.name for path in env_definition_files(env)],
            git_commit=git_output("rev-parse", "HEAD"),
            built_by=f"{os.environ.get('SHARPA_USER') or getpass.getuser()}@{socket.gethostname()}",
            built_at=utc_now(),
            packages_fingerprint=packages_fingerprint(target),
        )
        (target / "ENV_INFO.json").write_text(json.dumps(info, indent=2) + "\n")
        (target / "READY").write_text(info["built_at"] + "\n")
    print(f"{env}: ready at {target}: {info}")
    return target


def checked_env(env: str, directory: Path) -> Path:
    """Return ``directory`` after checking that it is a complete, unmodified environment."""
    assert (
        directory / "READY"
    ).is_file(), f"{directory} is not built; run: .venv/bin/python -m sharpa_bench.launch env <policy>"
    info = json.loads((directory / "ENV_INFO.json").read_text())
    assert info["packages_fingerprint"] == packages_fingerprint(
        directory
    ), f"installed packages of {directory} changed after it was built; do not install into shared environments"
    return directory


def manifest_path(name: str) -> Path:
    """Return the absolute path of an existing manifest file."""
    path = Path(name)
    assert path.is_file(), f"manifest {path} not found; pass the path of a manifest.json"
    return path.resolve()


def snapshot_source(run_dir: Path) -> dict:
    """Copy the benchmark packages of this checkout into ``run_dir/source`` and return their git state."""
    files = git_output("ls-files", "-co", "--exclude-standard", "--", *SOURCE_DIRS).splitlines()
    for name in files:
        source = REPO / name
        if source.is_file():
            destination = run_dir / "source" / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
    dirty = git_output("status", "--porcelain", "--", *SOURCE_DIRS)
    if dirty:
        (run_dir / "source.diff").write_text(git_output("diff", "HEAD", "--", *SOURCE_DIRS) + "\n")
    return {"git_commit": git_output("rev-parse", "HEAD"), "git_dirty": bool(dirty), "source_files": len(files)}


def train(args: argparse.Namespace) -> tuple[Path, int]:
    """Prepare a run directory for ``args.policy``, start it on this machine and return it with the exit code.

    The exit code is 0 for a detached run.
    """
    entry = policy_entry(args.policy)
    assert args.track in entry["tracks"], f"{args.policy} supports tracks {entry['tracks']}, not {args.track}"
    env = env_name(args.policy)
    directory = checked_env(env, env_dir(env))
    manifest = manifest_path(args.manifest)
    # The run executes in its own source snapshot, so every path it uses must be absolute.
    data_root = os.path.abspath(args.data_root or manifest.parent / json.loads(manifest.read_text())["root"])
    pretrained = args.pretrained
    if pretrained is None and entry.get("pretrained"):
        pretrained = str(ROOT / "pretrained" / entry["pretrained"])
    if pretrained is not None:
        assert Path(pretrained).exists(), f"pretrained weights {pretrained} not found"
        pretrained = os.path.abspath(pretrained)

    run_id = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ") + f"_{args.track}"
    if args.name:
        run_id += f"_{args.name}"
    run_dir = ROOT / "runs" / args.policy / run_id
    run_dir.mkdir(parents=True)
    (run_dir / "logs").mkdir()
    # The run's copy names the session directory absolutely: a relative root, such as the released dataset's ".",
    # would otherwise resolve against the run directory.
    run_manifest = json.loads(manifest.read_text())
    run_manifest["root"] = data_root
    (run_dir / "manifest.json").write_text(json.dumps(run_manifest, indent=2, ensure_ascii=False) + "\n")
    source_state = snapshot_source(run_dir)
    upstream = upstream_dir(directory)
    placeholders = dict(
        torchrun="{torchrun}",
        python=venv_python(directory),
        out=run_dir / "train",
        run_dir=run_dir,
        manifest=run_dir / "manifest.json",
        data_root=data_root,
        track=args.track,
        pretrained=pretrained,
        pretrained_root=ROOT / "pretrained",
        upstream=upstream,
        gpus=args.gpus,
    )
    command = entry["train"].format(**placeholders)
    if args.train_args:
        command += " " + shlex.join(args.train_args)
    run = {
        "policy": args.policy,
        "run_id": run_id,
        "track": args.track,
        "env": env,
        "env_dir": str(directory),
        "upstream": str(upstream) if upstream else None,
        "manifest": getattr(args, "manifest_source", args.manifest),
        "data_root": data_root,
        "pretrained": pretrained,
        "gpus_per_node": args.gpus,
        "nodes": args.nodes,
        "prepare": entry["prepare"].format(**placeholders) if "prepare" in entry else None,
        "command": command,
        "environment": getattr(args, "environment", {}),
        "created_by": os.environ.get("SHARPA_USER") or getpass.getuser(),
        "created_at": utc_now(),
        "host": socket.gethostname(),
        "status": "prepared",
        **source_state,
    }
    (run_dir / "run.json").write_text(json.dumps(run, indent=2) + "\n")
    print(f"run directory: {run_dir}", flush=True)
    if args.detach:
        # The child keeps its own copy of the log descriptor after this handle closes.
        with open(run_dir / "logs" / "launch.log", "w") as log:
            subprocess.Popen(
                [sys.executable, "-m", "sharpa_bench.launch", "node", str(run_dir)],
                cwd=REPO,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        print(f"started in the background; follow {run_dir / 'logs' / 'node0.log'}")
        return run_dir, 0
    return run_dir, node(run_dir)


def update_run(run_dir: Path, **fields) -> None:
    """Merge ``fields`` into ``run_dir/run.json``."""
    path = run_dir / "run.json"
    run = json.loads(path.read_text())
    run.update(fields)
    path.write_text(json.dumps(run, indent=2) + "\n")


def run_environment(run: dict, run_dir: Path, gpus: int) -> dict:
    """Return the process environment of a run's commands: its source snapshot, environment and weight caches."""
    directory = Path(run["env_dir"])
    environment = dict(os.environ)
    environment.pop("VIRTUAL_ENV", None)
    environment.update(
        PYTHONPATH=str(run_dir / "source"),
        PATH=f"{venv_python(directory).parent}:{environment.get('PATH', '')}",
        NUM_GPUS=str(gpus),
    )
    # Weights come from the pretrained directory; the Hugging Face and torchvision caches live there too. Without a
    # prepared Hugging Face cache, downloads stay allowed.
    hf_home = ROOT / "pretrained" / "hf_home"
    if hf_home.is_dir():
        environment.setdefault("HF_HOME", str(hf_home))
        environment.setdefault("HF_HUB_OFFLINE", "1")
    environment.setdefault("TORCH_HOME", str(ROOT / "pretrained" / "torch_home"))
    if run["upstream"]:
        environment.update(SHARPA_POLICY_UPSTREAM=run["upstream"], GR00T_SRC=run["upstream"])
    environment.update({name: str(value) for name, value in run.get("environment", {}).items()})
    return environment


def node(run_dir: Path) -> int:
    """Run the training command of a prepared run on this node and return its exit code.

    Cluster schedulers such as Alibaba Cloud DLC set WORLD_SIZE, RANK and MASTER_ADDR for multi-node jobs.
    """
    run_dir = run_dir.resolve()
    run = json.loads((run_dir / "run.json").read_text())
    directory = checked_env(run["env"], Path(run["env_dir"]))
    nodes = int(os.environ.get("WORLD_SIZE", "1")) if "MASTER_ADDR" in os.environ else 1
    rank = int(os.environ.get("RANK", "0")) if nodes > 1 else 0
    assert nodes == run["nodes"], f"run.json expects {run['nodes']} nodes, this job has {nodes}"
    torchrun = [str(venv_python(directory).with_name("torchrun")), "--nproc_per_node", str(run["gpus_per_node"])]
    if nodes == 1:
        torchrun.append("--standalone")
    else:
        torchrun += ["--nnodes", str(nodes), "--node_rank", str(rank)]
        torchrun += [
            "--master_addr",
            os.environ["MASTER_ADDR"],
            "--master_port",
            os.environ.get("MASTER_PORT", "29500"),
        ]
    environment = run_environment(run, run_dir, run["gpus_per_node"] * nodes)
    environment["TORCHRUN"] = shlex.join(torchrun)
    command = run["command"].replace("{torchrun}", shlex.join(torchrun))
    if rank == 0:
        update_run(run_dir, status="running", started_at=utc_now(), nodes_started=nodes)
    code = 0
    if run.get("prepare"):
        code = prepare(run_dir, run["prepare"], rank, environment)
    if code == 0:
        print(f"[node {rank}/{nodes}] {command}", flush=True)
        code = run_logged(command, run_dir, rank, environment)
    if rank == 0:
        update_run(run_dir, status="finished" if code == 0 else "failed", exit_code=code, ended_at=utc_now())
    return code


def prepare(run_dir: Path, command: str, rank: int, environment: dict) -> int:
    """Run a run's prepare command once, on node 0, while the other nodes wait for its ``PREPARED`` marker.

    A restarted job skips a prepare command that already finished. Returns the command's exit code.
    """
    marker = run_dir / "PREPARED"
    if rank == 0 and not marker.exists():
        print(f"[node 0] prepare: {command}", flush=True)
        code = run_logged(command, run_dir, rank, environment)
        if code != 0:
            return code
        marker.touch()
    while not marker.exists():
        time.sleep(10)
    return 0


def run_logged(command: str, run_dir: Path, rank: int, environment: dict) -> int:
    """Run ``command`` with bash in the run's source snapshot, appending its output to ``logs/node<rank>.log``.

    Node 0 also echoes the output. Returns the exit code.
    """
    with open(run_dir / "logs" / f"node{rank}.log", "a") as log:
        process = subprocess.Popen(
            ["bash", "-c", command],
            cwd=run_dir / "source",
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        for line in process.stdout:
            log.write(line.decode(errors="replace"))
            log.flush()
            if rank == 0:
                sys.stdout.buffer.write(line)
                sys.stdout.flush()
        return process.wait()


def smoke_manifest(manifest: Path, sessions: int, destination: Path) -> Path:
    """Write a copy of ``manifest`` that keeps its first ``sessions`` training sessions and one validation session."""
    payload = json.loads(manifest.read_text())
    assert payload["train"], f"{manifest} has no training sessions"
    train = payload["train"]
    payload["train"] = train[:sessions]
    # A train-only manifest, such as the released dataset's, lends its next session so the splits stay disjoint;
    # some policies reject a session that is in both.
    payload["val"] = (payload.get("val") or train[sessions:] or train)[:1]
    kept = set(payload["train"]) | set(payload["val"])
    for key in ("instructions", "end_rows"):
        if key in payload:
            payload[key] = {name: value for name, value in payload[key].items() if name in kept}
    destination.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    return destination


def free_port() -> int:
    """Return a TCP port that is free on this machine."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def wait_for_port(port: int, process: subprocess.Popen, timeout_s: float) -> bool:
    """Wait until ``port`` accepts connections; return False if ``process`` exits or the timeout passes first."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if process.poll() is not None:
            return False
        with socket.socket() as probe:
            if probe.connect_ex(("127.0.0.1", port)) == 0:
                return True
        time.sleep(2)
    return False


def smoke(args: argparse.Namespace) -> int:
    """Build the environment if needed, train a short run, serve it and replay part of one episode through it.

    Returns 0 when every stage passed.
    """
    entry = policy_entry(args.policy)
    settings = entry.get("smoke")
    assert settings, f"{args.policy} has no smoke settings in registry.yaml"
    build_env(args.policy, rebuild_incomplete=False)
    manifest = manifest_path(args.manifest)
    with tempfile.TemporaryDirectory() as scratch:
        args.manifest = str(smoke_manifest(manifest, args.sessions, Path(scratch) / "smoke_manifest.json"))
        # The trimmed copy is deleted with the scratch directory; run.json names the source and the run keeps the copy.
        args.manifest_source = f"{manifest} (first {args.sessions} training sessions)"
        args.data_root = args.data_root or str(manifest.parent / json.loads(manifest.read_text())["root"])
        args.gpus = args.gpus or settings.get("gpus", 1)
        args.nodes, args.detach = 1, False
        args.name = args.name or "smoke"
        args.train_args = shlex.split(settings.get("train_args", "")) + args.train_args
        args.environment = settings.get("environment", {})
        run_dir, code = train(args)
    if code != 0:
        print(f"smoke {args.policy}: training failed (exit {code}); see {run_dir / 'logs' / 'node0.log'}")
        return code
    serve = settings.get("serve", entry.get("serve"))
    if not serve or "<" in serve:
        print(f"smoke {args.policy}: trained {run_dir}; no smoke serve command, so inference was not checked")
        return 0
    run = json.loads((run_dir / "run.json").read_text())
    directory = Path(run["env_dir"])
    port = free_port()
    command = serve.format(
        python=venv_python(directory), out=run_dir / "train", run_dir=run_dir, track=args.track, port=port
    )
    environment = run_environment(run, run_dir, 1)
    print(f"smoke {args.policy}: serving {command}", flush=True)
    with open(run_dir / "logs" / "smoke_serve.log", "w") as log:
        server = subprocess.Popen(
            ["bash", "-c", command], cwd=run_dir / "source", env=environment, stdout=log, stderr=subprocess.STDOUT
        )
    try:
        if not wait_for_port(port, server, args.serve_timeout):
            print(f"smoke {args.policy}: server did not start; see {run_dir / 'logs' / 'smoke_serve.log'}")
            return 1
        check = [
            str(venv_python(directory)),
            "-m",
            "sharpa_bench.offline_eval",
            "--manifest",
            str(run_dir / "manifest.json"),
            "--data_root",
            str(run["data_root"]),
            "--track",
            args.track,
            "--embodiment",
            "sharpa_d01",
            "--port",
            str(port),
            "--max_episodes",
            "1",
            "--max_rows",
            str(args.rows),
            "--out",
            str(run_dir / "smoke_offline_eval.json"),
        ]
        code = run_logged(shlex.join(check), run_dir, 0, environment)
    finally:
        server.terminate()
        try:
            server.wait(timeout=60)
        except subprocess.TimeoutExpired:
            server.kill()
    update_run(run_dir, smoke_inference_exit_code=code)
    result = "passed" if code == 0 else f"inference failed (exit {code})"
    print(f"smoke {args.policy}: {result}; run directory {run_dir}")
    return code


def status(policy: str | None) -> None:
    """Print each run with its status, latest log time and latest checkpoint directory."""
    runs = sorted((ROOT / "runs").glob(f"{policy or '*'}/*/run.json"))
    for path in runs:
        run = json.loads(path.read_text())
        logs = sorted(path.parent.glob("logs/node*.log"), key=lambda p: p.stat().st_mtime)
        last_log = datetime.datetime.fromtimestamp(logs[-1].stat().st_mtime).strftime("%m-%d %H:%M") if logs else "-"
        # Policies save either train/checkpoints/<step> or train/checkpoint-<step>.
        checkpoints = list(path.parent.glob("train/checkpoints/*")) + list(path.parent.glob("train/checkpoint-*"))
        checkpoints.sort(key=lambda p: p.stat().st_mtime)
        latest = checkpoints[-1].relative_to(path.parent) if checkpoints else "-"
        print(f"{run['policy']:<12} {run['run_id']:<40} {run['status']:<9} log {last_log}  latest {latest}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    from sharpa_bench.agents import explore

    explore.add_arguments(commands.add_parser("explore", help="Explore a task and optionally score its frozen program"))
    evaluation = commands.add_parser("evaluate-agent", help="Score a frozen agent on Grimo24 A/B/C")
    explore.add_curobo_argument(evaluation)
    evaluation.add_argument("--artifact", type=Path, required=True, help="Directory containing artifact.json and code")
    evaluation.add_argument("--sha256", help="Trusted program digest from the exploration handoff")
    evaluation.add_argument("--env-dir", type=Path, required=True, help="Agent runtime project directory")
    evaluation.add_argument("--out", type=Path, required=True, help="Dedicated evaluation output directory")
    evaluation.add_argument("--conditions", help="Comma-separated conditions (default: all)")
    evaluation.add_argument("--layouts", type=int, help="First N layouts per condition (default: all)")
    evaluation.add_argument("--num-envs", "--num_envs", type=int, default=5, help="Maximum environments per Arena run")
    evaluation.add_argument("--hdr-dir", "--hdr_dir", type=Path, help="HDR directory for condition C")
    evaluation.add_argument("--floor-dir", "--floor_dir", type=Path, help="Floor texture directory for condition C")
    evaluation.add_argument("--robot-config", "--robot_config", type=Path)
    evaluation.add_argument(
        "--dynamic-latency",
        action="store_true",
        help="Keep the simulation running while the program computes (default: paused)",
    )
    evaluation.add_argument(
        "--resume", action="store_true", help="Reuse completed runs for the same artifact and settings"
    )
    env_parser = commands.add_parser("env", help="Build the shared environment of a policy")
    env_parser.add_argument("policy")
    env_parser.add_argument("--rebuild_incomplete", action="store_true", help="Remove a build without READY first")
    train_parser = commands.add_parser("train", help="Prepare a run directory and train on this machine")
    train_parser.add_argument("policy")
    train_parser.add_argument("--track", required=True)
    train_parser.add_argument("--gpus", type=int, default=8, help="GPUs per node")
    train_parser.add_argument("--nodes", type=int, default=1)
    train_parser.add_argument("--name", default="", help="Suffix of the run id")
    train_parser.add_argument("--manifest", required=True, help="Path of the dataset manifest.json")
    train_parser.add_argument("--data_root", default=None, help="Session root; defaults to the manifest's root")
    train_parser.add_argument("--pretrained", default=None, help="Overrides the registry's pretrained weights")
    train_parser.add_argument("--detach", action="store_true", help="Keep training after this shell exits")
    smoke_parser = commands.add_parser("smoke", help="Build, train a few steps, serve and query a policy")
    smoke_parser.add_argument("policy")
    smoke_parser.add_argument("--track", required=True)
    smoke_parser.add_argument("--manifest", required=True, help="Path of the dataset manifest.json")
    smoke_parser.add_argument("--data_root", default=None, help="Session root; defaults to the manifest's root")
    smoke_parser.add_argument("--pretrained", default=None, help="Overrides the registry's pretrained weights")
    smoke_parser.add_argument("--gpus", type=int, default=None, help="GPUs; the registry's smoke setting by default")
    smoke_parser.add_argument("--sessions", type=int, default=2, help="Training sessions taken from the manifest")
    smoke_parser.add_argument("--rows", type=int, default=60, help="Rows of one episode replayed through the server")
    smoke_parser.add_argument("--serve_timeout", type=float, default=900, help="Seconds to wait for the server")
    smoke_parser.add_argument("--name", default="", help="Suffix of the run id (default: smoke)")
    node_parser = commands.add_parser("node", help="Run a prepared run on this node")
    node_parser.add_argument("run_dir", type=Path)
    status_parser = commands.add_parser("status", help="List runs")
    status_parser.add_argument("policy", nargs="?")
    argv = list(sys.argv[1:] if argv is None else argv)
    # Arguments after "--" go to the policy's own train command unchanged.
    train_args = argv[argv.index("--") + 1 :] if "--" in argv else []
    args = parser.parse_args(argv[: argv.index("--")] if "--" in argv else argv)
    args.train_args = train_args
    if args.command == "explore":
        explore.run(args)
    elif args.command == "evaluate-agent":
        from sharpa_bench.agents.full_eval import evaluate_artifact

        evaluate_artifact(args)
    elif args.command == "env":
        build_env(args.policy, args.rebuild_incomplete)
    elif args.command == "train":
        sys.exit(train(args)[1])
    elif args.command == "smoke":
        sys.exit(smoke(args))
    elif args.command == "node":
        sys.exit(node(args.run_dir))
    else:
        status(args.policy)


if __name__ == "__main__":
    main()
