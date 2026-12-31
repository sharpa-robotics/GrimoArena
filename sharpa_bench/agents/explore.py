# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Coordinate task-specific program exploration and one frozen Arena evaluation over SSH."""

import json
import math
import re
import shlex
import subprocess
import sys
import uuid
from pathlib import Path, PurePosixPath

from sharpa_bench.agents.artifact import AGENT_TRACKS, ENTRYPOINTS, STEREO_TRACKS, add_curobo_argument, validate_track
from sharpa_bench.agents.model_client import propose


def add_arguments(parser):
    add_curobo_argument(parser)
    parser.add_argument("policy", choices=ENTRYPOINTS)
    parser.add_argument("--version")
    parser.add_argument("--run-id")
    parser.add_argument(
        "--resume",
        "--resume-fix-loop",
        dest="resume_fix_loop",
        action="store_true",
        help="Resume a versioned run from development or its saved selection, keeping its original deadline",
    )
    parser.add_argument("--budget-hours", type=float)
    parser.add_argument("--accounted-budget", action="store_true", help="Cumulative model-active plus simulated time")
    parser.add_argument("--token-source")
    parser.add_argument("--explore-only", action="store_true", help="Stop after selection, before held-out evaluation")
    parser.add_argument("--hdr-dir", help="Condition C HDR directory on the execution host")
    parser.add_argument("--floor-dir", help="Condition C floor textures on the execution host")
    parser.add_argument("--task", required=True)
    parser.add_argument("--track", choices=AGENT_TRACKS, default="mobile")
    parser.add_argument("--execution-host", required=True, help="SSH alias of the Arena machine")
    parser.add_argument("--remote-arena", required=True, type=PurePosixPath)
    parser.add_argument(
        "--remote-root",
        required=True,
        type=PurePosixPath,
        help="Holds native-runs/, experiments/, upstream/<method>/ and method-env/ on the Arena machine",
    )
    parser.add_argument(
        "--model-host",
        help="SSH alias of the machine signed in to Codex; default: this machine",
    )
    parser.add_argument(
        "--remote-env",
        type=PurePosixPath,
        help="Environment project built by sharpa_bench.launch env",
    )
    parser.add_argument(
        "--generations",
        type=int,
        default=1,
        help="Maximum ASPIRE EvoSearch generations (1 to 5)",
    )
    parser.add_argument(
        "--parallel-per-gpu", type=int, help="ASPIRE EvoSearch concurrent seed trials per GPU (default 4)"
    )
    parser.add_argument("--auth", choices=("existing", "device"), default="existing")
    parser.add_argument("--model", default="gpt-6.3-astra", help="Codex model")
    parser.add_argument(
        "--rounds",
        type=int,
        help=(
            "RAX development episode budget (interactive and rehearsal, default 200), "
            "or ASPIRE population size in one EvoSearch generation (default 2)"
        ),
    )
    parser.add_argument(
        "--baseline-trial",
        help="ASPIRE only: verified development trial to seed candidate A on the execution host",
    )
    parser.add_argument("--robot-config", help="Arena reset-pose file on the execution machine")


def ssh(host, command):
    if not host or host.startswith("-"):
        raise ValueError("Expected a configured SSH host")
    return ["ssh", "-o", "BatchMode=yes", host, command]


def authorize(host, mode):
    args = ["codex", "login", "--device-auth"] if mode == "device" else ["codex", "login", "status"]
    subprocess.run(ssh(host, shlex.join(args)) if host else args, check=True, stdout=sys.stderr)


def run_directory(args):
    root = args.remote_root / "native-runs" / args.policy / uuid.uuid4().hex
    if any(v is not None for v in (args.version, args.run_id, args.budget_hours)):
        if (
            not all(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", v or "") for v in (args.version, args.run_id))
            or not args.token_source
            or not args.budget_hours
            or not math.isfinite(args.budget_hours)
            or args.budget_hours <= 0
        ):
            raise ValueError("Versioned experiments require a version, ID, positive budget and model token source")
        root = args.remote_root / "experiments" / args.version / args.run_id
    return root


def validate_exploration(args):
    validate_track(args.policy, args.track)
    if args.enable_curobo and args.track not in STEREO_TRACKS:
        raise ValueError("--enable-curobo requires mobile_stereo or mobile_stereo_tactile")
    if not args.remote_root.is_absolute() or not args.remote_arena.is_absolute():
        raise ValueError("Use absolute remote paths")
    rounds = args.rounds
    if rounds is None:
        rounds = 200 if args.policy == "rax" else 2
    if rounds < 1 or (args.policy == "aspire" and not 2 <= rounds <= 8):
        raise ValueError("RAX needs a rehearsal; EvoSearch needs 2 to 8 candidates")
    if not 1 <= args.generations <= 5 or (args.policy == "rax" and args.generations != 1):
        raise ValueError("Generation count applies to ASPIRE and must be from 1 to 5")
    if args.parallel_per_gpu is not None and (args.policy != "aspire" or args.parallel_per_gpu < 1):
        raise ValueError("--parallel-per-gpu requires ASPIRE and a positive integer")
    if args.resume_fix_loop and not args.version:
        raise ValueError("--resume requires a versioned run")
    if args.version and not args.explore_only and not args.hdr_dir:
        raise ValueError("Provide --hdr-dir for condition C or use --explore-only")
    return rounds


def run(args):
    rounds = validate_exploration(args)
    root = run_directory(args)
    authorize(args.model_host, args.auth)
    if args.token_source:
        if args.model_host:
            script = Path(__file__).with_name("model_client.py").read_text()
            subprocess.run(
                ssh(args.model_host, shlex.join(["python3", "-c", script])),
                input=json.dumps({"verify_only": True, "token_source": args.token_source}),
                text=True,
                check=True,
                stdout=sys.stderr,
            )
        else:
            propose({"verify_only": True, "token_source": args.token_source})
    upstream = (args.remote_env / ".upstream" if args.remote_env else args.remote_root / "upstream") / args.policy
    interpreter = (args.remote_env / ".venv" if args.remote_env else args.remote_root / "method-env") / "bin/python"
    spec = dict(
        root=str(root),
        resume_fix_loop=args.resume_fix_loop,
        arena=str(args.remote_arena),
        upstream=str(upstream),
        method=args.policy,
        version=args.version,
        run_id=args.run_id,
        budget_hours=args.budget_hours,
        token_source=args.token_source,
        model=args.model,
        hdr_dir=args.hdr_dir,
        floor_dir=args.floor_dir,
        explore_only=args.explore_only,
        task=args.task,
        track=args.track,
        curobo=args.enable_curobo,
        method_python=str(interpreter),
        budget=rounds,
        generations=args.generations,
        robot_config=args.robot_config,
        baseline_trial=args.baseline_trial,
    )
    if args.accounted_budget:
        if not args.budget_hours:
            raise ValueError("Accounted budget requires a versioned run")
        spec["budget_mode"] = "model_plus_simulation"
    if args.model in ("gpt-6.2-astra", "gpt-6.3-astra") and not args.resume_fix_loop:
        spec["reasoning_effort"] = "xhigh"
    if args.parallel_per_gpu is not None:
        spec["parallel_per_gpu"] = args.parallel_per_gpu
    if args.policy == "aspire" and not args.resume_fix_loop:
        spec["fix_workers"] = 4
        spec.setdefault("parallel_per_gpu", 4)
    python = str(args.remote_arena / ".venv/bin/python")
    prefix = "cd " + shlex.quote(str(args.remote_arena)) + " && "
    command = prefix + "exec " + shlex.join([python, "-m", "sharpa_bench.agents.campaign"])
    print(f"Remote run: {root}", flush=True)
    with subprocess.Popen(
        ssh(args.execution_host, command),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as job:

        def send(value):
            job.stdin.write(json.dumps(value) + "\n")
            job.stdin.flush()

        send(spec)
        try:
            for line in job.stdout:
                request = json.loads(line)
                if request.get("event") != "model":
                    print(json.dumps(request), flush=True)
                    continue
                call_id = request.pop("call_id", None)
                usage_stage = request.pop("usage_stage", None)
                request["policy"] = args.policy
                if "reasoning_effort" in spec:
                    request["reasoning_effort"] = spec["reasoning_effort"]
                request["model"] = args.model
                request["token_source"] = args.token_source
                if request.pop("rax_tools", False) or request.pop("aspire_tools", False):
                    module = {
                        "rax": "sharpa_policy_zoo.rax.research",
                        "aspire": "sharpa_policy_zoo.aspire.fix_loop",
                    }[args.policy]
                    server = prefix + shlex.join([python, "-m", module, str(root)])
                    request["mcp"] = ssh(args.execution_host, server)
                if spec.get("budget_mode") and usage_stage != "review":
                    request["budget_relay"] = ssh(
                        args.execution_host,
                        prefix + shlex.join([python, "-m", "sharpa_bench.agents.budget", str(root), call_id]),
                    )
                if args.model_host:
                    script = Path(__file__).with_name("model_client.py").read_text()
                    result = subprocess.run(
                        ssh(args.model_host, shlex.join(["python3", "-c", script])),
                        input=json.dumps(request),
                        text=True,
                        stdout=subprocess.PIPE,
                        check=True,
                    )
                    response = json.loads(result.stdout)
                else:
                    try:
                        response = propose(request)
                    except subprocess.TimeoutExpired:
                        import time

                        if not request.get("deadline") or time.time() < request["deadline"]:
                            raise
                        continue
                if call_id and response.get("expired"):
                    if response.get("usage"):
                        # The campaign may already be freezing or scoring when the client times out.
                        writer = (
                            "import json,os,pathlib,sys; p=pathlib.Path(sys.argv[1]); "
                            "data=json.loads(p.read_text()) if p.exists() else {}; "
                            "data.update(json.load(sys.stdin)); tmp=p.with_suffix('.client.tmp'); "
                            "tmp.write_text(json.dumps(data)); os.replace(tmp,p)"
                        )
                        receipt = {k: response[k] for k in ("thread", "usage")}
                        receipt["timestamp"] = response["usage_timestamp"]
                        command = shlex.join([python, "-c", writer, str(root / "model_usage_client.json")])
                        subprocess.run(
                            ssh(args.execution_host, command),
                            input=json.dumps({call_id: receipt}),
                            text=True,
                            check=True,
                        )
                    continue
                if call_id:
                    response.update(call_id=call_id, usage_stage=usage_stage)
                send(response)
        finally:
            job.stdin.close()
        if job.wait():
            raise RuntimeError(f"Remote exploration failed: {root}")
