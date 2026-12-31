# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Generate one program revision on the machine holding the operator's Codex authorization."""

import base64
import json
import os
import queue
import signal
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime
from pathlib import Path
from uuid import UUID


def verify_account(expected):
    """Ask the local model service for account identity without fetching credentials."""
    messages = [
        {"id": 1, "method": "initialize", "params": {"clientInfo": {"name": "arena-account-check", "version": "1"}}},
        {"id": 2, "method": "account/read", "params": {"refreshToken": False}},
    ]
    process = subprocess.Popen(
        ["codex", "app-server", "--listen", "stdio://"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    try:
        for message in messages:
            process.stdin.write(json.dumps(message) + "\n")
            process.stdin.flush()
            for line in process.stdout:
                reply = json.loads(line)
                if reply.get("id") == message["id"]:
                    break
            else:
                raise RuntimeError("Model account service closed")
        account = (reply.get("result") or {}).get("account") or {}
        email = account.get("email", "").casefold()
        if account.get("type") != "chatgpt" or expected.casefold() not in (email, email.partition("@")[0]):
            raise RuntimeError("Active model identity does not match requested token source")
    finally:
        process.terminate()
        process.wait(timeout=10)


def remaining(request, default):
    return min(default, max(0, request["deadline"] - time.time())) if request.get("deadline") else default


def model_usage(events):
    turns = [e.get("usage") or {} for e in events if e.get("type") == "turn.completed"]
    if turns and all(
        all(type(t.get(k)) is int for k in ("input_tokens", "cached_input_tokens", "output_tokens")) for t in turns
    ):
        return {
            key: sum(t.get(key, 0) for t in turns)
            for key in ("input_tokens", "cached_input_tokens", "output_tokens", "cache_write_input_tokens")
        }
    return None


def session_receipt(thread, started, resumed):
    """Recover this call's delta from timestamped cumulative receipts for its exact session."""
    if not thread:
        return None
    try:
        thread = str(UUID(thread))
    except ValueError:
        return None
    home = Path(os.environ.get("CODEX_HOME", Path.home() / ".codex"))
    paths = list((home / "sessions").glob(f"**/rollout-*-{thread}.jsonl"))
    if len(paths) != 1:
        return None
    before = None
    latest = None
    with paths[0].open() as stream:
        for line in stream:
            if '"token_count"' not in line:
                continue
            try:
                event = json.loads(line)
                payload = event["payload"]
                if payload.get("type") != "token_count":
                    continue
                counts = payload["info"]["total_token_usage"]
                stamp = datetime.fromisoformat(event["timestamp"].replace("Z", "+00:00")).timestamp()
                keys = ("input_tokens", "cached_input_tokens", "output_tokens")
                if not all(type(counts[k]) is int for k in keys):
                    continue
                counts = {k: counts[k] for k in keys} | {
                    "cache_write_input_tokens": counts.get("cache_write_input_tokens", 0)
                }
            except (KeyError, TypeError, ValueError):
                continue
            if stamp < started:
                before = counts
            else:
                latest = stamp, counts
    if not latest or (resumed and before is None):
        return None
    stamp, counts = latest
    usage = {k: v - (before or {}).get(k, 0) for k, v in counts.items()}
    if min(usage.values()) < 0 or usage["cached_input_tokens"] > usage["input_tokens"]:
        return None
    return {"timestamp": stamp, "usage": usage}


def model_options(request):
    options = ["--model", request["model"]] if request.get("model") else []
    if effort := request.get("reasoning_effort"):
        options.extend(["-c", "model_reasoning_effort=" + json.dumps(effort)])
    if request.get("policy") == "aspire":
        # The native guides assume a writable checkout. Arena owns all artifacts.
        delivery = (
            "Use only the registered Arena tools. Submit full version source and notes via write_version. "
            "Use read_version to inspect saved versions and accept_fix for the handoff."
            if request.get("mcp")
            else (
                "Return only JSON with source and notes. For a candidate, return complete Python source "
                "and mutation notes. For a provenance audit, return only APPROVED or QUARANTINED in source "
                "and the reasons in notes. The coordinator saves the response and handles execution."
            )
        )
        contract = (
            "Arena is read-only. File and shell instructions in the upstream guides describe work "
            "delegated to the coordinator. Never edit files, invoke apply_patch or request write access. "
            + delivery
        )
        options.extend(["-c", "developer_instructions=" + json.dumps(contract)])
    return options


def propose(request):
    if request.get("token_source"):
        verify_account(request["token_source"])
    if request.get("verify_only"):
        return {"verified": True}
    if request.get("mcp"):
        return research_turn(request)
    schema = {
        "type": "object",
        "properties": {"source": {"type": "string"}, "notes": {"type": "string"}},
        "required": ["source", "notes"],
        "additionalProperties": False,
    }
    with tempfile.TemporaryDirectory(prefix="arena-agent-") as tmp:
        work = Path(tmp)
        (work / "response.schema.json").write_text(json.dumps(schema))
        command = [
            "codex",
            "exec",
            "--ignore-user-config",
            "--disable",
            "shell_tool",
            "--disable",
            "apps",
            "--skip-git-repo-check",
            "--ephemeral",
            "--json",
            "--sandbox",
            "read-only",
            "--output-schema",
            str(work / "response.schema.json"),
            "--output-last-message",
            str(work / "response.json"),
            "-C",
            str(work),
        ]
        command.extend(model_options(request))
        if request.get("poster"):
            image = work / "development.jpg"
            image.write_bytes(base64.b64decode(request["poster"], validate=True))
            command.extend(["--image", str(image)])
        command.append("-")
        completed = (
            metered_research(command, work, request)
            if request.get("budget_relay")
            else subprocess.run(
                command,
                cwd=work,
                input=request["prompt"],
                text=True,
                stdout=subprocess.PIPE,
                check=True,
                timeout=remaining(request, request.get("timeout", 900)),
            )
        )
        if request.get("budget_relay") and completed.returncode == 75:
            return {
                "accounted_expired": True,
                "usage": model_usage(json.loads(line) for line in completed.stdout.splitlines()),
            }
        completed.check_returncode()
        result = json.loads((work / "response.json").read_text())
        if not result["source"].strip():
            raise ValueError("Model returned no program")
        result["usage"] = model_usage(json.loads(line) for line in completed.stdout.splitlines() if line.strip())
        return result


def metered_research(command, directory, request):
    """Measure provider turn latency separately from tool execution and startup."""
    relay = subprocess.Popen(request["budget_relay"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    proc = None
    output = []
    try:
        if relay.stdout.readline().strip() != "ready":
            raise RuntimeError("Remote exploration clock did not start")
        proc = subprocess.Popen(
            command, cwd=directory, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, start_new_session=True
        )
        proc.stdin.write(request["prompt"])
        proc.stdin.close()
        lines = queue.Queue()

        def reader():
            for line in proc.stdout:
                lines.put(line)
            lines.put(None)

        threading.Thread(target=reader, daemon=True).start()
        turn = False
        tools = set()
        active = False
        while True:
            if relay.poll() is not None:
                if relay.returncode != 75:
                    raise RuntimeError("Lost remote exploration budget clock")
                return subprocess.CompletedProcess(command, 75, "".join(output))
            try:
                line = lines.get(timeout=0.2)
            except queue.Empty:
                continue
            if line is None:
                break
            event = json.loads(line)
            kind = event.get("type")
            item = event.get("item", {})
            if kind in ("thread.started", "turn.completed", "turn.failed", "error"):
                output.append(line)
            elif kind == "item.completed":
                summary = {k: item[k] for k in ("type", "tool", "status", "error", "text") if k in item}
                output.append(json.dumps({"type": kind, "item": summary}) + "\n")
            if kind == "turn.started":
                turn = True
            elif kind in ("turn.completed", "turn.failed"):
                turn = False
            elif item.get("type") in ("mcp_tool_call", "command_execution", "web_search"):
                if kind == "item.started":
                    tools.add(item["id"])
                elif kind == "item.completed":
                    tools.discard(item["id"])
            busy = turn and not tools
            if busy != active:
                try:
                    relay.stdin.write("on\n" if busy else "off\n")
                    relay.stdin.flush()
                except BrokenPipeError:
                    if relay.wait() == 75:
                        return subprocess.CompletedProcess(command, 75, "".join(output))
                    raise
                active = busy
        return subprocess.CompletedProcess(command, proc.wait(), "".join(output))
    finally:
        if proc is not None and proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(10)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
        relay.stdin.close()
        relay.wait(timeout=20)


def research_turn(request):
    """Start or resume RAX's research conversation with only the remote bundle tools."""
    mcp = request["mcp"]
    settings = (
        "mcp_servers.auto_research={command="
        + json.dumps(mcp[0])
        + ",args="
        + json.dumps(mcp[1:])
        + ',tool_timeout_sec=3700,required=true,default_tools_approval_mode="approve"}'
    )
    with tempfile.TemporaryDirectory(prefix="arena-rax-") as directory:
        command = [
            "codex",
            "exec",
            "--ignore-user-config",
            "--disable",
            "shell_tool",
            "--disable",
            "apps",
            "--disable",
            "plugins",
            "--skip-git-repo-check",
            "--sandbox",
            "read-only",
            "--json",
            "-c",
            settings,
            "-C",
            directory,
        ]
        command.extend(model_options(request))
        if request.get("resume"):
            command.extend(["resume", request["resume"]])
        if request.get("poster"):
            image = Path(directory) / "development.jpg"
            image.write_bytes(base64.b64decode(request["poster"], validate=True))
            command.extend(["--image", str(image)])
        command.append("-")
        started = time.time()
        expired = False
        try:
            result = (
                metered_research(command, directory, request)
                if request.get("budget_relay")
                else subprocess.run(
                    command,
                    cwd=directory,
                    input=request["prompt"],
                    text=True,
                    stdout=subprocess.PIPE,
                    timeout=remaining(request, 43200),
                )
            )
            output = result.stdout
            returncode = result.returncode
        except subprocess.TimeoutExpired as exc:
            if not request.get("deadline") or time.time() < request["deadline"]:
                raise
            expired = True
            returncode = 124
            output = exc.stdout or b""
        thread = request.get("resume")
        events = []
        for line in output.splitlines():
            if not line.strip():
                continue
            try:
                events.append(json.loads(line))
            except (ValueError, UnicodeError):
                if not expired:
                    raise
        for event in events:
            if event.get("type") == "thread.started":
                thread = event["thread_id"]
            elif event.get("type") == "item.completed":
                item = event["item"]
                if item["type"] == "agent_message":
                    print(item.get("text", "")[:600], file=sys.stderr)
                elif item["type"] == "mcp_tool_call":
                    print(item.get("tool"), item.get("status"), str(item.get("error") or "")[:400], file=sys.stderr)
            elif event.get("type") in ("error", "turn.failed"):
                print(json.dumps(event), file=sys.stderr)
        usage = model_usage(events)
        receipt = session_receipt(thread, started, bool(request.get("resume"))) if expired or not usage else None
        return dict(
            accounted_expired=bool(request.get("budget_relay") and returncode == 75),
            returncode=returncode,
            thread=thread,
            usage=receipt["usage"] if receipt else usage,
            usage_timestamp=receipt["timestamp"] if receipt else time.time(),
            expired=expired,
        )


if __name__ == "__main__":
    request = json.load(sys.stdin)
    try:
        response = propose(request)
    except subprocess.TimeoutExpired:
        if not request.get("deadline") or time.time() < request["deadline"]:
            raise
        response = {"expired": True}
    print(json.dumps(response))
