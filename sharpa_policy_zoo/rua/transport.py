# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0


"""Single-flight Codex app-server transport for online D01 inference."""

import json
import numpy as np
import queue
import subprocess
import threading
import time
from datetime import datetime, timezone
from uuid import uuid4

from sharpa_policy_protocol.model import DecisionBudgetExpired
from sharpa_policy_protocol.spec import D01, MOBILE_STEREO


def record(**fields):
    return {"utc": datetime.now(timezone.utc).isoformat(), **fields}


def obj(**properties):
    return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}


MAX_CHUNK = 20
PART_DIMS = {key: D01.part(key).dim for key in MOBILE_STEREO.part_keys}
FLOAT32_MAX = float(np.finfo(np.float32).max)
FRAME_SCHEMA = obj(**{
    key: {"type": "array", "items": {"type": "number"}, "minItems": size, "maxItems": size}
    for key, size in PART_DIMS.items()
})
SCHEMA = obj(actions={"type": "array", "items": FRAME_SCHEMA, "minItems": 1, "maxItems": MAX_CHUNK})


def validate_chunk(reply):
    """Validate every native frame before accepting any part of a model response."""
    if not isinstance(reply, dict) or set(reply) != {"actions"}:
        raise ValueError("Expected only actions")
    actions = reply["actions"]
    if not isinstance(actions, list) or not 1 <= len(actions) <= MAX_CHUNK:
        raise ValueError(f"Expected 1 to {MAX_CHUNK} action frames")
    for i, frame in enumerate(actions):
        if not isinstance(frame, dict) or frame.keys() != PART_DIMS.keys():
            raise ValueError(f"Frame {i} must specify exactly the D01 action parts")
        for key, size in PART_DIMS.items():
            values = frame[key]
            if (
                not isinstance(values, list)
                or len(values) != size
                or any(type(x) not in (int, float) or not -FLOAT32_MAX <= x <= FLOAT32_MAX for x in values)
            ):
                raise ValueError(f"Frame {i} {key} requires {size} finite float32-compatible numbers")
    return actions


def parse_action(text):
    reply = json.loads(text)
    validate_chunk(reply)
    return reply


def inputs(data):
    body = dict(data)
    images = body.pop("images", {})
    body["image_order"] = list(images)
    items = [{"type": "text", "text": json.dumps(body, allow_nan=False, separators=(",", ":"))}]
    for image in images.values():
        mime = "png" if image.startswith("iVBOR") else "jpeg"
        items.append({"type": "image", "url": f"data:image/{mime};base64,{image}"})
    return items


class ModelServer:
    """Serialize requests and correlate notifications by both thread and turn id."""

    def __init__(self, directory, model, effort, guide):
        self.directory = directory
        self.model = model
        self.effort = effort
        self.guide = guide
        self.sessions = {}
        self.proc = None

    def start(self):
        command = ["codex", "app-server", "--listen", "stdio://"]
        command.extend(["-c", 'web_search="disabled"', "-c", "mcp_servers={}"])
        for feature in (
            "shell_tool",
            "apps",
            "plugins",
            "multi_agent",
            "view_image",
            "image_generation",
            "browser_use",
            "computer_use",
            "sleep_tool",
            "goals",
            "hooks",
            "tool_suggest",
        ):
            command.extend(["--disable", feature])
        self.proc = subprocess.Popen(
            command, cwd=self.directory, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
        )
        self.events = queue.Queue()
        threading.Thread(target=self.read, args=(self.proc.stdout, self.events), daemon=True).start()
        self.rpc("initialize", {"clientInfo": {"name": "arena-rua", "version": "1"}})
        self.write({"method": "initialized"})

    @staticmethod
    def read(stream, events):
        try:
            for line in stream:
                events.put(json.loads(line))
        finally:
            events.put(None)

    def write(self, msg):
        print(json.dumps(msg), file=self.proc.stdin, flush=True)

    def receive(self, deadline):
        while True:
            try:
                event = self.events.get(timeout=None if deadline is None else max(0, deadline - time.monotonic()))
            except queue.Empty as exc:
                raise TimeoutError("Model server deadline") from exc
            if event is None:
                raise ConnectionError("Model server exited")
            if event.get("method") in ("item/started", "item/completed"):
                kind = event["params"]["item"]["type"]
                if kind not in ("userMessage", "agentMessage", "reasoning", "contextCompaction"):
                    raise RuntimeError(f"Unexpected model activity in action-only mode: {kind}")
            if "method" in event and "id" in event:
                self.write({"id": event["id"], "error": {"code": -32601, "message": "Tool unavailable"}})
                raise RuntimeError("Server requests are disabled in action-only mode")
            return event

    def rpc(self, method, params, deadline=None):
        if deadline is None and method != "turn/start":
            deadline = time.monotonic() + 30
        ident = uuid4().hex
        self.write({"method": method, "id": ident, "params": params})
        while True:
            event = self.receive(deadline)
            if method == "turn/start" and deadline is not None and time.monotonic() >= deadline:
                raise DecisionBudgetExpired
            if event.get("id") == ident:
                if "error" in event:
                    raise RuntimeError(str(event["error"]))
                return event["result"]

    def close(self):
        self.sessions.clear()
        if self.proc is not None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
            self.proc.stdin.close()
            self.proc.stdout.close()
            self.proc = None

    def session(self, env, key):
        if self.proc is None:
            self.start()
        if env in self.sessions:
            previous, thread = self.sessions[env]
            if previous == key:
                return thread, False
            self.rpc("thread/unsubscribe", {"threadId": thread})
        result = self.rpc(
            "thread/start",
            dict(
                model=self.model,
                ephemeral=True,
                cwd=self.directory,
                approvalPolicy="never",
                sandbox="read-only",
                baseInstructions=self.guide,
            ),
        )
        thread = result["thread"]["id"]
        self.sessions[env] = (key, thread)
        return thread, True

    def infer(self, thread, request_id, data, timing, *, remaining_s=None):
        params = dict(
            threadId=thread,
            clientUserMessageId=request_id,
            input=inputs(data),
            model=self.model,
            effort=self.effort,
            outputSchema=SCHEMA,
        )
        start = time.monotonic()
        timing.update(sent_utc=record()["utc"], thread=thread)

        deadline = None if remaining_s is None else start + remaining_s
        try:
            return self._turn(thread, params, timing, start, deadline)
        except (TimeoutError, ConnectionError) as exc:
            if deadline is not None and time.monotonic() >= deadline:
                raise DecisionBudgetExpired from exc
            raise
        finally:
            if deadline is not None:
                timing["model_seconds"] = min(remaining_s, time.monotonic() - start)

    def _turn(self, thread, params, timing, start, deadline):
        def mark(name):
            if name not in timing:
                timing[name] = round(time.monotonic() - start, 4)
                timing[name.removesuffix("_s") + "_utc"] = record()["utc"]

        reply = self.rpc("turn/start", params, deadline)
        mark("ack_s")
        turn = reply["turn"]["id"]
        timing["turn"] = turn
        answer = ""
        usage = None
        while True:
            event = self.receive(deadline)
            if deadline is not None and time.monotonic() >= deadline:
                raise DecisionBudgetExpired
            method = event.get("method")
            p = event.get("params", {})
            if p.get("threadId") != thread or p.get("turnId", p.get("turn", {}).get("id")) != turn:
                continue
            if method in ("item/reasoning/textDelta", "item/reasoning/summaryTextDelta", "item/agentMessage/delta"):
                mark("first_response_s")
            if method == "item/agentMessage/delta":
                mark("first_text_s")
            if method == "thread/tokenUsage/updated":
                usage = p["tokenUsage"]["last"]
            if method == "item/completed" and p["item"]["type"] == "agentMessage":
                mark("first_response_s")
                mark("first_text_s")
                answer = p["item"]["text"]
            if method == "turn/completed":
                mark("complete_s")
                if p["turn"]["status"] != "completed":
                    raise RuntimeError(str(p["turn"].get("error")))
                return parse_action(answer), usage
