# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Run ASPIRE's program executor in the isolated policy subprocess."""

import base64
import dataclasses
import json
import math
import numpy as np
import sys
from collections.abc import Mapping
from contextlib import redirect_stdout
from pathlib import Path

import msgpack


def unpack_array(code, payload):
    if code != 1:
        raise ValueError("Unknown observation extension")
    header = msgpack.Unpacker()
    header.feed(payload)
    dtype, shape = next(header)
    return np.frombuffer(payload, np.dtype(dtype), offset=header.tell()).reshape(shape)


def public_json(value):
    """Encode only the executor's public values, without copying camera buffers into a receipt."""
    if isinstance(value, np.ndarray):
        if value.size > 64:
            return {"shape": list(value.shape), "dtype": str(value.dtype)}
        return public_json(value.tolist())
    if isinstance(value, np.generic):
        return public_json(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, Mapping):
        return {str(k): public_json(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [public_json(v) for v in value]
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: public_json(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return {"type": type(value).__name__}


def probe_report(execution):
    report = dict(
        ok=execution.ok,
        stdout=execution.stdout[:8192],
        calls=public_json(execution.calls[-32:]),
    )
    report["truncated"] = len(execution.stdout) > 8192 or len(execution.calls) > 32
    if not execution.ok:
        report["error"] = str(execution.error)[:4096]
    try:
        report["result"] = public_json(execution.result)
        if len(json.dumps(report["result"])) > 32768:
            raise ValueError("Probe result exceeds 32 KiB; return a smaller summary.")
    except (ValueError, RecursionError) as exc:
        report.update(ok=False, error=str(exc), result=None)
    if len(json.dumps(report)) > 131072:
        report.update(calls=[], truncated=True)
    return report


def main():
    sys.path.insert(0, "/method")
    from cap_harness.registry import ToolRegistry
    from cap_harness.runtime import ProgramExecutor

    channel = sys.stdout
    sequence = 0

    def call(name, **arguments):
        nonlocal sequence
        sequence += 1
        message = {"id": sequence, "name": name, "arguments": arguments}
        print(json.dumps(message), file=channel, flush=True)
        reply = json.loads(sys.stdin.readline())
        if reply["id"] != sequence:
            raise RuntimeError("Mismatched Arena tool reply")
        return reply["result"]

    def get_observation():
        payload = base64.b64decode(call("get_observation"))
        return msgpack.unpackb(payload, ext_hook=unpack_array, raw=False)

    def get_robot_state():
        return call("get_robot_state")

    def step(targets):
        return call("step", targets=targets)

    def forward_kinematics(arm, joints=None):
        return call("forward_kinematics", arm=arm, joints=joints)

    def solve_ik(arm, position, quaternion_wxyz, seed_joints=None):
        return call("solve_ik", arm=arm, position=position, quaternion_wxyz=quaternion_wxyz, seed_joints=seed_joints)

    def check_collision(arm, joints=None):
        return call("check_collision", arm=arm, joints=joints)

    def plan_motion(arm, position, quaternion_wxyz):
        return call("plan_motion", arm=arm, position=position, quaternion_wxyz=quaternion_wxyz)

    def faststereo(pixels_xy):
        return call("faststereo", pixels_xy=pixels_xy)

    def segment_text(camera_name, text):
        from cap_harness.contracts import Segmentation, SegmentationSet
        from cap_harness.errors import ApiError, ErrorCode

        result = call("segment_text", camera_name=camera_name, text=text)
        if "error" in result:
            return SegmentationSet(ok=False, error=ApiError(ErrorCode(result["error"]), result["message"]))
        items = []
        for row in result["results"]:
            if row["shape"] != result["shape"]:
                raise ValueError("SAM3 mask does not match camera resolution")
            mask = np.frombuffer(base64.b64decode(row["mask_base64"], validate=True), np.uint8).reshape(row["shape"])
            items.append(
                Segmentation(
                    mask=mask,
                    label=row["label"] or text,
                    score=row["score"],
                    camera_name=camera_name,
                    frame=camera_name,
                    box_xyxy=row["box"],
                )
            )
        if not items:
            return SegmentationSet(ok=False, error=ApiError(ErrorCode.NO_SEGMENTATION, f"No match for {text!r}"))
        return SegmentationSet(ok=True, segmentations=items, diagnostics={"provider": "sam3", "query": text})

    tools = [get_observation, get_robot_state, step]
    if sys.argv[1] in ("mobile_stereo", "mobile_stereo_tactile"):
        tools.extend((faststereo, segment_text))
        if "--motion" in sys.argv[2:]:
            tools.extend((forward_kinematics, solve_ik, check_collision, plan_motion))
    registry = ToolRegistry(shared_public_names={tool.__name__ for tool in tools})
    for tool in tools:
        registry.register(tool, layer="robot", capability=tool.__name__, public=True)
    with redirect_stdout(sys.stderr):
        result = ProgramExecutor(registry).execute_program(Path("/program/code.py").read_text())
    if "--probe" in sys.argv[2:]:
        call("probe_complete", report=probe_report(result))
    elif not result.ok:
        raise RuntimeError(result.error)


if __name__ == "__main__":
    main()
