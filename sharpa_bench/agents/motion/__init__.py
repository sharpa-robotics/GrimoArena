# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Read-only policy-side requests. Only public arm/hand/torso angles and estimated depth cross the socket."""

import atexit
import base64
import json
import numpy as np
import os
import socket
import subprocess
import sys
import threading
from pathlib import Path

TOOLS = ("forward_kinematics", "solve_ik", "plan_motion", "check_collision")
GUIDE = """
Read-only D01 tools, same in development and evaluation. Use named arguments.
forward_kinematics(arm,joints=None) returns position, quaternion_wxyz, joints.
solve_ik(arm,position,quaternion_wxyz,seed_joints=None) solves for 7 joints with
self checks, NOT scene checks. check_collision(arm,joints=None) returns feasible,
violation for one configuration. plan_motion(arm,position,quaternion_wxyz) returns
trajectory (list of 7-joint rows at 30 Hz) and final joints. arm: left or right.
Goals are hand_mount in the current robot base frame (link north), metres and unit wxyz. Joints are radians
in arm state order. Defaults use measured angles. Always check ok before use.
Only plan_motion and check_collision use current visible FastStereo surfaces.
Occlusions, stereo error and contacts can defeat checks. No attached object model.
Single arm, other joints and base fixed. Replan on any change. No tool advances time.
Execute one row per step via ordinary full actions; use joint control for contact.
"""
_KEYS = (
    "left_arm_joint_state",
    "right_arm_joint_state",
    "left_ee_joint_state",
    "right_ee_joint_state",
    "torso_joint_state",
)
_lock = threading.Lock()
_worker = None


class Worker:
    def __init__(self):
        root = Path(os.environ["ARENA_CUROBO_HOME"]).resolve(strict=True)
        self.sock, child = socket.socketpair()
        self.sock.settimeout(100)
        self.reader = self.sock.makefile("rb")
        with child:
            self.process = subprocess.Popen(
                [
                    os.environ.get("ARENA_CUROBO_PYTHON", sys.executable),
                    "-B",
                    str(Path(__file__).with_name("planning.py")),
                    str(child.fileno()),
                ],
                env={
                    **{
                        k: v
                        for k, v in os.environ.items()
                        if k
                        in (
                            "CUDA_VISIBLE_DEVICES",
                            "CUDA_HOME",
                            "LD_LIBRARY_PATH",
                            "PATH",
                            "HOME",
                            "WARP_CACHE_PATH",
                            "TMPDIR",
                            "TORCH_EXTENSIONS_DIR",
                        )
                    },
                    "ARENA_CUROBO_HOME": str(root),
                    "PYTHONPATH": os.pathsep.join(str(root / d) for d in ("backend", "extra")),
                    "OPENBLAS_NUM_THREADS": "1",
                    "OMP_NUM_THREADS": "1",
                },
                cwd=root,
                pass_fds=(child.fileno(),),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
            )

    def close(self):
        self.reader.close()
        self.sock.close()
        try:
            self.process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()


@atexit.register
def shutdown():
    global _worker
    if _worker is not None:
        _worker.close()
        _worker = None


def query(name, frame, args):
    global _worker
    if name not in TOOLS:
        raise ValueError("Unsupported tool")
    payload = dict(method=name, state={k: frame["state"][k].tolist() for k in _KEYS}, args=args)
    with _lock:
        if name in ("plan_motion", "check_collision"):
            from sharpa_bench.agents.faststereo import estimate_depth

            view = frame["vision"]
            calib = frame["stereo_calibration"]
            z = estimate_depth(view["cam_head"]["color"], view["cam_head_right"]["color"], calib)
            payload.update(
                depth=base64.b64encode(np.ascontiguousarray(z, np.float32)).decode(),
                shape=z.shape,
                K=calib["K_left"].tolist(),
                D=calib["D_left"].tolist(),
            )
        try:
            data = json.dumps(payload, allow_nan=False).encode()
        except (TypeError, ValueError):
            return dict(ok=False, error="invalid_request")
        if _worker is None:
            _worker = Worker()
        try:
            _worker.sock.sendall(data + b"\n")
            response = _worker.reader.readline()
            if not response:
                raise RuntimeError("cuRobo worker exited")
            return json.loads(response)
        except Exception:
            shutdown()
            raise


def check_public_frame(frame, *, track="mobile_stereo"):
    """Limit fields at policy ingress. PolicyServer checks wire schema and dimensions."""
    from sharpa_policy_protocol.spec import MOBILE_STEREO

    if not __debug__:
        raise RuntimeError("Arena observation checks require Python assertions")
    allowed = {
        "schema_version",
        "env_idx",
        "instruction",
        "vision",
        "state",
        "stereo_calibration",
    }
    if track == "mobile_stereo_tactile":
        from sharpa_policy_protocol.spec import MOBILE_STEREO_TACTILE

        for key in ("tactile", "tactile_deform3"):
            if set(frame.get(key, {})) != set(MOBILE_STEREO_TACTILE.tactile_keys):
                raise ValueError("Missing or unexpected tactile sensors")
            allowed.add(key)
    elif track != "mobile_stereo":
        raise ValueError("Unsupported stereo track")
    calibration = {
        "K_left",
        "D_left",
        "K_right",
        "D_right",
        "R_right_left",
        "t_right_left_m",
    }
    if (
        not frame.keys() <= allowed
        or not isinstance(frame["instruction"], str)
        or not frame["state"].keys() <= set(MOBILE_STEREO.part_keys)
        or not frame["vision"].keys() <= set(MOBILE_STEREO.camera_keys)
        or any(set(view) != {"color"} for view in frame["vision"].values())
        or not frame["stereo_calibration"].keys() <= calibration
    ):
        raise ValueError("Unexpected data in public stereo observation")
