# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""ctypes ABI declarations and a tensor-only batch interface; no control algorithms."""

import ctypes as C
import hashlib
import json
import math
import sys
from pathlib import Path

D = C.c_double
F = C.c_float
I32 = C.c_int32
U = C.c_uint32
P = C.c_void_p
ABI = 1


class Link(C.Structure):
    _fields_ = [
        ("parent", I32),
        ("T_P_J", D * 16),
        ("T_J_C", D * 16),
        ("axis_J", D * 3),
        ("mass", D),
        ("com_C", D * 3),
        ("inertia_C", D * 9),
        ("lower", D),
        ("upper", D),
    ]


class Model(C.Structure):
    _fields_ = [("size", U), ("abi", U), ("links", Link * 66), ("gravity_W", D * 3), ("T_C_tool", (D * 16) * 2)]


class Interpolator(C.Structure):
    _fields_ = [
        (k, F) for k in ("nominal_period", "period_scale", "max_period", "decay", "max_velocity", "max_acceleration")
    ] + [(k, I32) for k in ("enabled", "predict", "first_quintic", "zero_end_velocity")]


class PartConfig(C.Structure):
    _fields_ = [(k, D * 8) for k in ("step", "hold", "catch_up")] + [
        ("transition_velocity", F * 8),
        ("transition_acceleration", F),
        ("interpolator", Interpolator),
    ]


class ArmConfig(C.Structure):
    _fields_ = (
        [(k, I32 * 7) for k in ("motor_joint_a", "motor_joint_b", "drive_type")]
        + [
            (k, F * 7)
            for k in (
                "ratio",
                "transmission",
                "motor_speed",
                "motor_torque",
                "feedback_buffer",
                "tracking_error",
                "feedback_speed",
            )
        ]
        + [("load_mass", D), ("load_com", D * 3), ("load_inertia", D * 9)]
    )


class Config(C.Structure):
    _fields_ = (
        [("size", U), ("abi", U), ("parts", PartConfig * 3), ("arms", ArmConfig * 2)]
        + [(k, D * 8) for k in ("body_signs", "body_lower", "body_upper")]
        + [("waist", D * 7), ("theta_signs", D * 2), ("elbow", I32), ("hand_max_step", F)]
    )


class CreateInfo(C.Structure):
    _fields_ = [
        ("size", U),
        ("abi", U),
        ("num_envs", U),
        ("device", I32),
        ("step_period", D),
        ("model", C.POINTER(Model)),
        ("config", C.POINTER(Config)),
    ]


class Batch(C.Structure):
    _fields_ = (
        [
            (k, P)
            for k in (
                "targets",
                "new_command",
                "valid_parts",
                "feedback_position",
                "feedback_velocity",
                "root_quat_xyzw",
            )
        ]
        + [("simulation_time", D)]
        + [(k, P) for k in ("position", "velocity", "feedforward", "status")]
    )


def load_config(path):
    data = json.loads(Path(path).read_text())
    cfg = Config(size=C.sizeof(Config), abi=ABI)
    for p, raw in enumerate([data["body"]] + data["arms"]):
        part = cfg.parts[p]
        runtime = raw if p == 0 else raw["runtime"]
        for field, key in [
            ("step", "max_command_error_deg_by_axis"),
            ("hold", "max_command_hold_deg_by_axis"),
            ("catch_up", "max_command_catch_up_deg_s_by_axis"),
        ]:
            getattr(part, field)[: len(runtime[key])] = runtime[key]
        rates = runtime["max_command_catch_up_deg_s_by_axis"]
        vmax = runtime["trajectory_vmax"] * (180 / math.pi if p == 0 else 1)
        for j, rate in enumerate(rates):
            rate = rate * (1 if p == 0 else math.pi / 180)
            part.transition_velocity[j] = min(vmax, rate) if rate > 0 else vmax
        part.transition_acceleration = runtime["trajectory_amax"] * (180 / math.pi if p == 0 else 1)
        it = raw["joint_command_interpolator"]
        part.interpolator = Interpolator(
            it["nominal_command_period_s"],
            it["segment_period_scale"],
            it["max_segment_period_s"],
            it["end_of_segment_decay_s"],
            it["max_velocity"],
            it["max_acceleration"],
            it["enabled"],
            it["lookahead"] == "predict",
            it["first_segment"] == "quintic",
            it["zero_end_velocity"],
        )
    for side, raw in enumerate(data["arms"]):
        arm = cfg.arms[side]
        jm = raw["joint_map"]
        lim = raw["limits"]
        arm.motor_joint_a[:] = jm["motor_joint_ids_a"]
        arm.motor_joint_b[:] = jm["motor_joint_ids_b"]
        arm.drive_type[:] = [{"norm": 0, "pos": 1, "neg": 2}[v] for v in jm["motor_drive_types"]]
        arm.ratio[:] = jm["joint_ratios"]
        arm.transmission[:] = [
            d * g * c for d, g, c in zip(jm["motor_directions"], jm["gear_ratios"], jm["cable_ratios"])
        ]
        for field, key in [
            ("motor_speed", "motor_speed_max"),
            ("motor_torque", "motor_torque_max"),
            ("feedback_buffer", "joint_position_feedback_buffer"),
            ("tracking_error", "joint_position_error_safety"),
            ("feedback_speed", "motor_speed_safety"),
        ]:
            getattr(arm, field)[:] = lim[key]
        load = raw["load_inertia"]
        arm.load_mass = load["m"]
        arm.load_com[:] = [load["com_" + v] for v in "xyz"]
        arm.load_inertia[:] = [
            load["I" + a + b] if "I" + a + b in load else load["I" + b + a] for a in "xyz" for b in "xyz"
        ]
    body = data["body"]
    cfg.body_signs[:] = body["motor_signs"]
    cfg.body_lower[:] = body["joint_position_min_deg"]
    cfg.body_upper[:] = body["joint_position_max_deg"]
    # The JSON limits describe joints, while ABI 1 clamps signed motor angles.
    # J3/J4 are coupled: their joint bounds cannot be used as crank-angle bounds.
    for i in (0, 1, 4, 5, 6, 7):
        a = cfg.body_lower[i] * cfg.body_signs[i]
        b = cfg.body_upper[i] * cfg.body_signs[i]
        cfg.body_lower[i], cfg.body_upper[i] = min(a, b), max(a, b)
    # The core checks the motor protocol range separately from USD joint limits
    # before parallel-waist IK. Use that same range for the two crank motors.
    for i in (2, 3):
        cfg.body_lower[i], cfg.body_upper[i] = -180.0, 180.0
    waist = body["parallel_waist"]
    cfg.waist[:] = [waist[v] for v in ("lax", "lay", "laz", "l4", "lc", "ll", "lb")]
    cfg.theta_signs[:] = [waist["theta1_sign"], waist["theta2_sign"]]
    cfg.elbow = waist["elbow"]
    cfg.hand_max_step = data["hands"]["joint_command_max_step_deg"] * math.pi / 180
    return cfg


class Processor:
    """Own one native batch handle and persistent output tensors on the selected backend."""

    def __init__(
        self,
        directory,
        model,
        num_envs,
        step_period,
        device="cuda:0",
        *,
        control_period=None,
        command_period=None,
        optimized=True,
        command_guard=False,
    ):
        import torch

        self.step_period = step_period
        self.control_period = step_period if control_period is None else control_period
        self._fixed_control_period = control_period is not None
        self.optimized = optimized
        self.command_period = command_period
        self.command_guard = command_guard
        if command_period is not None and (
            not math.isfinite(command_period) or not self.control_period <= command_period <= 1.0
        ):
            raise ValueError("Expected control_period <= command_period <= 1 second")
        if self._fixed_control_period and (
            not math.isfinite(step_period)
            or not math.isfinite(self.control_period)
            or not 0 < self.control_period <= step_period <= 1.0
        ):
            raise ValueError("Expected 0 < control_period <= step_period <= 1 second")
        self.directory = Path(directory)
        manifest = json.loads((self.directory / "manifest.json").read_text())
        if manifest["abi"] != ABI:
            raise RuntimeError("SDK manifest ABI mismatch")
        for name, digest in manifest["files"].items():
            path = self.directory / name
            if path.parent != self.directory or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise RuntimeError(f"SDK resource hash mismatch: {name}")
        self.device = torch.device(device)
        self.num_envs = num_envs
        self.handle = P()
        if self.device.type not in ("cpu", "cuda"):
            raise ValueError("SDK supports cpu or cuda")
        backend = "cuda" if self.device.type == "cuda" else "cpu"
        if backend == "cuda":
            self.device = torch.device(
                "cuda", self.device.index if self.device.index is not None else torch.cuda.current_device()
            )
            torch.cuda.init()
            torch.empty(1, device=self.device)
        self.lib = C.CDLL(str(self.directory / f"libsharpa_control_{backend}.so"))
        self.lib.scs_abi_version.restype = U
        self.lib.scs_last_error.restype = C.c_char_p
        self.lib.scs_create.argtypes = [C.POINTER(CreateInfo), C.POINTER(P)]
        self.lib.scs_create.restype = C.c_int
        self.lib.scs_step_batch.argtypes = [P, C.POINTER(Batch), P]
        self.lib.scs_step_batch.restype = C.c_int
        self.lib.scs_advance_batch.argtypes = [P, C.POINTER(Batch), D, P]
        self.lib.scs_advance_batch.restype = C.c_int
        self.lib.scs_advance_fast_batch.argtypes = [P, C.POINTER(Batch), D, P]
        self.lib.scs_advance_fast_batch.restype = C.c_int
        self.lib.scs_reset.argtypes = [P, P, U, P, P, P]
        self.lib.scs_reset.restype = C.c_int
        self.lib.scs_destroy.argtypes = [P]
        if self.lib.scs_abi_version() != ABI:
            raise RuntimeError("SDK library ABI mismatch")
        config = load_config(self.directory / "ha12.json")
        if not command_guard:
            # ABI 1 skips command admission and arm tracking-error checks when
            # their thresholds are nonpositive. Other limits and ordinary
            # interpolation retain their configured values.
            for part in config.parts:
                part.step[:] = [0.0] * len(part.step)
            for arm in config.arms:
                arm.tracking_error[:] = [0.0] * len(arm.tracking_error)
        if command_period is not None:
            for part in config.parts:
                part.interpolator.nominal_period = command_period
                part.interpolator.max_period = max(part.interpolator.max_period, command_period)
        self.config = config
        info = CreateInfo(
            C.sizeof(CreateInfo),
            ABI,
            num_envs,
            self.device.index if backend == "cuda" else -1,
            self.control_period,
            C.pointer(model),
            C.pointer(config),
        )
        if backend == "cuda":
            with torch.cuda.device(self.device):
                self._check(self.lib.scs_create(C.byref(info), C.byref(self.handle)))
        else:
            self._check(self.lib.scs_create(C.byref(info), C.byref(self.handle)))
        self.position = torch.zeros((num_envs, 66), device=self.device)
        self.velocity = torch.zeros_like(self.position)
        self.feedforward = torch.zeros_like(self.position)
        self.status = torch.zeros(num_envs, dtype=torch.int32, device=self.device)
        self._retained = ()

    def _check(self, result):
        if result:
            raise RuntimeError(self.lib.scs_last_error().decode())

    def _tensor(self, tensor, shape, dtype):
        if (
            tuple(tensor.shape) != shape
            or tensor.dtype != dtype
            or tensor.device != self.device
            or not tensor.is_contiguous()
        ):
            raise ValueError(f"Expected contiguous {dtype} {shape} on {self.device}")

    def _stream(self):
        import torch

        return torch.cuda.current_stream(self.device).cuda_stream if self.device.type == "cuda" else None

    def step(self, targets, new_command, valid_parts, q, dq, root_quat_xyzw, simulation_time):
        import torch

        for t, shape, dtype in [
            (targets, (self.num_envs, 66), torch.float32),
            (q, (self.num_envs, 66), torch.float32),
            (dq, (self.num_envs, 66), torch.float32),
            (root_quat_xyzw, (self.num_envs, 4), torch.float32),
            (new_command, (self.num_envs, 5), torch.uint8),
            (valid_parts, (self.num_envs, 5), torch.uint8),
        ]:
            self._tensor(t, shape, dtype)
        tensors = (targets, new_command, valid_parts, q, dq, root_quat_xyzw)
        b = Batch(
            *(t.data_ptr() for t in tensors),
            simulation_time,
            self.position.data_ptr(),
            self.velocity.data_ptr(),
            self.feedforward.data_ptr(),
            self.status.data_ptr(),
        )

        def submit():
            if self._fixed_control_period:
                advance = self.lib.scs_advance_fast_batch if self.optimized else self.lib.scs_advance_batch
                return advance(self.handle, C.byref(b), self.step_period, self._stream())
            return self.lib.scs_step_batch(self.handle, C.byref(b), self._stream())

        if self.device.type == "cuda":
            with torch.cuda.device(self.device):
                self._check(submit())
        else:
            self._check(submit())
        # Torch's allocator must not reclaim temporary inputs before the caller stream finishes.
        if self.device.type == "cuda":
            stream = torch.cuda.current_stream(self.device)
            for t in tensors:
                t.record_stream(stream)
        self._retained = tensors
        return self.position, self.velocity, self.feedforward, self.status

    def reset(self, ids, q, dq):
        import torch

        self._tensor(ids, (ids.numel(),), torch.int32)
        for t in (q, dq):
            self._tensor(t, (self.num_envs, 66), torch.float32)
        if self.device.type == "cuda":
            with torch.cuda.device(self.device):
                self._check(
                    self.lib.scs_reset(
                        self.handle, ids.data_ptr(), ids.numel(), q.data_ptr(), dq.data_ptr(), self._stream()
                    )
                )
        else:
            self._check(self.lib.scs_reset(self.handle, ids.data_ptr(), ids.numel(), q.data_ptr(), dq.data_ptr(), None))
        self.position[ids.long()] = q[ids.long()]
        self.velocity[ids.long()] = 0
        self.feedforward[ids.long()] = 0
        self.status[ids.long()] = 0
        if self.device.type == "cuda":
            stream = torch.cuda.current_stream(self.device)
            for t in (ids, q, dq):
                t.record_stream(stream)
        self._retained = (ids, q, dq)

    def close(self):
        if getattr(self, "handle", None) and self.handle.value:
            if self.device.type == "cuda":
                import torch

                with torch.cuda.device(self.device):
                    self.lib.scs_destroy(self.handle)
            else:
                self.lib.scs_destroy(self.handle)
            self.handle = P()

    def __del__(self):
        # CUDA teardown needs live Python modules; normal runtime shutdown closes
        # explicitly, while interpreter shutdown releases the remaining process resources.
        if not sys.is_finalizing():
            self.close()
