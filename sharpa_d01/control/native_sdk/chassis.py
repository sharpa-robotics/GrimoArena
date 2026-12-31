# Copyright (c) 2026 Sharpa. All rights reserved.

"""Thin tensor binding for independent batched planar chassis controllers."""

import ctypes as C
import hashlib
import json
import math
from contextlib import nullcontext
from pathlib import Path

_FLAGS = "limiter_enabled hold_steer sync_enabled sync_mode flip_filter_enabled".split()
_SCALARS = (
    "control_period command_timeout max_accel max_alpha wheel_speed_limit steer_lock flip_pos flip_neg "
    "hard_limit recenter_speed steer_rate align_tolerance decay_cos decay_linear decay_sigma gate_down "
    "gate_up gate_free gate_zero flip_zone flip_cos flip_linear flip_sigma"
).split()


class Config(C.Structure):
    _fields_ = (
        [(n, C.c_uint32) for n in ["size", "abi"] + _FLAGS]
        + [(n, C.c_double) for n in _SCALARS]
        + [("steer_min", C.c_double * 4), ("steer_max", C.c_double * 4)]
    )


class Batch(C.Structure):
    _fields_ = [(n, C.c_void_p) for n in "commands feedback new_command enabled time output status".split()]


def load_config(path):
    data = json.loads(Path(path).read_text())
    p = data["control_param"]
    actuators = p["actuators"]
    if (
        p["chassis_command_mode"] != "kinematic"
        or actuators["steer"]["strategy"] != "closed_loop_position"
        or actuators["wheel"]["strategy"] != "closed_loop_speed"
    ):
        raise ValueError("Chassis SDK supports kinematic velocity with closed-loop position/speed only")
    k = p["kinematics"]
    limiter = p["motion"]["velocity_limiter"]
    sync = k["steer_wheel_sync"]
    flip = k["flip_cmd_speed_filter"]
    c = Config(size=C.sizeof(Config), abi=1)
    c.control_period = data["cmd_control_interval_ms"] / 1000
    c.command_timeout = data["cmd_timeout_ms"] / 1000
    c.limiter_enabled = limiter["enabled"]
    c.max_accel = limiter["max_accel_mps2"]
    c.max_alpha = limiter["max_alpha_rps2"]
    c.hold_steer = k["hold_steer_on_zero_cmd"]
    for dst, src in {
        "steer_lock": "steer_lock_speed_mps",
        "flip_pos": "steer_flip_pos_deg",
        "flip_neg": "steer_flip_neg_deg",
        "hard_limit": "steer_hard_limit_deg",
        "recenter_speed": "steer_recenter_speed_mps",
        "steer_rate": "steer_sync_rate_deg_per_s",
    }.items():
        setattr(c, dst, k[src])
    c.sync_enabled = sync["enabled"]
    c.sync_mode = {"fix_degree": 0, "decay": 1, "uniform": 2}[sync["mode"]]
    for dst, src in {
        "align_tolerance": "align_tolerance_deg",
        "decay_cos": "decay_cos_power",
        "decay_linear": "decay_linear_power",
        "decay_sigma": "decay_gaussian_sigma_deg",
        "gate_down": "gate_down_rate_per_s",
        "gate_up": "gate_up_rate_per_s",
        "gate_free": "gate_free_deg",
        "gate_zero": "gate_zero_deg",
    }.items():
        setattr(c, dst, sync[src])
    c.flip_filter_enabled = flip["enabled"]
    for dst, src in {
        "flip_zone": "zone_half_width_deg",
        "flip_cos": "decay_cos_power",
        "flip_linear": "decay_linear_power",
        "flip_sigma": "decay_gaussian_sigma_deg",
    }.items():
        setattr(c, dst, flip[src])
    wheels = {m["motor_id"]: m for m in data["wheel_motors"]}
    steer = {m["motor_id"]: m for m in data["steer_motors"]}
    c.wheel_speed_limit = min(
        actuators["wheel"]["closed_loop_speed"]["wheel_speed_limit_rad_s"],
        *(m["max_speed_rad_s"] for m in wheels.values()),
    )
    for i, mapping in enumerate(data["wheel_mappings"]):
        motor = steer[mapping["steer_motor_id"]]
        # Zero-offset HA12 snapshot; a changed calibration requires explicit conversion,
        # rather than silently applying physical encoder offsets to simulated joints.
        if mapping["steer_offset"] != 0:
            raise ValueError("Nonzero hardware steer offsets require a software-frame limit configuration")
        direction = 1 if mapping["steer_invert"] else -1
        limits = [math.radians(motor[n]) * direction for n in ("limit_neg_deg", "limit_pos_deg")]
        c.steer_min[i], c.steer_max[i] = min(limits), max(limits)
    return c


class ChassisProcessor:
    """Batch all environments in one call; one retained controller state per row."""

    def __init__(self, directory, num_envs, device="cpu", *, config=None):
        import torch

        if type(num_envs) is not int or not 1 <= num_envs <= 1048576:
            raise ValueError("num_envs must be a positive integer <= 1048576")
        self.directory = Path(directory)
        manifest = json.loads((self.directory / "chassis_manifest.json").read_text())
        if manifest["abi"] != 1:
            raise RuntimeError("Chassis manifest ABI mismatch")
        for name, digest in manifest["files"].items():
            path = self.directory / name
            if path.parent != self.directory or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise RuntimeError(f"Chassis resource hash mismatch: {name}")
        self.device = torch.device(device)
        if self.device.type not in ("cpu", "cuda"):
            raise ValueError("Expected cpu or cuda")
        if self.device.type == "cuda":
            self.device = torch.device(
                "cuda", self.device.index if self.device.index is not None else torch.cuda.current_device()
            )
        self.num_envs = num_envs
        self.config = config or load_config(self.directory / "chassis_ha12.json")
        self.handle = C.c_void_p()
        self.lib = C.CDLL(str(self.directory / f"libsharpa_chassis_{self.device.type}.so"))
        self.lib.sch_last_error.restype = C.c_char_p
        self.lib.sch_abi_version.restype = C.c_uint32
        self.lib.sch_forward_velocity.argtypes = [C.POINTER(C.c_double), C.POINTER(C.c_double)]
        self.lib.sch_forward_velocity.restype = None
        self.lib.sch_create.argtypes = [C.POINTER(Config), C.c_uint32, C.c_int32, C.POINTER(C.c_void_p)]
        self.lib.sch_advance.argtypes = [C.c_void_p, C.POINTER(Batch), C.c_double, C.c_void_p]
        self.lib.sch_reset.argtypes = [C.c_void_p, C.c_void_p, C.c_void_p]
        self.lib.sch_destroy.argtypes = [C.c_void_p]
        self.lib.sch_destroy.restype = None
        if self.lib.sch_abi_version() != 1:
            raise RuntimeError("Chassis library ABI mismatch")
        with self._context():
            self.output = torch.zeros((num_envs, 8), device=self.device)
            self.status = torch.zeros(num_envs, dtype=torch.int32, device=self.device)
            self._stream = torch.cuda.current_stream(self.device) if self.device.type == "cuda" else None
            self._check(
                self.lib.sch_create(
                    C.byref(self.config), num_envs, self.device.index if self._stream else -1, C.byref(self.handle)
                )
            )

    def _context(self):
        import torch

        return torch.cuda.device(self.device) if self.device.type == "cuda" else nullcontext()

    def _check(self, result):
        if result:
            raise RuntimeError(self.lib.sch_last_error().decode())

    def _validate(self, tensor, shape, dtype):
        if tensor.shape != shape or tensor.dtype != dtype or tensor.device != self.device or not tensor.is_contiguous():
            raise ValueError(f"Expected contiguous {dtype} {shape} on {self.device}")

    def _stream_pointer(self):
        import torch

        if not self.handle:
            raise RuntimeError("Chassis processor is closed")
        if self._stream is not None and torch.cuda.current_stream(self.device) != self._stream:
            raise RuntimeError("Use the same CUDA stream for the lifetime of a chassis processor")
        return self._stream.cuda_stream if self._stream else None

    def advance(self, commands, feedback, new_command, enabled, time, interval):
        """Advance a simulation interval with current feedback held across native ticks."""
        import torch

        for x, shape, dtype in (
            (commands, (self.num_envs, 3), torch.float32),
            (feedback, (self.num_envs, 9), torch.float32),
            (new_command, (self.num_envs,), torch.uint8),
            (enabled, (self.num_envs,), torch.uint8),
            (time, (self.num_envs,), torch.float64),
        ):
            self._validate(x, shape, dtype)
        tensors = (commands, feedback, new_command, enabled, time, self.output, self.status)
        batch = Batch(*(x.data_ptr() for x in tensors))
        with self._context():
            self._check(self.lib.sch_advance(self.handle, C.byref(batch), interval, self._stream_pointer()))
            if self._stream:
                for tensor in tensors:
                    tensor.record_stream(self._stream)
        return self.output, self.status

    def reset(self, mask):
        """Reset only rows whose uint8 mask is nonzero."""
        import torch

        self._validate(mask, (self.num_envs,), torch.uint8)
        with self._context():
            self._check(self.lib.sch_reset(self.handle, mask.data_ptr(), self._stream_pointer()))
            if self._stream:
                mask.record_stream(self._stream)

    def forward_velocity(self, feedback):
        """Host helper for operator takeover; not used by batched evaluation."""
        if len(feedback) != 9:
            raise ValueError("Expected nine feedback scalars")
        values = (C.c_double * 9)(*feedback)
        output = (C.c_double * 3)()
        self.lib.sch_forward_velocity(values, output)
        return tuple(output)

    def close(self):
        if self.handle:
            with self._context():
                self.lib.sch_destroy(self.handle)
            self.handle = C.c_void_p()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
