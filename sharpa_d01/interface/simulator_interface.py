# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Single-environment D01 state, image, tactile and joint-target interface, sampled at control-step boundaries."""

from __future__ import annotations

import logging
import math
import threading
import torch
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from sharpa_d01.camera.camera_stream import CAMERA_SCENE_NAMES
from sharpa_d01.robot.joints import (
    ALL_JOINTS,
    ARM_JOINTS,
    BODY_JOINTS,
    HAND_JOINTS,
    MOTION_JOINTS,
    POSITION_JOINTS,
    WHEEL_JOINTS,
)

if TYPE_CHECKING:
    import gymnasium as gym


PART_JOINTS = {
    "left_arm": tuple(ARM_JOINTS[:7]),
    "right_arm": tuple(ARM_JOINTS[7:]),
    "left_hand": tuple(HAND_JOINTS[:22]),
    "right_hand": tuple(HAND_JOINTS[22:]),
    "torso": tuple(BODY_JOINTS),
}
"""Joint names of each commanded part, in device order."""

_CONTROL_PARTS = ("torso", "left_arm", "right_arm", "left_hand", "right_hand")
"""Bit order of the native control processor's per-part arrival masks."""

_LOGGER = logging.getLogger(__name__)


class InvalidSelectionError(ValueError):
    """A request selected an unknown or repeated environment, camera or tactile sensor."""


class ThreadAccessError(RuntimeError):
    """The interface was called from a thread other than the simulation owner."""


class InterfaceClosedError(RuntimeError):
    """The environment behind the interface is closed."""


class HostFaultError(RuntimeError):
    """The simulation could not complete the requested operation."""


class ControlFaultError(HostFaultError):
    """A latched control protection fault, recoverable only by an explicit reset."""


@dataclass(frozen=True)
class JointState:
    position: tuple[float | None, ...]
    """Measured joint positions in device order, in radians; None where unavailable."""
    velocity: tuple[float | None, ...]
    """Measured joint velocities in device order, in rad/s; None where unavailable."""


@dataclass(frozen=True)
class LimbState:
    joint: JointState
    """Joint measurements of one arm or hand."""


@dataclass(frozen=True)
class RobotState:
    left_arm: LimbState
    right_arm: LimbState
    left_hand: LimbState
    right_hand: LimbState
    torso: JointState


@dataclass(frozen=True)
class StateFrame:
    episode_id: int
    """Environment reset counter, starting at 1 for the first episode."""
    sim_step: int
    """Completed control step represented by the measurements."""
    robot: RobotState


@dataclass(frozen=True)
class CameraDescriptor:
    camera_id: str
    """Stable camera ID, such as head_left; the key of get_images."""
    width: int
    height: int
    intrinsics: tuple[float, ...]
    """Nine row-major K values in pixels at the output resolution."""
    distortion: tuple[float, ...]
    """OpenCV distortion coefficients of distortion_model."""
    mount_frame: str
    """Robot link receiving the ROS optical camera transform (+x right, +y down, +z forward)."""
    t_mount_C_m: tuple[float, float, float]
    """Camera origin in mount_frame, in metres."""
    q_mount_C_xyzw: tuple[float, float, float, float]
    """Normalized xyzw rotation from camera C into mount_frame."""
    distortion_model: str = "opencv_pinhole"


@dataclass(frozen=True)
class TactileDescriptor:
    sensor_id: str
    """Fingertip ID, such as left_index; the key of get_tactile."""
    frame_id: str
    """Calibrated sensor frame of the wrench, in N and N m."""
    torque_modeled: bool = False
    """Whether the simulated wrench includes a modeled torque."""


@dataclass(frozen=True)
class SimulatorDescriptor:
    env_ids: tuple[int, ...]
    cameras: tuple[CameraDescriptor, ...]
    step_dt_ns: int
    """Duration of one interface step (one control interval), in nanoseconds."""
    tactile: tuple[TactileDescriptor, ...]


@dataclass(frozen=True)
class ImageFrame:
    episode_id: int
    sim_step: int
    """Completed control step represented by the image."""
    data: Any
    """Owned HWC RGB uint8 tensor without a batch dimension; it stays valid after later steps."""
    ready_event: Any = None
    """Optional CUDA event to wait on before asynchronous reads of data."""


@dataclass(frozen=True)
class TactileFrame:
    episode_id: int
    sim_step: int
    deform: torch.Tensor | None = None
    """HW uint8 deformation image sampled at geometry_step, or None when unavailable."""
    deform3: torch.Tensor | None = None
    """HWC uint8 XYZ displacement codes sampled at geometry_step, or None when unavailable."""
    geometry_step: int | None = None
    force6d: torch.Tensor | None = None
    """Fingertip force and torque sampled at force_step, or None when unavailable."""
    force_step: int | None = None
    ready_event: Any = None
    """Optional CUDA event to wait on before asynchronous reads of the tensors."""


def _lens_parameters(spawn):
    """Return focal lengths, optical center, distortion, and model from a sensor lens config."""
    assert spawn.projection_type == "pinhole", "Expected a calibrated OpenCV lens"
    lens = spawn.distortion
    assert lens is not None, "Expected OpenCV lens distortion parameters"
    if lens.model == "opencvFisheye":
        distortion = (lens.k1, lens.k2, lens.k3, lens.k4)
        model = "opencv_fisheye"
    else:
        assert lens.model == "opencvPinhole", "Expected an OpenCV pinhole or fisheye lens"
        distortion = (lens.k1, lens.k2, lens.p1, lens.p2, lens.k3)
        model = "opencv_pinhole"
    if not lens.apply_lens_distortion:
        distortion = (0.0,) * len(distortion)
    return lens.fx, lens.fy, lens.cx, lens.cy, distortion, model


def camera_descriptors(scene) -> tuple[CameraDescriptor, ...]:
    """Describe the head and wrist sensors present in the scene."""
    scene_names = set(scene.keys())
    descriptors = []
    for camera_id, scene_name in CAMERA_SCENE_NAMES.items():
        if scene_name not in scene_names:
            continue
        cfg = scene[scene_name].cfg
        assert cfg.offset.convention == "ros", f"{scene_name} must use ROS optical coordinates"
        fx, fy, cx, cy, distortion, distortion_model = _lens_parameters(cfg.spawn)
        q_mount_C = cfg.offset.rot
        q_norm = math.sqrt(sum(value * value for value in q_mount_C))
        descriptors.append(
            CameraDescriptor(
                camera_id=camera_id,
                width=cfg.width,
                height=cfg.height,
                intrinsics=(fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0),
                distortion=distortion,
                mount_frame=cfg.prim_path.rsplit("/", 2)[-2],
                t_mount_C_m=tuple(cfg.offset.pos),
                q_mount_C_xyzw=tuple(value / q_norm for value in q_mount_C),
                distortion_model=distortion_model,
            )
        )
    return tuple(descriptors)


class D01SimulatorInterface:
    """Expose one reset D01 environment on its owner thread; each interface step is one env.step().

    The interface timebase is the outer control step, spanning the configured number of physics
    steps. Joint targets are retained per part until replaced or reset.
    """

    def __init__(self, env: gym.Env, *, arena_managed=False, track_task=False):
        """Attach to the standard D01 action layout after the initial reset.

        Args:
            env: Wrapped Arena environment with one active D01 instance.
            arena_managed: Preserve Arena's fault handling when its policy runner calls env.step.
            track_task: Evaluate the scene success criteria and deadline after each interface step.
        """
        if arena_managed and track_task:
            raise ValueError("Arena-managed policies observe their own completed steps")
        self._track_task = track_task
        self._task_window = None
        self.env = env
        self._base = env.unwrapped
        self._owner = threading.get_ident()
        if self._base.num_envs != 1:
            raise ValueError("D01SimulatorInterface requires num_envs=1")
        if not bool(self._base.active_episode_mask[0]):
            raise ValueError("Call env.reset() before creating the D01 simulator interface")
        self._robot = self._base.scene["robot"]
        self._validate_action_layout()
        self._position_action = self._base.action_manager.get_term("joint_positions")
        self._native_processing = getattr(self._position_action, "processor", None) is not None
        if not arena_managed:
            self._position_action.terminate_on_fault = False
        chassis = getattr(self._base, "d01_chassis", None)
        if chassis is not None and not arena_managed:
            from sharpa_d01.control.fault_trace import ControlFaultTrace

            chassis.terminate_on_fault = False
            chassis.fault_trace = ControlFaultTrace(
                step_dt=self._base.physics_dt,
                sdk_prefix="chassis_",
                joint_names=tuple(name for name in ALL_JOINTS if name.startswith("chassis_")),
                configuration={
                    "feedback_names": [
                        *(f"steer_angle_{i}_rad" for i in range(1, 5)),
                        *(f"wheel_speed_{i}_rad_s" for i in range(1, 5)),
                        "width_m",
                    ],
                    "command_names": ["vx", "vy", "wz"],
                    "device": str(chassis.device),
                    "sample_step_note": "Outer step before each physics substep; repeated steps are expected.",
                },
            )
        if self._native_processing and not arena_managed:
            from sharpa_d01.control.fault_trace import ControlFaultTrace

            processor = self._position_action.processor
            self._position_action.fault_trace = ControlFaultTrace(
                step_dt=self._base.step_dt,
                configuration={
                    "control_period": processor.control_period,
                    "command_period": processor.command_period,
                    "optimized": processor.optimized,
                    "control_command_guard": processor.command_guard,
                    "device": str(processor.device),
                    "robot_usd": self._position_action.cfg.usd_path,
                    "command_delay_s": self._position_action.cfg.command_delay_s,
                    "target_limit_margin_deg": self._position_action.cfg.target_limit_margin_deg,
                },
            )
        self._pending_parts = set()
        self._part_masks = {}
        self._joint_ids, names = self._robot.find_joints(ALL_JOINTS, preserve_order=True)
        if list(names) != ALL_JOINTS:
            raise ValueError("D01 articulation does not contain the expected joint layout")
        self._joint_indices = {name: index for index, name in enumerate(ALL_JOINTS)}
        self._position_indices = {name: index for index, name in enumerate(POSITION_JOINTS)}
        self._position_ids = self._joint_ids[: len(POSITION_JOINTS)]
        step_dt = self._base.step_dt
        if not math.isfinite(step_dt) or step_dt <= 0:
            raise ValueError("Expected a finite positive environment step duration")
        step_dt_ns = round(step_dt * 1e9)
        if step_dt_ns < 1:
            raise ValueError("Environment step duration is below nanosecond resolution")
        self._images = {}
        self._image_identity = None
        manager = getattr(self._base, "d01_tactile_manager", None)
        tactile = ()
        if manager is not None:
            tactile = tuple(
                TactileDescriptor(name.replace("_pinky", "_little"), manager.tactile_cfg.sites[name]["frame_id"])
                for name in manager.names
            )
        self._descriptor = SimulatorDescriptor((0,), camera_descriptors(self._base.scene), step_dt_ns, tactile)
        self._episode_id = None
        self._frame = None
        self._limits = None
        self._targets = None
        self._sync_episode()

    @property
    def descriptor(self) -> SimulatorDescriptor:
        """Return the configured cameras, tactile sensors and outer-step timebase."""
        return self._descriptor

    def reset(self) -> None:
        """Reset the scene on the simulation owner thread."""
        self._check_owner()
        self.env.reset()
        trace = getattr(self._position_action, "fault_trace", None)
        if trace is not None:
            trace.clear()
        self._sync_episode()

    def _validate_action_layout(self) -> None:
        manager = self._base.action_manager
        if list(manager.active_terms) != ["joint_positions", "wheel_velocities"]:
            raise ValueError("Expected D01 joint_positions followed by wheel_velocities")
        for term_name, names in (
            ("joint_positions", POSITION_JOINTS),
            ("wheel_velocities", WHEEL_JOINTS),
        ):
            term = manager.get_term(term_name)
            cfg = term.cfg
            if (
                cfg.asset_name != "robot"
                or list(cfg.joint_names) != names
                or not cfg.preserve_order
                or cfg.scale != 1.0
                or cfg.offset != 0.0
                or cfg.use_default_offset
                or cfg.clip is not None
                or term.action_dim != len(names)
            ):
                raise ValueError(f"{term_name}: expected unscaled, unclipped absolute D01 targets")

    def _check_owner(self) -> None:
        if threading.get_ident() != self._owner:
            raise ThreadAccessError("Call the D01 interface on the simulation owner thread")
        if getattr(self._base, "_is_closed", False):
            raise InterfaceClosedError("The D01 environment is closed")

    def _env_ids_to_tuple(self, env_ids: Sequence[int] | None) -> tuple[int, ...]:
        if env_ids is None:
            return (0,)
        if not isinstance(env_ids, Sequence) or isinstance(env_ids, (str, bytes)):
            raise InvalidSelectionError("Expected a sequence of environment IDs")
        selected = tuple(env_ids)
        if len(selected) > 1 or any(type(env_id) is not int or env_id != 0 for env_id in selected):
            raise InvalidSelectionError("Select environment 0 at most once")
        return selected

    def _read_joint_values(self, name: str) -> tuple[float | None, ...]:
        try:
            values = getattr(self._robot.data, name).torch
        except (AttributeError, NotImplementedError):
            return (None,) * len(ALL_JOINTS)
        # Reorder the single robot's row after transfer so every snapshot avoids a GPU gather.
        row = values[0].detach().cpu().tolist()
        ordered = (row[index] for index in self._joint_ids)
        return tuple(value if math.isfinite(value) else None for value in ordered)

    def _sync_episode(self) -> None:
        self._check_owner()
        episode_id = self._base.get_episode_index(0) + 1
        if episode_id == self._episode_id:
            return
        positions = self._read_joint_values("joint_pos")
        targets = {}
        for name in POSITION_JOINTS:
            value = positions[self._joint_indices[name]]
            if value is None:
                raise HostFaultError(f"Cannot initialize position hold without measured {name}")
            targets[name] = value
        limits = self._robot.data.joint_pos_limits.torch[0, self._position_ids].detach().cpu().tolist()
        if any(math.isnan(lower) or math.isnan(upper) or lower > upper for lower, upper in limits):
            raise HostFaultError("Invalid D01 position limits")
        # The native processor owns motion-joint limits. Chassis limits retain their policy.
        if self._native_processing:
            limits[: len(MOTION_JOINTS)] = [(-float("inf"), float("inf"))] * len(MOTION_JOINTS)
        self._limits = dict(zip(POSITION_JOINTS, limits))
        # Each episode starts by holding the measured positions until targets replace them.
        self._targets = targets
        if self._track_task:
            from isaaclab_arena.tasks.task_success import TaskSuccessWindow

            task = self._base.cfg.d01_scene_metadata["scene"].get("task") or {}
            if "success" in task:
                self._task_window = TaskSuccessWindow(self._base, task, self._base.step_dt)
        self._episode_id = episode_id
        self._frame = None
        self._control_hold = 0
        self._pending_parts.clear()
        self._images = {}
        self._image_identity = None

    @property
    def sim_step(self) -> int:
        """Read the completed outer-step counter without sampling robot state."""
        self._check_owner()
        return self._base.common_step_counter

    def get_states(self, env_ids: Sequence[int] | None = None) -> dict[int, StateFrame]:
        """Read the latest completed step's joint measurements, without advancing physics.

        Args:
            env_ids: None or [0] selects the robot; an empty sequence selects none.

        Returns:
            Owned state frames, with unavailable measurements represented by None.
        """
        self._check_owner()
        if not self._env_ids_to_tuple(env_ids):
            return {}
        self._sync_episode()
        sim_step = self._base.common_step_counter
        if self._frame is None or self._frame.sim_step != sim_step:
            positions = self._read_joint_values("joint_pos")
            velocities = self._read_joint_values("joint_vel")
            parts = {}
            for part, names in PART_JOINTS.items():
                joint = JointState(
                    position=tuple(positions[self._joint_indices[name]] for name in names),
                    velocity=tuple(velocities[self._joint_indices[name]] for name in names),
                )
                parts[part] = joint if part == "torso" else LimbState(joint)
            self._frame = StateFrame(self._episode_id, sim_step, RobotState(**parts))
        return {0: self._frame}

    def get_task_progress(self) -> dict | None:
        """Read the last completed step's formal task result, or None when scoring is disabled."""
        self._sync_episode()
        window = self._task_window
        if window is None:
            return None
        return {
            "success": window.success,
            "timed_out": window.timed_out,
            "score": window.score,
            "stages": window.stage_progress(),
        }

    def get_joint_positions(self) -> tuple[float | None, ...]:
        """Read the 66 measured positions in MOTION_JOINTS order, independent of articulation order."""
        self._sync_episode()
        return self._read_joint_values("joint_pos")[: len(MOTION_JOINTS)]

    def send_joint_positions(self, positions: Sequence[float]) -> None:
        """Retain one 66-axis target in MOTION_JOINTS order for every part."""
        self._check_owner()
        if len(positions) != len(MOTION_JOINTS) or not all(math.isfinite(value) for value in positions):
            raise ValueError("Expected 66 finite joint positions in MOTION_JOINTS order")
        values = dict(zip(MOTION_JOINTS, positions))
        self.send_targets({part: [values[name] for name in names] for part, names in PART_JOINTS.items()})

    def send_targets(self, targets: Mapping[str, Sequence[float]]) -> None:
        """Validate a whole submission and retain its joint targets until replaced or reset.

        Args:
            targets: Part names of PART_JOINTS mapped to absolute positions in that order, in radians.
                Positions outside the joint limits are clipped; with native control processing the
                processor applies the motion-joint limits. "chassis" accepts only a zero (vx, vy, wz).
        """
        self._sync_episode()
        if not targets:
            raise ValueError("Empty command")
        updates = {}
        for part, values in targets.items():
            values = tuple(float(value) for value in values)
            if not all(math.isfinite(value) for value in values):
                raise ValueError(f"{part}: non-finite target")
            if part == "chassis":
                if len(values) != 3 or any(value != 0 for value in values):
                    raise ValueError("Only zero chassis velocity is supported")
                continue
            names = PART_JOINTS.get(part)
            if names is None:
                raise ValueError(f"Unsupported command part: {part}")
            if len(values) != len(names):
                raise ValueError(f"{part}: expected {len(names)} positions")
            for name, value in zip(names, values):
                lower, upper = self._limits[name]
                updates[name] = min(upper, max(lower, value))
        # No target changes until every part passes.
        self._targets.update(updates)
        self._pending_parts.update(part for part in targets if part != "chassis")

    def build_step_actions(self) -> tuple[torch.Tensor, dict[str, tuple[float, ...]]]:
        """Build the 79-axis action tensor and the joint targets it carries.

        Returns:
            Device-local actions, and the targets of each part after float32 rounding.
        """
        self._sync_episode()
        row = [self._targets[name] for name in POSITION_JOINTS] + [0.0] * len(WHEEL_JOINTS)
        # Convert once on CPU so returned targets include the action tensor's float32 rounding.
        actions_cpu = torch.tensor([row], dtype=torch.float32)
        rounded = actions_cpu[0].tolist()
        targets = {
            part: tuple(rounded[self._position_indices[name]] for name in names) for part, names in PART_JOINTS.items()
        }
        if self._native_processing:
            # Each of the five bits marks an arrival, independent of the target values.
            # Reuse device masks while the native processor consumes each arrival as usual.
            parts = frozenset(self._pending_parts)
            mask = self._part_masks.get(parts)
            if mask is None:
                mask = torch.tensor(
                    [[part in parts for part in _CONTROL_PARTS]],
                    dtype=torch.uint8,
                    device=self._base.device,
                )
                self._part_masks[parts] = mask
            self._position_action.set_command_masks(mask, mask, on_consumed=self._pending_parts.clear)
        return actions_cpu.to(self._base.device), targets

    def step(self) -> dict[str, tuple[float, ...]]:
        """Advance one control step with the retained targets.

        Returns:
            The executed joint targets of each part and, with a chassis, its effective (vx, vy, wz).
        """
        actions, executed = self.build_step_actions()
        episode = self._episode_id
        previous_step = self._base.common_step_counter
        self.env.step(actions)
        self._pending_parts.clear()
        chassis = getattr(self._base, "d01_chassis", None)
        if chassis is not None:
            executed["chassis"] = tuple(chassis.effective_command[0].detach().cpu().tolist()[:3])
        if self._base.get_episode_index(0) + 1 != episode:
            if chassis is not None and int(chassis.last_step_status[0]) < 0:
                raise HostFaultError(
                    f"Chassis control fault {int(chassis.last_step_status[0])} at step {previous_step + 1}; environment"
                    " reset"
                )
            status = getattr(self._position_action, "last_step_status", None)
            if status is not None and int(status[0]) < 0:
                code = int(status[0]) & 0xFFFFFFFF
                raise HostFaultError(
                    f"Native control fault 0x{code:08X} at step {previous_step + 1}; environment reset"
                )
            raise HostFaultError("Environment reset during step")
        if self._base.common_step_counter != previous_step + 1:
            raise HostFaultError("Expected exactly one completed host step")
        if chassis is not None and int(chassis.status[0]) < 0:
            message = (
                f"Chassis control fault {int(chassis.status[0])} at step {previous_step + 1};"
                " physics paused, waiting for an explicit reset"
            )
            if chassis.fault_trace is not None:
                try:
                    path = chassis.fault_trace.save(episode_id=episode, fault_step=previous_step + 1)
                    _LOGGER.error("D01_CHASSIS_FAULT_TRACE: %s", path)
                    message += f"; diagnostics: {path}"
                except Exception:
                    _LOGGER.exception("Could not save chassis control fault trace")
            raise ControlFaultError(message)
        status = getattr(self._position_action, "status", None)
        control_status = int(status[0]) if status is not None else 0
        if control_status < 0:
            code = control_status & 0xFFFFFFFF
            message = f"Native control fault 0x{code:08X} at step {previous_step + 1}; waiting for an explicit reset"
            trace = getattr(self._position_action, "fault_trace", None)
            if trace is not None:
                try:
                    path = trace.save(episode_id=episode, fault_step=previous_step + 1)
                    _LOGGER.error("D01_CONTROL_FAULT_TRACE: %s", path)
                except Exception:
                    _LOGGER.exception("Could not save native control fault trace")
            raise ControlFaultError(message)
        hold = control_status & 0x1F
        if hold != self._control_hold:
            held_parts = [part for bit, part in enumerate(_CONTROL_PARTS) if hold & (1 << bit)]
            _LOGGER.warning(
                "D01_CONTROL_HOLD step=%s held_parts=%s; targets outside the recovery range are rejected",
                previous_step + 1,
                ",".join(held_parts) if held_parts else "none (released)",
            )
            self._control_hold = hold
        if self._task_window is not None:
            self._task_window.observe_step()
        return executed

    def get_tactile(self, env_ids=None, *, sensor_ids=None):
        """Read completed-step tactile caches, preserving geometry and force capture times.

        Args:
            env_ids: None or [0] selects the robot; an empty sequence selects none.
            sensor_ids: Fingertip IDs of the descriptor; None selects every configured fingertip.

        Returns:
            Per-environment TactileFrame mappings of retained device tensors, without device transfer.
        """
        self._sync_episode()
        selected = self._env_ids_to_tuple(env_ids)
        configured = tuple(sensor.sensor_id for sensor in self._descriptor.tactile)
        requested = configured if sensor_ids is None else sensor_ids
        if not isinstance(requested, Sequence) or isinstance(requested, (str, bytes)):
            raise InvalidSelectionError("Expected a sequence of tactile sensor IDs")
        requested = tuple(requested)
        if any(name not in configured for name in requested) or len(set(requested)) != len(requested):
            raise InvalidSelectionError("Select each configured tactile sensor at most once")
        if not selected:
            return {}
        if not requested:
            return {0: {}}
        manager = self._base.d01_tactile_manager
        step = self._base.common_step_counter
        if step < 1 or manager.last_step != step:
            return {0: dict.fromkeys(requested)}
        data = manager.data
        geometry_time = data["geometry_time_s"][0, 0].item() if "geometry_time_s" in data else -1.0
        force_time = data["force_time_s"][0, 0].item()
        geometry_step = round(geometry_time / self._base.step_dt) if geometry_time > 0 else None
        force_step = round(force_time / self._base.step_dt) if force_time > 0 else None
        if any(value is not None and value > step for value in (geometry_step, force_step)):
            raise HostFaultError("Tactile capture is newer than the completed simulation boundary")
        ready = None
        if data["force6d"].is_cuda:
            ready = torch.cuda.Event()
            ready.record(torch.cuda.current_stream(data["force6d"].device))
        deform3 = data.get("deform3") if geometry_step is not None else None
        frames = {}
        for name in requested:
            index = configured.index(name)
            # The manager replaces published tensors rather than overwriting them; these
            # individual views remain valid across later updates and reset.
            frames[name] = TactileFrame(
                self._episode_id,
                step,
                deform=data["image"][0, index] if geometry_step is not None else None,
                deform3=deform3[0, index] if deform3 is not None else None,
                geometry_step=geometry_step,
                force6d=data["force6d"][0, index] if force_step is not None else None,
                force_step=force_step,
                ready_event=ready,
            )
        return {0: frames}

    def get_images(
        self,
        env_ids: Sequence[int] | None = None,
        *,
        camera_ids: Sequence[str] | None = None,
    ) -> dict[int, dict[str, ImageFrame | None]]:
        """Return the latest sampled RGB frames without stepping or rendering.

        Args:
            env_ids: None or [0] selects the robot; an empty sequence selects none.
            camera_ids: None selects configured cameras; an empty sequence selects none.

        Returns:
            Owned RGB frames or None for unavailable cameras in each selected environment.
        """
        self._sync_episode()
        selected = self._env_ids_to_tuple(env_ids)
        configured = tuple(camera.camera_id for camera in self._descriptor.cameras)
        if camera_ids is None:
            requested = configured
        else:
            if not isinstance(camera_ids, Sequence) or isinstance(camera_ids, (str, bytes)):
                raise InvalidSelectionError("Expected a sequence of camera IDs")
            requested = tuple(camera_ids)
            valid_camera_ids = all(type(camera_id) is str and camera_id in configured for camera_id in requested)
            if not valid_camera_ids or len(set(requested)) != len(requested):
                raise InvalidSelectionError("Select each configured camera at most once")
        if not selected:
            return {}
        if not requested:
            return {0: {}}
        stream = getattr(self._base, "d01_camera_stream", None)
        frames = stream.frames if stream is not None else {}
        capture_step = stream.capture_step if stream is not None else None
        if not frames or capture_step is None:
            return {0: dict.fromkeys(requested)}
        if capture_step > self._base.common_step_counter:
            raise HostFaultError("Camera capture is newer than the completed simulation boundary")
        identity = (self._episode_id, stream.capture_count, capture_step)
        if identity != self._image_identity:
            images = {}
            ready = stream.capture_ready_event
            for camera in self._descriptor.cameras:
                rgb_batch = frames.get(CAMERA_SCENE_NAMES[camera.camera_id])
                if rgb_batch is None:
                    images[camera.camera_id] = None
                    continue
                rgb = rgb_batch[0]
                if tuple(rgb.shape) != (camera.height, camera.width, 3) or rgb.dtype != torch.uint8:
                    raise HostFaultError("Camera must publish calibrated HWC RGB uint8")
                images[camera.camera_id] = ImageFrame(self._episode_id, capture_step, rgb, ready)
            self._images = images
            self._image_identity = identity
        return {0: {name: self._images[name] for name in requested}}
