# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""D01 parameters independent of the simulation runtime."""

import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from scene_builder.config import missing_model_reason
from sharpa_d01.robot.joints import ALL_JOINTS, MOTION_JOINTS

PHYSICS_SOLVERS = ("mujoco_warp", "mujoco_cpu")
"""Canonical solver names shared with D01 recordings and experiment configurations."""

PREVIEW_QUALITIES = ("full", "performance")
"""Switchable OVRTX profiles for the standalone task preview."""


def interactive_physics_solver(num_envs: int) -> str:
    """Choose the default for a local Agent or preview without overriding the recording or evaluation profile."""
    if num_envs < 1:
        raise ValueError("Expected at least one D01 environment")
    return "mujoco_cpu" if num_envs == 1 else "mujoco_warp"


def add_physics_argument(parser, *, default_help="Defaults to the robot configuration."):
    """Accept both short backend names (cpu, gpu) and MuJoCo solver names."""
    aliases = {"gpu": "mujoco_warp", "cpu": "mujoco_cpu"}
    parser.add_argument(
        "--physics-solver",
        "--physics_solver",
        "--physics",
        type=lambda name: aliases.get(name.lower(), name.lower()),
        choices=PHYSICS_SOLVERS,
        help=f"CPU (mujoco_cpu) or GPU (mujoco_warp). {default_help}",
    )


def asset_path(value: str | Path | None = None, robot_config: "RobotCfg | None" = None) -> Path:
    """Return an existing USD path using an explicit value, environment override, then robot configuration."""
    value = value or os.environ.get("SHARPA_D01_USD")
    if not value:
        value = (robot_config or load_robot_config()).robot_usd
    path = Path(value).expanduser().resolve()
    if reason := missing_model_reason(path):
        raise FileNotFoundError(f"D01 {reason}")
    return path


def read_joint_parameters(usd_path: str | Path) -> dict[str, dict[str, float | None]]:
    """Read USD effort limits and armature without reading gains or modifying the asset."""
    from pxr import Usd, UsdPhysics

    stage = Usd.Stage.Open(str(usd_path))
    parameters = {}
    for prim in stage.Traverse():
        name = prim.GetName()
        if name not in ALL_JOINTS:
            continue
        joint_type = UsdPhysics.PrismaticJoint if "slider_joint" in name else UsdPhysics.RevoluteJoint
        if not prim.IsA(joint_type):
            continue
        kind = "linear" if "slider_joint" in name else "angular"
        drive = UsdPhysics.DriveAPI(prim, kind)
        effort_attr = drive.GetMaxForceAttr()
        effort = effort_attr.Get() if effort_attr and effort_attr.HasAuthoredValueOpinion() else None
        parameters[name] = {
            "max_force": effort,
            "armature": prim.GetAttribute("physxJoint:armature").Get() or 0.0,
        }
    missing = set(ALL_JOINTS) - parameters.keys()
    if missing:
        raise ValueError(f"D01 USD is missing expected joints or joint types: {sorted(missing)}")
    return parameters


def _validate_joint_values(values: dict, label: str, *, complete: bool, nonnegative: bool) -> None:
    """Validate exact joint names and numeric values in a configuration field."""
    if not isinstance(values, dict):
        raise ValueError(f"{label} must be an object keyed by joint name")
    unknown = set(values) - set(ALL_JOINTS)
    missing = set(ALL_JOINTS) - set(values) if complete else set()
    if unknown or missing:
        raise ValueError(f"{label}: unknown joints {sorted(unknown)}; missing joints {sorted(missing)}")
    for name, value in values.items():
        if type(value) not in (int, float) or not math.isfinite(value) or (nonnegative and value < 0):
            raise ValueError(f"{label}.{name} must be finite" + (" and nonnegative" if nonnegative else ""))


@dataclass
class ControlCfg:
    """Explicit joint-space gains and optional limits for joints without a USD drive limit."""

    kp: dict[str, float]
    """Required for every joint, in Nm/rad for revolute joints or N/m for sliders."""
    kd: dict[str, float]
    """Required for every joint, in Nm s/rad or N s/m."""
    effort_limit: dict[str, float] = field(default_factory=dict)
    """Fallbacks in Nm or N, used only when the USD has no authored drive limit."""
    command_delay_s: dict[str, float] = field(default_factory=dict)
    """Additional command transport delay per motion joint, in seconds; omitted joints use zero."""
    target_limit_margin_deg: dict[str, float] = field(default_factory=dict)
    """Inset native control targets from joint limits; measured feedback is unchanged."""
    friction: dict[str, float] = field(default_factory=dict)
    """In-memory Newton dry friction effort in Nm or N; omitted joints retain the USD value."""
    viscous_friction: dict[str, float] = field(default_factory=dict)
    """In-memory passive damping in Nm s/rad or N s/m, separate from drive kd."""

    def __post_init__(self):
        _validate_joint_values(self.kp, "control.kp", complete=True, nonnegative=True)
        _validate_joint_values(self.kd, "control.kd", complete=True, nonnegative=True)
        _validate_joint_values(self.effort_limit, "control.effort_limit", complete=False, nonnegative=True)
        _validate_joint_values(self.command_delay_s, "control.command_delay_s", complete=False, nonnegative=True)
        _validate_joint_values(self.friction, "control.friction", complete=False, nonnegative=True)
        _validate_joint_values(self.viscous_friction, "control.viscous_friction", complete=False, nonnegative=True)
        _validate_joint_values(
            self.target_limit_margin_deg, "control.target_limit_margin_deg", complete=False, nonnegative=True
        )
        for name in self.target_limit_margin_deg:
            if name not in MOTION_JOINTS:
                raise ValueError("control.target_limit_margin_deg requires motion joints")
        for name, value in self.command_delay_s.items():
            if name not in MOTION_JOINTS or value > 1.0:
                raise ValueError("control.command_delay_s requires motion joints and delays in [0, 1] seconds")

    def joint_parameters(self, name: str, source: dict) -> tuple[float, float, float, float]:
        """Return JSON gains, a USD-first effort limit, and USD armature for one joint."""
        effort = source["max_force"]
        if effort is None:
            if name not in self.effort_limit:
                raise ValueError(f"{name}: no USD maxForce; set control.effort_limit.{name} in the robot JSON")
            effort = self.effort_limit[name]
        if math.isnan(effort) or effort < 0:
            raise ValueError(f"{name}: USD maxForce must be nonnegative")
        return self.kp[name], self.kd[name], effort, source["armature"]


@dataclass
class InitialStateCfg:
    """Initial base pose relative to the environment (E), and joint positions."""

    t_E_B: list[float]
    """Base (B) origin in the environment frame, in meters."""
    q_E_B: list[float]
    """Unit quaternion rotating B into E, in wxyz order."""
    joint_pos: dict[str, float]
    """Position for every joint, in radians or meters for sliders."""

    def __post_init__(self):
        for name, values, size in (("t_E_B", self.t_E_B, 3), ("q_E_B", self.q_E_B, 4)):
            if not isinstance(values, (list, tuple)) or len(values) != size:
                raise ValueError(f"initial_state.{name} must contain {size} numbers")
            if any(type(value) not in (int, float) or not math.isfinite(value) for value in values):
                raise ValueError(f"initial_state.{name} must contain finite numbers")
        if not math.isclose(sum(value * value for value in self.q_E_B), 1.0, abs_tol=1e-6):
            raise ValueError("initial_state.q_E_B must be a unit quaternion in wxyz order")
        _validate_joint_values(self.joint_pos, "initial_state.joint_pos", complete=True, nonnegative=False)


@dataclass
class PhysicsCfg:
    """Newton and MuJoCo settings supplied by the robot JSON."""

    dt: float
    """Simulation step duration in seconds, before Newton substeps."""
    decimation: int
    """Simulation steps per control action."""
    collision_gap: float
    """Newton contact gap in meters."""
    iterations: int
    line_search_iterations: int
    nconmax: int
    njmax: int
    num_substeps: int = 1
    """Solver subdivisions per physics step."""
    contact_time_constant_s: float = 0.02
    """Time in which a critically damped contact pushes interpenetrating shapes apart (MuJoCo's solref); smaller is
    stiffer, down to two solver steps. The default is MuJoCo's and that of recordings without this field."""
    hand_contact_time_constant_s: float | None = None
    """Time constant of contacts with the hands, except shapes whose USD authors solref (fingertip pads); None uses
    contact_time_constant_s."""
    full_object_hulls: bool = False
    """Give non-robot convex colliders every source vertex in MuJoCo contacts; robot hulls keep the vertex cap."""

    solver: str = "mujoco_warp"
    """MuJoCo backend. Recordings without a solver were made with Warp."""

    def __post_init__(self):
        if self.solver not in PHYSICS_SOLVERS:
            raise ValueError(f"Unknown D01 physics solver: {self.solver}")
        if type(self.dt) not in (int, float) or not math.isfinite(self.dt) or self.dt <= 0:
            raise ValueError("physics.dt must be finite and positive")
        if (
            type(self.collision_gap) not in (int, float)
            or not math.isfinite(self.collision_gap)
            or self.collision_gap < 0
        ):
            raise ValueError("physics.collision_gap must be finite and nonnegative")
        time_constants = {"contact_time_constant_s": self.contact_time_constant_s}
        if self.hand_contact_time_constant_s is not None:
            time_constants["hand_contact_time_constant_s"] = self.hand_contact_time_constant_s
        for name, value in time_constants.items():
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"physics.{name} must be finite")
        for value in (
            self.decimation,
            self.num_substeps,
            self.iterations,
            self.line_search_iterations,
            self.nconmax,
            self.njmax,
        ):
            if type(value) is not int or value < 1:
                raise ValueError("Solver counts and decimation must be positive integers")
        # MuJoCo raises shorter time constants to two solver steps.
        for name, value in time_constants.items():
            if value < 2.0 * self.dt / self.num_substeps:
                raise ValueError(f"physics.{name} must be at least two solver steps")


@dataclass
class RobotCfg:
    """Robot and simulation parameters loaded together from one JSON document."""

    robot_usd: str
    """Absolute robot USD path, expanded relative to the JSON file when loaded."""

    control: ControlCfg
    initial_state: InitialStateCfg
    physics: PhysicsCfg


def robot_config_path(value: str | Path | None = None) -> Path:
    """Return the supplied JSON path or the configuration shipped with this package."""
    return Path(value).expanduser().resolve() if value else Path(__file__).with_name("robot") / "robot_config.json"


def _unique_json_keys(pairs: list[tuple]) -> dict:
    """Reject duplicate JSON keys instead of silently discarding parameter values."""
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def load_robot_config(value: str | Path | None = None) -> RobotCfg:
    """Load and validate a complete JSON configuration without Python or USD gain defaults."""
    path = robot_config_path(value)
    try:
        data = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_json_keys)
        if not isinstance(data, dict) or set(data) != {"robot_usd", "control", "initial_state", "physics"}:
            raise ValueError("Expected exactly robot_usd, control, initial_state and physics fields")
        if not isinstance(data["robot_usd"], str) or not data["robot_usd"].strip():
            raise ValueError("robot_usd must be a nonempty path string")
        usd_path = Path(data["robot_usd"]).expanduser()
        if not usd_path.is_absolute():
            usd_path = path.parent / usd_path
        return RobotCfg(
            robot_usd=str(usd_path.resolve()),
            control=ControlCfg(**data["control"]),
            initial_state=InitialStateCfg(**data["initial_state"]),
            physics=PhysicsCfg(**data["physics"]),
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid D01 configuration {path}: {exc}") from exc


@dataclass
class CameraCaptureCfg:
    """Optional per-environment camera overrides; defaults preserve the calibrated camera groups."""

    head_image_size: tuple[int, int] | None = None
    """Head output width and height; None retains head_camera.json."""
    wrist_enabled: bool = True
    """Create and sample the wrist pair in addition to the head pair."""
    renderer_cfg: Any = None
    """Optional Isaac Lab renderer configuration for these camera sensors only."""
    export_render: bool = False
    """Render these cameras with the replay export profile (projects/grimo/export.json), as exported recordings are."""

    def __post_init__(self):
        if self.head_image_size is not None:
            assert len(self.head_image_size) == 2 and all(
                type(value) is int and value > 0 for value in self.head_image_size
            ), "head_image_size must contain positive integer width and height"
        assert not (self.export_render and self.renderer_cfg is not None), "export_render replaces renderer_cfg"


@dataclass
class RenderCfg:
    """Optional scene viewer, independent of the OVRTX robot-camera sensors."""

    backend: str = "none"
    width: int = 1920
    height: int = 1080
    preview: str = "full"
    """Local display profile: full scene and sensor panels, the cached left-eye image, or a fixed third-person
    image rendered by the robot cameras' OVRTX renderer from the scene's viewer eye and look-at point."""
    preview_fps: float = 15.0
    """Maximum wall-clock image refresh rate for the mono and third-person windows."""
    preview_eye: list[float] | None = None
    """Optional third-person eye in environment coordinates [m]; overrides the scene viewer together with lookat."""
    preview_lookat: list[float] | None = None
    """Optional third-person look-at point in environment coordinates [m]."""
    realtime_preview: bool = False
    """Pace the single-world task preview to simulation time independently of physics and render quality."""
    preview_quality: str | None = None
    """Initial third-person render profile. None leaves the camera renderer under its caller's control."""

    def __post_init__(self):
        assert self.preview_quality is None or self.preview_quality in PREVIEW_QUALITIES
        assert self.preview in ("mono", "full", "third_person"), "Preview must be mono, full or third_person"
        assert math.isfinite(self.preview_fps) and self.preview_fps > 0, "Preview FPS must be finite and positive"
        paired = (self.preview_eye is None) == (self.preview_lookat is None)
        assert paired, "Set preview_eye and preview_lookat together"
        for point in (self.preview_eye, self.preview_lookat):
            assert point is None or (len(point) == 3 and all(math.isfinite(v) for v in point)), "Need 3 finite values"
        if self.backend not in ("none", "ovrtx"):
            raise ValueError("D01 supports only render.backend=ovrtx or none")
        if any(not isinstance(value, int) or value < 1 for value in (self.width, self.height)):
            raise ValueError("Render dimensions must be positive integers")
