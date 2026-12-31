# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Read D01 scene assets, baseline poses and randomization without initializing simulation."""

import json
import math
import re
import secrets
from dataclasses import dataclass, field, replace
from pathlib import Path

from isaaclab_arena.utils.dicts import unique_json_keys

RIGID_BODY_TYPES = ("rigid", "kinematic")
SIMPLE_COLLISIONS = ("convexHull", "boundingCube", "boundingSphere")

LFS_POINTER = b"version https://git-lfs"
"""First bytes of a file whose Git LFS content has not been downloaded."""


def _check_vector(values, size: int, label: str) -> None:
    """Require a finite numeric vector of the specified length."""
    if not isinstance(values, (list, tuple)) or len(values) != size:
        raise ValueError(f"{label} must contain {size} numbers")
    if any(type(value) not in (int, float) or not math.isfinite(value) for value in values):
        raise ValueError(f"{label} must contain finite numbers")


@dataclass
class SceneAssetCfg:
    """A USD asset and its initial pose in the local environment frame E."""

    name: str
    usd_path: str = ""
    type: str = "static"
    """static for fixed colliders, rigid or kinematic for one body, articulation for joints, or visual for scenery."""
    t_E_O: list[float] | None = None
    """Asset origin O in environment frame E, in meters."""
    q_E_O: list[float] | None = None
    """Unit quaternion from O to E in wxyz order."""
    scale: list[float] = field(default_factory=lambda: [1.0, 1.0, 1.0])
    collision_approximation: str = "convexHull"
    """Approximation authored on USD mesh colliders and skipped by D01 Newton physics."""
    material_paths: list[str] = field(default_factory=list)
    """Asset-relative prims receiving the declared material; empty preserves authored materials."""
    material: dict = field(default_factory=dict)
    """Optional PreviewSurface parameters or an MDL resource selected at build time."""
    enabled: bool = True
    mass_kg: float | None = None
    """Optional rigid-body mass override; None preserves USD or backend density settings."""
    viewer_source_usd: bool = False
    """Legacy scene option. The RTX viewer now displays the simulation USD directly."""
    preserve_lights: bool = False
    """Keep asset-authored lights in the viewer and sensor scene."""
    initial_joint_positions: dict[str, float] = field(default_factory=dict)
    """Articulation joint defaults, in radians for revolute joints or meters for prismatic joints."""
    parent_id: str | None = None
    """Parent background, or a standalone articulation when excluding bundled static geometry."""
    prim_path: str | None = None
    """Object path relative to the parent's USD default prim."""
    visible: bool = True
    collision_enabled: bool = True
    visible_in_replay: bool | None = None
    """Replay visibility override; None preserves capture visibility."""
    static_scenery: bool = False
    """Supplemental benchmark scenery, fixed at its initial pose with collisions."""
    replay_visual_only: bool = False
    """Internal replay setting: bake authored joints and remove physics from supplemental scenery."""
    reset_nested_physics: bool = True
    """For backgrounds, reset physics bodies that have no explicit scene entry."""

    def __post_init__(self):
        reserved = {
            "robot",
            "light",
            "num_envs",
            "env_spacing",
            "replicate_physics",
            "lazy_sensor_update",
            "filter_collisions",
            "head_camera_left",
            "head_camera_right",
            "wrist_camera_left",
            "wrist_camera_right",
        }
        if not isinstance(self.name, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", self.name):
            raise ValueError("Asset name must start with a letter and contain only letters, digits and underscores")
        if type(self.reset_nested_physics) is not bool or (not self.reset_nested_physics and self.type != "background"):
            raise ValueError(f"{self.name}: reset_nested_physics can only be disabled for a background")
        if self.name in reserved:
            raise ValueError(f"Reserved scene asset name: {self.name}")
        if self.parent_id is not None:
            if self.usd_path or not isinstance(self.parent_id, str) or not self.parent_id:
                raise ValueError(f"{self.name}: choose usd_path or parent_id with prim_path")
            if (
                not isinstance(self.prim_path, str)
                or not self.prim_path
                or any(not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", p) for p in self.prim_path.split("/"))
            ):
                raise ValueError(f"{self.name}.prim_path must be a relative USD prim path")
        elif not isinstance(self.usd_path, str) or not self.usd_path.strip() or self.prim_path is not None:
            raise ValueError(f"{self.name}.usd_path must be a nonempty path without prim_path")
        if self.type not in ("static", *RIGID_BODY_TYPES, "articulation", "visual", "background"):
            raise ValueError(f"{self.name}: unsupported asset type {self.type}")
        for flag in ("visible", "collision_enabled", "replay_visual_only", "static_scenery"):
            if type(getattr(self, flag)) is not bool:
                raise ValueError(f"{self.name}.{flag} must be boolean")
        if self.visible_in_replay is not None and type(self.visible_in_replay) is not bool:
            raise ValueError(f"{self.name}.visible_in_replay must be boolean or null")
        if type(self.enabled) is not bool:
            raise ValueError(f"{self.name}.enabled must be a boolean")
        if type(self.viewer_source_usd) is not bool or type(self.preserve_lights) is not bool:
            raise ValueError(f"{self.name}.viewer_source_usd and preserve_lights must be booleans")
        if self.viewer_source_usd and self.type not in ("static", "background"):
            raise ValueError(f"{self.name}.viewer_source_usd requires a static asset")
        if (self.t_E_O is None) != (self.q_E_O is None):
            raise ValueError(f"{self.name}: provide both t_E_O and q_E_O or neither")
        if self.t_E_O is not None:
            _check_vector(self.t_E_O, 3, f"{self.name}.t_E_O")
            _check_vector(self.q_E_O, 4, f"{self.name}.q_E_O")
        if self.q_E_O is not None and not math.isclose(sum(value * value for value in self.q_E_O), 1.0, abs_tol=1e-6):
            raise ValueError(f"{self.name}.q_E_O must be a unit quaternion in wxyz order")
        _check_vector(self.scale, 3, f"{self.name}.scale")
        if any(value <= 0 for value in self.scale):
            raise ValueError(f"{self.name}.scale must be positive")
        if self.collision_approximation not in SIMPLE_COLLISIONS:
            raise ValueError(f"{self.name}.collision_approximation must be one of {SIMPLE_COLLISIONS}; no CoACD")
        if not isinstance(self.material_paths, list):
            raise ValueError(f"{self.name}.material_paths must be a list")
        for value in self.material_paths:
            if not isinstance(value, str) or not value or value.startswith("/") or ".." in value.split("/"):
                raise ValueError(f"{self.name}.material_paths must be asset-relative prim paths")
        validate_material(self.material)
        if self.material and not self.material_paths:
            raise ValueError(f"{self.name}.material requires material_paths")
        if self.mass_kg is not None and (
            self.type not in RIGID_BODY_TYPES
            or type(self.mass_kg) not in (int, float)
            or not math.isfinite(self.mass_kg)
            or self.mass_kg <= 0
        ):
            raise ValueError(f"{self.name}.mass_kg must be positive and requires a rigid or kinematic asset")
        if self.static_scenery and (self.type != "static" or self.replay_visual_only or not self.collision_enabled):
            raise ValueError(f"{self.name}: static scenery requires static collision geometry")
        self._validate_initial_joint_positions()

    def _validate_initial_joint_positions(self) -> None:
        """Check the joint positions of an articulation, or of static scenery whose joints are baked."""
        if not isinstance(self.initial_joint_positions, dict):
            raise ValueError(f"{self.name}.initial_joint_positions must be a mapping")
        if self.initial_joint_positions and self.type != "articulation" and not self.static_scenery:
            raise ValueError(f"{self.name}.initial_joint_positions requires an articulation")
        for joint_name, value in self.initial_joint_positions.items():
            if not isinstance(joint_name, str) or not joint_name.strip():
                raise ValueError(f"{self.name}.initial_joint_positions requires nonempty joint names")
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"{self.name}.initial_joint_positions values must be finite numbers")


@dataclass
class SceneLightCfg:
    """One global dome light shared by all environment instances."""

    enabled: bool = True
    intensity: float = 1500.0
    color: list[float] = field(default_factory=lambda: [0.75, 0.75, 0.75])

    texture_file: str = ""
    """Optional dome-light HDR resource, selected at build time."""

    def __post_init__(self):
        if type(self.enabled) is not bool:
            raise ValueError("light.enabled must be a boolean")
        if type(self.intensity) not in (int, float) or not math.isfinite(self.intensity) or self.intensity < 0:
            raise ValueError("light.intensity must be finite and nonnegative")
        _check_vector(self.color, 3, "light.color")
        if any(value < 0 or value > 1 for value in self.color):
            raise ValueError("light.color components must be in [0, 1]")


@dataclass
class PlacementCfg:
    """Offsets from the nominal root pose.

    In uniform placement, x points ahead of the robot's nominal heading and y to its left; otherwise x and y follow
    the axes of the local environment frame E. Yaw is about E z.
    """

    enabled: bool = True
    offset_x_m: tuple[float, float] = (0.0, 0.0)
    offset_y_m: tuple[float, float] = (0.0, 0.0)
    yaw_offset_deg: tuple[float, float] = (0.0, 0.0)
    follow: str | None = None
    """Rigid object whose reset transform is shared.

    A follower's own offsets are drawn in the leader's nominal heading frame and applied to the follower's
    nominal pose before the leader's transform, so it moves within the leader (e.g. food inside a pan).
    """

    uniform_orientation: bool = False
    """Draw a uniform rotation in 3D at each randomized reset."""
    release_height_m: float | None = None
    """Raise the object above its nominal pose on release. Followers inherit the leader's height."""

    def __post_init__(self):
        if type(self.enabled) is not bool:
            raise ValueError("placement.enabled must be boolean")
        for name in ("offset_x_m", "offset_y_m", "yaw_offset_deg"):
            setattr(self, name, _range(getattr(self, name), name))
        if self.yaw_offset_deg[1] - self.yaw_offset_deg[0] > 360:
            raise ValueError("yaw_offset_deg must span at most 360 degrees")
        if type(self.uniform_orientation) is not bool:
            raise ValueError("uniform_orientation must be boolean")
        if self.uniform_orientation and self.yaw_offset_deg != (0.0, 0.0):
            raise ValueError("Choose uniform_orientation or yaw_offset_deg")
        if self.release_height_m is not None and (
            type(self.release_height_m) not in (int, float)
            or not math.isfinite(self.release_height_m)
            or self.release_height_m < 0
            or self.follow is not None
        ):
            raise ValueError("release_height_m requires a finite nonnegative height on an independent object")
        if self.follow is not None:
            if not isinstance(self.follow, str) or not self.follow:
                raise ValueError("follow must name a rigid or kinematic asset")


@dataclass
class AppearanceCfg:
    """Per-reset numeric material ranges and optional build-time material choices."""

    enabled: bool = True
    color_rgb: list[list[float]] = field(default_factory=list)
    roughness: tuple[float, float] | None = None
    metallic: tuple[float, float] | None = None
    materials: list[dict] = field(default_factory=list)

    def __post_init__(self):
        if type(self.enabled) is not bool:
            raise ValueError("appearance.enabled must be boolean")
        for color in self.color_rgb:
            validate_material({"color": color})
        for name in ("roughness", "metallic"):
            if getattr(self, name) is not None:
                setattr(self, name, _range(getattr(self, name), name, minimum=0, maximum=1))
        for material in self.materials:
            validate_material(material)


@dataclass
class RandomizationCfg:
    """Scene sampling rules shared by online execution and replay appearance augmentation."""

    enabled: bool = False
    """Enable online randomization; replay uses its own appearance mode."""
    seed: int = 42
    placement: dict[str, PlacementCfg] = field(default_factory=dict)
    appearance: dict[str, AppearanceCfg] = field(default_factory=dict)
    light: dict = field(default_factory=dict)
    min_unique_layouts_per_env: int = 5
    placement_mode: str = "constrained"
    pose_groups: dict[str, dict] = field(default_factory=dict)
    """Named, equally likely joint choices of nominal pose offsets for uniform placement."""
    seed_per_env: bool = False
    """Whether environment i places its objects as environment 0 of seed + i does; uniform placement only.

    One Run of N environments then starts from the layouts of N one-environment Runs with consecutive seeds.
    """

    def __post_init__(self):
        if self.placement_mode not in ("constrained", "uniform"):
            raise ValueError("placement_mode must be constrained or uniform")
        if type(self.enabled) is not bool or type(self.seed) is not int or not 0 <= self.seed < 2**31:
            raise ValueError("Randomization requires boolean enabled and a seed in [0, 2**31)")
        if type(self.seed_per_env) is not bool or (self.seed_per_env and self.placement_mode != "uniform"):
            raise ValueError("seed_per_env requires a boolean and uniform placement")
        if type(self.min_unique_layouts_per_env) is not int or self.min_unique_layouts_per_env < 1:
            raise ValueError("min_unique_layouts_per_env must be positive")
        if not isinstance(self.placement, dict) or not isinstance(self.appearance, dict):
            raise ValueError("placement and appearance must be mappings keyed by asset name")
        self.placement = {name: PlacementCfg(**v) if isinstance(v, dict) else v for name, v in self.placement.items()}
        for name, rule in self.placement.items():
            if (rule.uniform_orientation or rule.release_height_m is not None) and (
                self.placement_mode != "uniform" or name == "robot"
            ):
                raise ValueError("3D rotation and release height require uniform placement of a scene object")
            if rule.follow is not None:
                if self.placement_mode != "uniform" or rule.follow == name:
                    raise ValueError("follow requires uniform placement and a different target")
                leader = self.placement.get(rule.follow)
                if leader is not None and leader.follow is not None:
                    raise ValueError("Chained or cyclic follow rules are not supported")
        if not isinstance(self.pose_groups, dict) or (self.pose_groups and self.placement_mode != "uniform"):
            raise ValueError("pose_groups requires a mapping and uniform placement")
        assigned = set()
        for group, choices in self.pose_groups.items():
            if not isinstance(group, str) or not group or not isinstance(choices, dict) or not choices:
                raise ValueError("Each pose group needs a name and at least one named choice")
            targets = set()
            for choice, offsets in choices.items():
                if not isinstance(choice, str) or not choice or not isinstance(offsets, dict):
                    raise ValueError(f"{group}: expected a named choice mapping assets to offsets")
                for name, pose in offsets.items():
                    if not isinstance(pose, dict) or set(pose) - {"offset_xyz_m", "rotation_xyz_deg", "follow"}:
                        raise ValueError(f"{group}.{choice}.{name}: invalid pose offset")
                    if "follow" in pose:
                        rule = self.placement.get(name)
                        leader = pose["follow"]
                        if rule is None or not rule.enabled or rule.follow is None:
                            raise ValueError(f"{name}: a choice of holder requires a nominal placement.follow")
                        if not isinstance(leader, str) or not leader or leader == name:
                            raise ValueError(f"{name}: invalid follow target")
                        leader_rule = self.placement.get(leader)
                        if leader_rule is not None and leader_rule.follow is not None:
                            raise ValueError("Chained or cyclic follow rules are not supported")
                    for key in ("offset_xyz_m", "rotation_xyz_deg"):
                        if key in pose:
                            _check_vector(pose[key], 3, f"{group}.{choice}.{name}.{key}")
                    targets.add(name)
            if not targets or assigned.intersection(targets):
                raise ValueError(f"{group}: each group needs its own nonempty set of targets")
            assigned.update(targets)
        self.appearance = {
            name: AppearanceCfg(**v) if isinstance(v, dict) else v for name, v in self.appearance.items()
        }
        if not isinstance(self.light, dict) or set(self.light) - {
            "intensity",
            "color_rgb",
            "texture_files",
        }:
            raise ValueError("light accepts intensity, color_rgb and texture_files (build-time only)")
        paths = self.light.get("texture_files", [])
        if not isinstance(paths, list) or any(not isinstance(path, str) or not path for path in paths):
            raise ValueError("light.texture_files must be a list of nonempty local paths")
        if "intensity" in self.light:
            _range(self.light["intensity"], "light.intensity", minimum=0)
        for color in self.light.get("color_rgb", []):
            validate_material({"color": color})


@dataclass
class SceneViewerCfg:
    """Initial third-person eye and look-at point in environment coordinates (meters)."""

    eye: tuple[float, float, float] = (5.3, 1.95, 2.15)
    lookat: tuple[float, float, float] = (1.9, 0.0, 0.65)

    def __post_init__(self):
        _check_vector(self.eye, 3, "viewer.eye")
        _check_vector(self.lookat, 3, "viewer.lookat")
        self.eye = tuple(self.eye)
        self.lookat = tuple(self.lookat)
        if self.eye == self.lookat:
            raise ValueError("viewer.eye and viewer.lookat must be distinct")


@dataclass
class SceneRobotCfg:
    """Initial base (B) pose in the environment (E), replacing the robot configuration's for one scene."""

    t_E_B: list[float]
    """Base origin in meters."""
    q_E_B: list[float]
    """Unit quaternion rotating B into E, in wxyz order."""

    def __post_init__(self):
        _check_vector(self.t_E_B, 3, "robot.t_E_B")
        _check_vector(self.q_E_B, 4, "robot.q_E_B")
        if not math.isclose(sum(value * value for value in self.q_E_B), 1.0, abs_tol=1e-6):
            raise ValueError("robot.q_E_B must be a unit quaternion in wxyz order")


@dataclass
class PointInCylinderCfg:
    """Monitor a point on the second body inside a Z-aligned cylinder on the first body, in meters."""

    center_xy: tuple[float, float]
    z_range: tuple[float, float]
    radius: float
    point_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def __post_init__(self):
        _check_vector(self.center_xy, 2, "point_in_cylinder.center_xy")
        _check_vector(self.z_range, 2, "point_in_cylinder.z_range")
        _check_vector(self.point_xyz, 3, "point_in_cylinder.point_xyz")
        if type(self.radius) not in (int, float) or not math.isfinite(self.radius) or self.radius <= 0:
            raise ValueError("point_in_cylinder.radius must be positive and finite")
        if self.z_range[0] >= self.z_range[1]:
            raise ValueError("point_in_cylinder.z_range must increase")


@dataclass
class ContactMaterialCfg:
    """Change material inputs on solver contact or entry into a read-only volume."""

    first: str
    """First asset, optionally followed by a relative collider path."""
    second: str
    """Second asset, optionally followed by a relative collider path."""
    material: str
    """Scene asset name followed by the relative path to its bound USD material."""
    on_contact: dict
    """Material channel values to apply on contact."""
    release_substeps: int | None = 1
    """Consecutive separated substeps before restoration; null latches until reset."""
    point_in_cylinder: PointInCylinderCfg | None = None
    """Use body poses to test a point against a virtual cylinder each physics substep."""

    def __post_init__(self):
        for path in (self.first, self.second, self.material):
            if not isinstance(path, str) or not re.fullmatch(r"[A-Za-z_]\w*(/[A-Za-z_]\w*)*", path, re.ASCII):
                raise ValueError(f"Invalid contact material asset path: {path}")
        if self.first == self.second or "/" not in self.material:
            raise ValueError("Contact materials require distinct endpoints and an asset-relative material path")
        if isinstance(self.point_in_cylinder, dict):
            self.point_in_cylinder = PointInCylinderCfg(**self.point_in_cylinder)
        if self.point_in_cylinder is not None and not isinstance(self.point_in_cylinder, PointInCylinderCfg):
            raise ValueError("point_in_cylinder must be a cylinder definition")
        if self.release_substeps is not None and (type(self.release_substeps) is not int or self.release_substeps < 1):
            raise ValueError("release_substeps must be a positive integer or null")
        if not isinstance(self.on_contact, dict) or not self.on_contact:
            raise ValueError("on_contact requires numeric material channels")
        for channel, value in self.on_contact.items():
            if channel in ("color", "roughness", "metallic"):
                validate_material({channel: value})
            elif channel == "emissive_color":
                _check_vector(value, 3, channel)
                if min(value) < 0:
                    raise ValueError("emissive_color must be nonnegative")
            else:
                raise ValueError(f"Unsupported contact material channel: {channel}")


@dataclass
class SceneCfg:
    """Validated scene assets, randomization and absolute resource paths."""

    assets: list[SceneAssetCfg]
    light: SceneLightCfg
    relations: list[dict] = field(default_factory=list)
    """Arena SpatialRelationSpec dictionaries using asset names as IDs."""
    object_references: list[dict] = field(default_factory=list)
    """Arena ObjectReferenceSpec dictionaries for fixed surfaces inside USD assets."""
    randomization: RandomizationCfg = field(default_factory=RandomizationCfg)
    """Opt-in layout and appearance ranges stored with this scene."""
    dependency_search_paths: list[str] = field(default_factory=list)
    """Additional directories for resolving USD/MDL dependencies in recording snapshots."""
    viewer: SceneViewerCfg = field(default_factory=SceneViewerCfg)
    robot: SceneRobotCfg | None = None
    """Robot base pose of this scene; None keeps the robot configuration's."""

    contact_materials: dict[str, ContactMaterialCfg] = field(default_factory=dict)
    """Named contact-driven material changes, independent in each environment."""

    env_materials: list[dict[str, str]] = field(default_factory=list)
    """Materials of single environments: entry i maps ``<asset>/<prim>`` to the ``<asset>/<material>`` bound to it in
    environment i, one entry per environment. Other prims keep their material; empty leaves every environment alike."""

    task: dict | None = None
    """Optional collection task ID and display name, overriding the task filename, with an optional English
    ``instruction`` for policies, ``episode_length_s`` and ``success`` block (see ``isaaclab_arena.tasks.task_success``) for
    evaluation."""

    def _validate_task(self):
        from isaaclab_arena.tasks.task_success import task_timeout_s, validate_task_success

        if not isinstance(self.task, dict) or not {"id", "name"} <= set(self.task):
            raise ValueError("task must contain nonempty string id and name")
        if not all(isinstance(self.task[key], str) and self.task[key].strip() for key in ("id", "name")):
            raise ValueError("task must contain nonempty string id and name")
        known = {"id", "name", "project", "instruction", "episode_length_s", "no_progress_s", "success"}
        unknown = set(self.task) - known
        if unknown:
            raise ValueError(f"task has unknown keys {sorted(unknown)}")
        instruction = self.task.get("instruction", "nonempty")
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("task.instruction must be a nonempty string")
        length = task_timeout_s(self.task)
        if not isinstance(length, (int, float)) or not math.isfinite(length) or length <= 0:
            raise ValueError("task.episode_length_s must be positive")
        window = self.task.get("no_progress_s", length)
        if not isinstance(window, (int, float)) or not math.isfinite(window) or window <= 0:
            raise ValueError("task.no_progress_s must be positive")
        if "success" in self.task:
            try:
                validate_task_success(self.task["success"], self.task.get("project"))
            except AssertionError as error:
                raise ValueError(str(error)) from error

    def __post_init__(self):
        if self.task is not None:
            self._validate_task()
        assets = {asset.name: asset for asset in self.assets}
        if len(assets) != len(self.assets):
            raise ValueError("Duplicate scene asset names")
        materials = set()
        for name, rule in self.contact_materials.items():
            if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", name):
                raise ValueError(f"Invalid contact material rule name: {name}")
            for endpoint in (rule.first, rule.second, rule.material):
                asset = assets.get(endpoint.split("/", 1)[0])
                if asset is None or not asset.enabled:
                    raise ValueError(f"{name}: unknown or disabled asset in {endpoint}")
                if endpoint in (rule.first, rule.second):
                    if rule.point_in_cylinder is not None:
                        if asset.type not in RIGID_BODY_TYPES or "/" in endpoint:
                            raise ValueError(f"{name}: point_in_cylinder requires rigid or kinematic asset names")
                    elif not asset.collision_enabled:
                        raise ValueError(f"{name}: collisions are disabled for {endpoint}")
            if rule.material in materials:
                raise ValueError(f"Multiple contact rules would write {rule.material}")
            materials.add(rule.material)
        if not isinstance(self.env_materials, list) or not all(isinstance(v, dict) for v in self.env_materials):
            raise ValueError("env_materials must be a list of mappings, one per environment")
        for endpoint in {path for bindings in self.env_materials for pair in bindings.items() for path in pair}:
            name, _, prim_path = endpoint.partition("/")
            if name not in assets or not assets[name].enabled or assets[name].parent_id is not None or not prim_path:
                raise ValueError(f"env_materials: {endpoint} must name a prim below an enabled standalone asset")
        references = set()
        for asset in self.assets:
            if asset.parent_id is None:
                continue
            parent = assets.get(asset.parent_id)
            # An articulation owns all its links, but its USD may also include a floor to omit.
            parent_types = ("background",)
            if asset.type == "static" and not asset.enabled and not asset.visible_in_replay:
                parent_types = ("background", "articulation")
            if parent is None or parent.type not in parent_types or parent.parent_id is not None:
                raise ValueError(f"{asset.name}: parent_id must name a standalone {' or '.join(parent_types)}")
            if asset.enabled and not parent.enabled:
                raise ValueError(f"{asset.name}: enabled child requires enabled parent")
            key = (asset.parent_id, asset.prim_path)
            if key in references:
                raise ValueError(f"Duplicate embedded prim: {key}")
            references.add(key)
        movable_types = RIGID_BODY_TYPES
        if self.randomization.placement_mode == "uniform":
            movable_types = (*RIGID_BODY_TYPES, "articulation")
        for name, rule in self.randomization.placement.items():
            if name != "robot" and (name not in assets or assets[name].type not in movable_types):
                raise ValueError(f"{name}: placement target must be robot or a movable asset for this placement mode")
            if rule.follow is not None and (
                rule.follow not in assets or assets[rule.follow].type not in RIGID_BODY_TYPES
            ):
                raise ValueError(f"{name}: follow must name an existing rigid or kinematic asset")
        for choices in self.randomization.pose_groups.values():
            for offsets in choices.values():
                for name, offset in offsets.items():
                    leader = offset.get("follow")
                    if leader is not None and (
                        leader not in assets
                        or assets[leader].type not in RIGID_BODY_TYPES
                        or not assets[leader].enabled
                    ):
                        raise ValueError(f"{name}: pose group follow must name an enabled rigid or kinematic asset")
                    if name != "robot" and (
                        name not in assets or assets[name].type not in RIGID_BODY_TYPES or not assets[name].enabled
                    ):
                        raise ValueError(
                            f"{name}: pose group target must be robot or an enabled rigid or kinematic asset"
                        )


EVALUATION_SEEDS = range(900_000, 1_000_000)
"""Randomization seeds kept for evaluation layouts; collection seeds avoid them."""


def collection_seed() -> int:
    """Return a random randomization seed in [0, 2**31) outside EVALUATION_SEEDS."""
    seed = secrets.randbelow(2**31 - len(EVALUATION_SEEDS))
    return seed + len(EVALUATION_SEEDS) if seed >= EVALUATION_SEEDS.start else seed


def set_randomization_seed(scene: SceneCfg, seed: int | None) -> SceneCfg:
    """Replace the scene's randomization seed in place and return the scene; None keeps the JSON's seed."""
    if seed is not None:
        assert type(seed) is int and 0 <= seed < 2**31, "Randomization seeds lie in [0, 2**31)"
        scene.randomization.seed = seed
    return scene


_PACKAGE_ROOT = Path(__file__).resolve().parents[1]
PROJECTS_DIR = _PACKAGE_ROOT / "projects"


def scene_config_path(value: str | Path | None = None) -> Path:
    """Return the selected scene definition, using Grimo T01 by default."""
    if value:
        return Path(value).expanduser().resolve()
    return _PACKAGE_ROOT / "projects/grimo/scenes/T01_return_desk_stationery.json"


def scene_preset(scene, filename, project=None):
    """Locate a project's capture or export preset, including for a detached scene snapshot."""
    path = scene_config_path(scene)
    if scene is not None and path.parent.name == "scenes" and path.parent.parent.parent.name == "projects":
        return path.parents[1] / filename
    if project is not None and (not isinstance(project, str) or not project.isidentifier()):
        raise ValueError(f"Invalid task project: {project!r}")
    return PROJECTS_DIR / (project or "grimo") / filename


def read_scene_definition(value: str | Path | None = None) -> tuple[Path, dict]:
    """Read a scene JSON and return its resolved path and fields."""
    path = scene_config_path(value)
    try:
        data = json.loads(path.read_bytes(), object_pairs_hook=unique_json_keys)
    except ValueError as exc:
        raise ValueError(f"Invalid scene configuration {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"Expected a scene object in {path}")
    if (
        path.parent.name == "scenes"
        and path.parent.parent.parent.name == "projects"
        and isinstance(data.get("task"), dict)
    ):
        project = path.parent.parent.name
        if data["task"].setdefault("project", project) != project:
            raise ValueError(f"Task project differs from scene directory: {path}")
    return path, data


def missing_model_reason(path: Path) -> str | None:
    """Return why a model file cannot be loaded and how to get it, or None when its content is present."""
    if not path.is_file():
        return f"USD missing: {path}. The models are in Git LFS, run `git lfs pull` in the repository"
    with path.open("rb") as stream:
        if stream.read(len(LFS_POINTER)) == LFS_POINTER:
            return f"USD not downloaded: {path} is a Git LFS pointer. Run `git lfs pull` in the repository"
    return None


def load_scene_config(value: str | Path | None = None) -> SceneCfg:
    """Load scene JSON, interpreting asset paths relative to that JSON's directory.

    Args:
        value: Custom JSON path; None or an empty string selects the package default.

    Returns:
        Validated settings with absolute asset paths. Disabled assets need not exist on disk.
    """
    path, data = read_scene_definition(value)
    try:
        if (
            not isinstance(data, dict)
            or not {"assets", "light"} <= set(data)
            or set(data)
            - {
                "assets",
                "light",
                "viewer",
                "dependency_search_paths",
                "relations",
                "object_references",
                "task",
                "randomization",
                "robot",
                "contact_materials",
                "env_materials",
            }
        ):
            raise ValueError(
                "Expected assets, light and optional viewer, scene relations, dependencies and randomization"
            )
        if not isinstance(data["assets"], list):
            raise ValueError("assets must be a list")
        assets = []
        names = set()
        for entry in data["assets"]:
            asset = SceneAssetCfg(**entry)
            if asset.name in names:
                raise ValueError(f"Duplicate scene asset name: {asset.name}")
            names.add(asset.name)
            if asset.parent_id is None:
                usd_path = Path(asset.usd_path).expanduser()
                if not usd_path.is_absolute():
                    usd_path = path.parent / usd_path
                usd_path = usd_path.resolve()
                if (asset.enabled or asset.visible_in_replay) and (reason := missing_model_reason(usd_path)):
                    raise ValueError(f"{asset.name}: {reason}")
                asset.usd_path = str(usd_path)
            if asset.material.get("mdl_path"):
                asset.material["mdl_path"] = resource_path(asset.material["mdl_path"], path.parent)
            assets.append(asset)
        search_paths = data.get("dependency_search_paths", [])
        if not isinstance(search_paths, list):
            raise ValueError("dependency_search_paths must be a list of directories")
        directories = []
        for value in search_paths:
            if not isinstance(value, str) or not value.strip():
                raise ValueError("dependency_search_paths must contain nonempty strings")
            directory = Path(value).expanduser()
            if not directory.is_absolute():
                directory = path.parent / directory
            directory = directory.resolve()
            if not directory.is_dir():
                raise ValueError(f"Dependency search directory missing: {directory}")
            directories.append(str(directory))
        light = SceneLightCfg(**data["light"])
        if light.texture_file:
            light.texture_file = resource_path(light.texture_file, path.parent)
        randomization = RandomizationCfg(**data.get("randomization", {}))
        for target in randomization.appearance.values():
            for material in target.materials:
                if material.get("mdl_path"):
                    material["mdl_path"] = resource_path(material["mdl_path"], path.parent)
        if "texture_files" in randomization.light:
            randomization.light["texture_files"] = [
                resource_path(value, path.parent) for value in randomization.light["texture_files"]
            ]
        contact_materials = data.get("contact_materials", {})
        if not isinstance(contact_materials, dict):
            raise ValueError("contact_materials must be a mapping from rule names to rules")
        return SceneCfg(
            randomization=randomization,
            task=data.get("task"),
            assets=assets,
            light=light,
            viewer=SceneViewerCfg(**data.get("viewer", {})),
            robot=SceneRobotCfg(**data["robot"]) if data.get("robot") else None,
            contact_materials={name: ContactMaterialCfg(**rule) for name, rule in contact_materials.items()},
            env_materials=data.get("env_materials", []),
            dependency_search_paths=directories,
            relations=data.get("relations", []),
            object_references=data.get("object_references", []),
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid D01 scene configuration {path}: {exc}") from exc


def resource_path(value, directory):
    """Return an existing local resource path relative to its declaring configuration."""
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = directory / path
    return str(path.resolve(strict=True))


def validate_material(value):
    """Validate numeric surface channels and optional MDL resource identity."""
    if not isinstance(value, dict) or set(value) - {
        "color",
        "roughness",
        "metallic",
        "mdl_path",
    }:
        raise ValueError("Material accepts color, roughness, metallic, mdl_path")
    if value.get("mdl_path") and any(key in value for key in ("color", "roughness", "metallic")):
        raise ValueError("MDL resources cannot be combined with numeric surface parameters")
    for channel in ("color", "roughness", "metallic"):

        if channel not in value:
            continue
        values = value[channel] if channel == "color" else [value[channel]]
        _check_vector(values, 3 if channel == "color" else 1, channel)
        if any(v < 0 or v > 1 for v in values):
            raise ValueError(f"{channel} must lie in [0, 1]")
    if "mdl_path" in value and (not isinstance(value["mdl_path"], str) or not value["mdl_path"]):
        raise ValueError("mdl_path must be a nonempty local path")


def _range(value, label, *, minimum=None, maximum=None):
    _check_vector(value, 2, label)
    low, high = value
    if low > high or (minimum is not None and low < minimum) or (maximum is not None and high > maximum):
        raise ValueError(f"Invalid range for {label}: {value}")
    return tuple(value)


def scene_config_from_graph(graph_spec, asset_catalog: dict[str, SceneAssetCfg]) -> SceneCfg:
    """Adapt a validated Arena graph using explicitly allowed D01 assets.

    The caller retains graph task and embodiment selection; this adapter converts its scene.
    Catalog keys are registry names. Each graph ID becomes the scene asset name.
    """
    from copy import deepcopy

    from isaaclab_arena.environment_spec.arena_env_graph_spec import ArenaEnvGraphSpec

    spec = graph_spec if isinstance(graph_spec, ArenaEnvGraphSpec) else ArenaEnvGraphSpec.from_dict(graph_spec)
    if spec.object_sets:
        raise ValueError("D01 graph adapter requires explicit objects; expand object_sets first")
    assets = []
    for node in [spec.background, *spec.objects]:
        if node.params:
            raise ValueError("D01 graph asset parameters belong in asset_catalog")
        item = replace(deepcopy(asset_catalog[node.registry_name]), name=node.id)
        assets.append(item)
    relations = []
    for relation in spec.relations:
        data = relation.model_dump(exclude_none=True)
        # The graph can name an embodiment differently; D01's scene root is always robot.
        for key in ("subject", "reference"):
            if data.get(key) == spec.embodiment.id:
                data[key] = "robot"
        relations.append(data)
    return SceneCfg(
        assets=assets,
        light=SceneLightCfg(),
        relations=relations,
        object_references=[
            dict(
                v.model_dump(exclude_none=True),
                parent_id="robot" if v.parent_id == spec.embodiment.id else v.parent_id,
            )
            for v in spec.object_references or []
        ],
    )
