# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""D01 tactile parameters and scene, event, observation and physics configuration factories."""

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

DEFORM3_ZERO_CODE = (128, 128, 64)
DEFORM3_MM_PER_CODE_SQUARED = 0.00022
MAX_TANGENTIAL_DISPLACEMENT_M = 0.0005
DEFORM3_MODEL = f"contact surface projection, {1000 * MAX_TANGENTIAL_DISPLACEMENT_M:g} mm tangential limit"

FINGERTIPS = tuple(
    f"{side}_{finger}" for side in ("left", "right") for finger in ("thumb", "index", "middle", "ring", "pinky")
)


@dataclass
class TactileCfg:
    frequency_hz: float
    resolution_step: int
    max_distance_m: float
    alignment_span_m: float
    calibration_directory: str
    target_shape_expr: str
    sites: dict
    compliance: dict
    deform_enabled: bool = True
    """Generate deform geometry and images; contact forces are sampled independently."""
    aggregate_forces: bool = False
    """Use one filtered contact reduction for all fingertips."""
    calibrated_profiles: dict = field(default_factory=dict)
    """Sensor-frame deform3 output gains keyed by fingertip map kind (4F or TH)."""
    full_collision_hulls: bool = False
    """Use all vertices of each declared convex collider for MJWarp and tactile rays."""
    full_target_collision_hulls: bool = False
    """Use full convex hulls only on shapes matching the tactile target expression."""
    force_clip_n: float | None = None
    """Limit each published fingertip force to this magnitude in newtons, keeping its direction; None disables it."""

    def __post_init__(self):
        """Keep the plate_projection key in exports when reading configs that used an alias."""
        from sharpa_d01.tactile.force_clip import validate_force_clip

        self.force_clip_n = validate_force_clip(self.force_clip_n)
        self.calibrated_profiles = {kind: profile.copy() for kind, profile in self.calibrated_profiles.items()}
        for profile in self.calibrated_profiles.values():
            for alias in ("deform3", "tangential_gains"):
                if alias in profile:
                    profile.setdefault("plate_projection", profile.pop(alias))

    @property
    def map_size(self) -> int:
        """Return the number of pixels along each side of a sampled fingertip map."""
        return 240 // self.resolution_step

    @property
    def deform3_enabled(self) -> bool:
        """Whether live geometry includes calibrated XYZ displacement."""
        return self.deform_enabled and bool(self.calibrated_profiles)

    def deform3_gains(self, map_kind: str) -> tuple[float, float, float]:
        """Return the patch, geometry and normal gains for one calibrated pad type."""
        profile = self.calibrated_profiles[map_kind]
        tangent = profile["plate_projection"]
        gains = (tangent["patch_gain"], tangent["geometry_gain"], profile["normal_gain"])
        assert all(math.isfinite(g) and g >= 0 for g in gains), f"Invalid deform3 gains for {map_kind}"
        return gains

    @property
    def geometry_fields(self) -> tuple[str, ...]:
        """Return the spatial maps published at each geometry deadline."""
        if not self.deform_enabled:
            return ()
        fields = ("image", "normal_distance_m", "surface_contact_mask")
        return (*fields, "deform3") if self.deform3_enabled else fields

    @property
    def observation_fields(self) -> tuple[str, ...]:
        """Return the fields shared by the observation group and manager cache."""
        forces = ("force6d", "force_time_s")
        return (*self.geometry_fields, "geometry_time_s", *forces) if self.deform_enabled else forces


def get_tactile_config_path(value: str | Path | None = None) -> Path:
    """Return the supplied JSON path or the package's tactile_config.json.

    Called during setup by load_tactile_config(), demo.main() and experiment_runner.main().
    """
    return Path(value).expanduser().resolve() if value else Path(__file__).resolve().with_name("tactile_config.json")


def load_tactile_config(path: str | Path | None = None) -> TactileCfg:
    """Load tactile parameters, expand calibration paths relative to the JSON and order fingertips.

    Called during setup by D01Environment.build(), tactile_thumb_press.main() and experiment_runner.main().
    """
    path = get_tactile_config_path(path)
    values = json.loads(path.read_text())
    step = values["resolution_step"]
    assert (
        type(step) is int and step > 0 and 240 % step == 0
    ), "resolution_step must be a positive integer divisor of 240"
    values["calibration_directory"] = str((path.parent / Path(values["calibration_directory"]).expanduser()).resolve())
    assert set(values["sites"]) <= set(FINGERTIPS), "Unknown tactile fingertip name"
    values["sites"] = {name: values["sites"][name] for name in FINGERTIPS if name in values["sites"]}
    return TactileCfg(**values)


def make_tactile_pad_shape_pattern(site: dict) -> str:
    """Match only elastomer collision fragments beneath the configured DP body.

    Used during initialization by make_tactile_contact_scene_cfg(), configure_tactile_contact_materials()
    and TaxelSurface.__init__(); evaluated per fingertip, not per simulation step.
    """
    return rf"{{ENV_REGEX_NS}}/Robot/.*/{site['parent_body']}/PreciseCollisions/.*elastomer.*"


def make_tactile_contact_scene_cfg(tactile_cfg):
    """Configure one contact sensor per fingertip with target filtering and friction forces.

    Called once per tactile-enabled D01Embodiment.__init__(), before scene creation.
    """
    from isaaclab.sensors import ContactSensorCfg

    from isaaclab_arena.utils.configclass import make_configclass

    fields = []
    for name, site in tactile_cfg.sites.items():
        tactile_contact_sensor_cfg = ContactSensorCfg(
            prim_path=f"{{ENV_REGEX_NS}}/Robot/.*/{site['parent_body']}",
            sensor_shape_prim_expr=[make_tactile_pad_shape_pattern(site)],
            filter_shape_prim_expr=[tactile_cfg.target_shape_expr],
            track_friction_forces=True,
            update_period=0.0,
        )
        fields.append((f"tactile_{name}", ContactSensorCfg, tactile_contact_sensor_cfg))
    return make_configclass("D01TactileContacts", fields)()


def make_tactile_event_cfg():
    """Return the tactile reset event configuration to append after robot reset events.

    Called once per tactile-enabled D01Embodiment.__init__(); the configured callback runs on each reset.
    """
    from isaaclab.managers import EventTermCfg

    from isaaclab_arena.utils.configclass import make_configclass
    from sharpa_d01.tactile.manager import reset_tactile

    tactile_reset_term = EventTermCfg(func=reset_tactile, mode="reset")
    return make_configclass("D01TactileEvents", [("reset_tactile", EventTermCfg, tactile_reset_term)])()


def make_tactile_observation_cfg(tactile_cfg):
    """Build unflattened image, depth, mask, force and independent timestamp terms.

    Called once per environment.configure_simulation() with tactile enabled;
    the configured terms run during observation evaluation.
    """
    from isaaclab.managers import ObservationGroupCfg, ObservationTermCfg

    from isaaclab_arena.utils.configclass import make_configclass
    from sharpa_d01.tactile.observations import tactile_observation

    fields = []
    for name in tactile_cfg.observation_fields:
        fields.append((
            name,
            ObservationTermCfg,
            ObservationTermCfg(func=tactile_observation, params={"name": name, "tactile_cfg": tactile_cfg}),
        ))
    group = make_configclass("D01TactileObservations", fields, bases=(ObservationGroupCfg,))()
    group.concatenate_terms = False
    group.enable_corruption = False
    return group


def make_tactile_solver_class(tactile_cfg: TactileCfg) -> type:
    """Return the D01 tactile solver class with contact materials configured before MJWarp.

    Called once per environment.configure_simulation() with tactile enabled;
    returns a class without building a solver.
    """
    from sharpa_d01.backends.newton import NewtonD01MJWarpSolver
    from sharpa_d01.tactile.contact import configure_tactile_contact_materials

    class NewtonD01TactileMJWarpSolver(NewtonD01MJWarpSolver):
        """Run D01 Newton physics with the configured tactile contact materials."""

        def build(self, model, mode, env_template):
            """Apply contact materials to the Newton model before building the MJWarp solver."""
            if tactile_cfg.full_collision_hulls:
                _use_full_collision_hulls(model)
            elif tactile_cfg.full_target_collision_hulls:
                target_pattern = re.compile(
                    tactile_cfg.target_shape_expr.replace("{ENV_REGEX_NS}", r"/World/envs/env_\d+")
                )
                _use_full_collision_hulls(model, target_pattern)
            configure_tactile_contact_materials(model, tactile_cfg)
            return super().build(model, mode, env_template)

    return NewtonD01TactileMJWarpSolver


def _use_full_collision_hulls(model, target_pattern=None):
    """Remove the vertex cap on matching convex meshes before MJWarp compiles them."""
    from newton import GeoType

    copies = {}
    for shape, kind in enumerate(model.shape_type.numpy()):
        if kind != GeoType.CONVEX_MESH:
            continue
        if target_pattern is not None and not target_pattern.fullmatch(model.shape_label[shape]):
            continue
        source = model.shape_source[shape]
        key = id(source)
        if key not in copies:
            mesh = source.copy()
            mesh.maxhullvert = -1
            copies[key] = mesh
        model.shape_source[shape] = copies[key]
