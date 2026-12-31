# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Connect D01 asset and robot constraints to Arena's coordinated placement reset."""

import math

from isaaclab_arena.environment_spec.arena_env_graph_conversion_utils import (
    _attach_spatial_relations_to_assets,
    _instantiate_object_reference,
)
from isaaclab_arena.environment_spec.arena_env_graph_types import ObjectReferenceSpec, SpatialRelationSpec
from isaaclab_arena.relations.collision_mode import CollisionMode
from isaaclab_arena.relations.object_placer_params import ObjectPlacerParams
from isaaclab_arena.relations.relation_solver_params import RelationSolverParams
from isaaclab_arena.relations.relations import FaceTo, IsAnchor, On, PositionLimitsBox, RotateAroundSolution
from scene_builder.config import RIGID_BODY_TYPES


def attach_placement(scene, embodiment, cfg, env_offset=0):
    """Bind configured relations and independent XY/yaw offsets, returning native placer parameters."""
    randomization = cfg.randomization
    if randomization.placement_mode == "uniform":
        from scene_builder.uniform_placement import attach_uniform_placement

        attach_uniform_placement(scene, embodiment, cfg, env_offset)
        return None
    assets = dict(scene.assets, robot=embodiment)
    for data in cfg.object_references:
        ref = ObjectReferenceSpec(**data)
        assert ref.id not in assets, f"Duplicate scene reference {ref.id}"
        asset = _instantiate_object_reference(ref, assets[ref.parent_id])
        asset.add_relation(IsAnchor())
        asset.collision_mode = CollisionMode.MESH if asset.get_collision_mesh() is not None else CollisionMode.BBOX
        scene.add_asset(asset)
        assets[ref.id] = asset
    _attach_spatial_relations_to_assets([SpatialRelationSpec(**v) for v in cfg.relations], assets)
    params = ObjectPlacerParams(
        placement_seed=randomization.seed + env_offset,
        min_unique_layouts_per_env=randomization.min_unique_layouts_per_env,
        allow_best_loss_fallbacks=False,
        resolve_on_reset=randomization.enabled and any(value.enabled for value in randomization.placement.values()),
        solver_params=RelationSolverParams(verbose=False, save_position_history=False, clearance_m=0.0),
    )
    for name, variation in randomization.placement.items():
        assert name in assets, f"Unknown placement target: {name}"
        asset = assets[name]
        if not randomization.enabled or not variation.enabled:
            if not asset.is_anchor:
                asset.add_relation(IsAnchor())
            continue
        assert name == "robot" or any(
            a.name == name and a.type in RIGID_BODY_TYPES for a in cfg.assets
        ), "Per-reset placement supports the robot and rigid scene roots; static changes require rebuilding"
        assert not asset.is_anchor, f"Cannot randomize anchor {name}"
        T_E_O = asset.get_initial_pose()
        assert T_E_O is not None, f"Missing nominal pose for {name}"
        x, y, z = T_E_O.position_xyz
        limits = dict(
            x_min=x + variation.offset_x_m[0],
            x_max=x + variation.offset_x_m[1],
            y_min=y + variation.offset_y_m[0],
            y_max=y + variation.offset_y_m[1],
        )
        if name == "robot" or not asset.has_relation(On):
            limits.update(z_min=z, z_max=z)
        asset.add_relation(PositionLimitsBox(**limits))
        if not asset.has_relation(RotateAroundSolution):
            from scipy.spatial.transform import Rotation

            roll, pitch, yaw = Rotation.from_quat(T_E_O.rotation_xyzw).as_euler("xyz")
            asset.add_relation(RotateAroundSolution(roll_rad=float(roll), pitch_rad=float(pitch), yaw_rad=float(yaw)))
        assert not asset.has_relation(FaceTo), f"{name}: choose FaceTo or yaw_offset_deg"
        params.yaw_ranges_rad[asset.name] = tuple(math.radians(v) for v in variation.yaw_offset_deg)
    moving = [
        a
        for a in assets.values()
        if hasattr(a, "get_spatial_relations") and a.get_spatial_relations() and not a.is_anchor
    ]
    if not moving:
        return None
    from isaaclab_arena.relations.warp_mesh_manager import WarpMeshAndSphereCache

    geometry = WarpMeshAndSphereCache(device="cpu")
    # Include actual room collision triangles rather than its enclosing box, which fills its interior.
    for item in cfg.assets:
        if item.enabled and item.type == "static":
            if not any(a.is_anchor for a in assets.values() if hasattr(a, "is_anchor")):
                assets[item.name].add_relation(IsAnchor())
            asset = assets[item.name]
            asset.collision_mode = (
                CollisionMode.MESH if geometry.get_collision_mesh(asset) is not None else CollisionMode.BBOX
            )
            assets[item.name].repair_collision_mesh_non_watertight = False
    for asset in moving:
        asset.clear_pose_reset_event()
    if embodiment in moving:
        embodiment.event_config.reset_robot.params["reset_root"] = False
    return params
