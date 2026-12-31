# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Build the configured D01 scene with simple collision shapes and Arena reset events."""

from isaaclab.assets import ArticulationCfg
from isaaclab.utils import configclass
from pxr import Usd, UsdGeom, UsdLux, UsdPhysics

from isaaclab_arena.assets.background import Background
from isaaclab_arena.assets.object import Object
from isaaclab_arena.assets.object_library import DomeLight
from isaaclab_arena.assets.object_reference import ObjectReference
from isaaclab_arena.assets.object_type import ObjectType
from isaaclab_arena.assets.physics_config import UsdPrimSpawnPhysicsCfg
from isaaclab_arena.scene.scene import Scene
from isaaclab_arena.terms.events import reset_articulation_pose_and_joints
from isaaclab_arena.utils.pose import Pose
from scene_builder.config import RIGID_BODY_TYPES, SIMPLE_COLLISIONS, SceneCfg


@configclass
class SceneAssetPhysicsCfg(UsdPrimSpawnPhysicsCfg):
    """Set simple mesh collisions and body properties before cloning and Newton import."""

    approximation: str = "convexHull"
    dynamic: bool = False
    """Enable a root rigid body for physics and pose resets."""
    kinematic: bool = False
    articulated: bool = False
    """Preserve authored articulation roots, bodies and joints."""
    visual_only: bool = False
    """Allow assets without colliders and disable any authored collision shapes."""
    mass_kg: float | None = None
    preserve_lights: bool = False

    def validate_target(self, prim, root):
        """Require editable colliders and at most one root rigid body for dynamic assets."""
        assert prim == root
        assert self.approximation in SIMPLE_COLLISIONS
        if self.articulated:
            assert root.HasAPI(UsdPhysics.ArticulationRootAPI), "Articulation must be authored at the asset root"
        colliders = []
        for child in Usd.PrimRange(root):
            if child.HasAPI(UsdPhysics.ArticulationRootAPI):
                assert self.articulated and child == root, "Use articulation type for an asset with root articulation"
            assert not child.IsInstanceProxy(), "Scene physics requires editable prims"
            if child.HasAPI(UsdPhysics.CollisionAPI):
                colliders.append(child)
            if self.dynamic and child.HasAPI(UsdPhysics.RigidBodyAPI):
                assert child == root, f"Dynamic scene asset must have its rigid body at its root: {root.GetPath()}"
        assert self.visual_only or colliders, f"Scene asset has no authored collision shapes: {root.GetPath()}"

    def apply(self, prim, root):
        """Override only authored colliders, preserving visual geometry and source files."""
        if self.visual_only:
            # Lab's USD spawner authors Xform at the root. Let a referenced particle field
            # (or other visual primitive) retain its source type so the renderer recognizes it.
            root.ClearTypeName()
        for child in Usd.PrimRange(root):
            if child.GetTypeName() == "ParticleField3DGaussianSplat":
                from sharpa_d01.preview.visualization import bind_gaussian_material

                bind_gaussian_material(child)
            if child.HasAPI(UsdLux.LightAPI) and not self.preserve_lights:
                # Scene illumination is owned by the JSON's single global dome light.
                UsdLux.LightAPI(child).CreateIntensityAttr(0.0)
            if child.HasAPI(UsdPhysics.CollisionAPI):
                if self.visual_only:
                    UsdPhysics.CollisionAPI(child).CreateCollisionEnabledAttr(False)
                elif child.IsA(UsdGeom.Mesh):
                    UsdPhysics.MeshCollisionAPI.Apply(child).CreateApproximationAttr(self.approximation)
            if not self.dynamic and not self.articulated and child.HasAPI(UsdPhysics.RigidBodyAPI):
                UsdPhysics.RigidBodyAPI(child).CreateRigidBodyEnabledAttr(False)
        if self.dynamic:
            body = UsdPhysics.RigidBodyAPI.Apply(root)
            body.CreateRigidBodyEnabledAttr(True)
            body.CreateKinematicEnabledAttr(self.kinematic)
            if self.mass_kg is not None:
                UsdPhysics.MassAPI.Apply(root).CreateMassAttr(self.mass_kg)


class SceneObject(Object):
    """Reset scene articulations to their initial root pose and default joint state."""

    def _build_reset_event(self):
        event = super()._build_reset_event()
        if event is not None and self.object_type == ObjectType.ARTICULATION:
            event.func = reset_articulation_pose_and_joints
        return event


def build_scene(cfg: SceneCfg) -> Scene:
    """Create independent assets and automatic rigid-body reset events from scene settings.

    Args:
        cfg: Scene configuration with absolute USD paths.

    Returns:
        An Arena scene whose rigid assets return to their configured poses on reset.
    """
    from scene_builder.usd_overrides import SceneUsdWorkspace, prepare_usd_assets

    workspace = SceneUsdWorkspace()
    paths = prepare_usd_assets(cfg, workspace.name)
    assets = []
    by_name = {}
    parent_stages = {}
    ordered = [a for a in cfg.assets if a.parent_id is None] + [a for a in cfg.assets if a.parent_id is not None]
    for item in ordered:
        if not item.enabled:
            continue
        w, x, y, z = item.q_E_O
        rigid_body = item.type in RIGID_BODY_TYPES
        articulated = item.type == "articulation"
        object_type = ObjectType.BASE
        if rigid_body:
            object_type = ObjectType.RIGID
        elif articulated:
            object_type = ObjectType.ARTICULATION
        if item.replay_visual_only:
            object_type = ObjectType.BASE
        if item.parent_id is not None:
            parent = by_name[item.parent_id]
            if parent.usd_path not in parent_stages:
                parent_stages[parent.usd_path] = Usd.Stage.Open(parent.usd_path)
            asset = ObjectReference(
                parent_asset=parent,
                parent_stage=parent_stages[parent.usd_path],
                name=item.name,
                prim_path=parent.prim_path + "/" + item.prim_path,
                object_type=object_type,
            )
            if articulated and not item.replay_visual_only and item.initial_joint_positions:
                asset.object_cfg.init_state.joint_pos = dict(item.initial_joint_positions)
            assets.append(asset)
            by_name[item.name] = asset
            continue
        if item.type == "background":
            asset = Background(
                name=item.name,
                usd_path=paths[item.name],
                object_min_z=-1.0,
                reset_nested_physics=item.reset_nested_physics,
                initial_pose=Pose(position_xyz=tuple(item.t_E_O), rotation_xyzw=(x, y, z, w)),
                scale=tuple(item.scale),
                spawn_cfg_addon={"visible": item.visible},
            )
            assets.append(asset)
            by_name[item.name] = asset
            continue
        asset_cfg_addon = {}
        if articulated and not item.replay_visual_only:
            # Fixed joints have no DOFs for Isaac Lab's default ".*" patterns to match.
            asset_cfg_addon["init_state"] = ArticulationCfg.InitialStateCfg(
                joint_pos=dict(item.initial_joint_positions), joint_vel={}
            )
        assets.append(
            SceneObject(
                name=item.name,
                usd_path=paths[item.name],
                object_type=object_type,
                scale=tuple(item.scale),
                initial_pose=Pose(position_xyz=tuple(item.t_E_O), rotation_xyzw=(x, y, z, w)),
                asset_cfg_addon=asset_cfg_addon,
                spawn_cfg_addon={
                    "visible": item.visible,
                    "make_uninstanceable": True,
                    "prim_physics": {
                        ".": SceneAssetPhysicsCfg(
                            approximation=item.collision_approximation,
                            dynamic=rigid_body and not item.replay_visual_only,
                            kinematic=item.type == "kinematic",
                            articulated=articulated and not item.replay_visual_only,
                            visual_only=item.type == "visual" or item.replay_visual_only,
                            mass_kg=None if item.replay_visual_only else item.mass_kg,
                            preserve_lights=item.preserve_lights,
                        )
                    },
                },
            )
        )
        by_name[item.name] = assets[-1]
    if cfg.light.enabled:
        light = DomeLight()
        light.set_intensity(float(cfg.light.intensity))
        light.set_color(tuple(map(float, cfg.light.color)))
        assets.append(light)
    scene = Scene(assets=assets)
    scene.usd_workspace = workspace
    return scene
