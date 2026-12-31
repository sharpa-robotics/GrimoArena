# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Author disposable USD layers before physics and rendering import scene objects."""

from pathlib import Path
from tempfile import TemporaryDirectory

from pxr import Gf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdSkel

from scene_builder.config import RIGID_BODY_TYPES


class SceneUsdWorkspace:
    """Share temporary layer ownership across copied environment configurations."""

    def __init__(self):
        self.directory = TemporaryDirectory(prefix="d01-scene-")

    @property
    def name(self):
        return self.directory.name

    def __deepcopy__(self, memo):
        return self


def pose_matrix(t_E_O, q_E_O):
    """Return the USD row-vector representation of T_E_O."""
    w, x, y, z = q_E_O
    return Gf.Matrix4d().SetRotate(Gf.Quatd(w, x, y, z)).SetTranslateOnly(Gf.Vec3d(*t_E_O))


def matrix_pose(matrix):
    """Return translation and wxyz quaternion from a USD transform."""
    t, q, _ = UsdSkel.DecomposeTransform(matrix)
    return list(t), [q.GetReal(), *q.GetImaginary()]


def _bake_joints(prim, positions):
    """Bake joint poses in an isolated identity frame before removing physics."""
    from isaaclab_arena.utils.usd.articulation import (
        articulation_joint_prims,
        compute_posed_prim_world_deltas,
        resolve_joint_pos_patterns,
        resolve_prim_world_delta,
    )

    isolated = Usd.Stage.CreateInMemory()
    asset = UsdGeom.Xform.Define(isolated, "/Asset").GetPrim()
    asset.GetReferences().AddReference(prim.GetStage().GetRootLayer().identifier, prim.GetPath())
    UsdGeom.Xformable(asset).MakeMatrixXform().Set(Gf.Matrix4d(1))
    # World mounts are authored in the original stage frame. Preserve the scene's root pose
    # and apply only the joints between bodies in this isolated asset.
    for joint in list(Usd.PrimRange(asset)):
        if joint.IsA(UsdPhysics.FixedJoint) and not UsdPhysics.Joint(joint).GetBody0Rel().GetTargets():
            joint.SetActive(False)
    joints = articulation_joint_prims(asset)
    values = resolve_joint_pos_patterns(joints, positions)
    deltas = compute_posed_prim_world_deltas(isolated, "/Asset", values)
    cache = UsdGeom.XformCache()
    writes = []
    for path, delta in deltas.items():
        body = isolated.GetPrimAtPath(path)
        if body == asset:
            continue
        parent = body.GetParent()
        M_W_B = cache.GetLocalToWorldTransform(body) * Gf.Matrix4d(delta.tolist())
        M_W_P = cache.GetLocalToWorldTransform(parent)
        parent_delta = resolve_prim_world_delta(str(parent.GetPath()), deltas)
        if parent_delta is not None:
            M_W_P = M_W_P * Gf.Matrix4d(parent_delta.tolist())
        relative = body.GetPath().MakeRelativePath(asset.GetPath())
        writes.append((relative, M_W_B * M_W_P.GetInverse()))
    for relative, matrix in writes:
        body = prim.GetStage().GetPrimAtPath(prim.GetPath().AppendPath(relative))
        UsdGeom.Xformable(body).MakeMatrixXform().Set(matrix)


def _apply_properties(prim, item):
    """Apply an object's visibility, collision and body settings to its own subtree."""
    if (item.replay_visual_only or item.static_scenery) and prim.HasAPI(UsdPhysics.ArticulationRootAPI):
        _bake_joints(prim, item.initial_joint_positions)
    visual_only = item.type == "visual" or item.replay_visual_only
    if UsdGeom.Imageable(prim):
        UsdGeom.Imageable(prim).CreateVisibilityAttr(
            UsdGeom.Tokens.inherited if item.visible else UsdGeom.Tokens.invisible
        )
    children = list(Usd.PrimRange(prim))
    if item.static_scenery and not any(p.HasAPI(UsdPhysics.CollisionAPI) for p in children):
        # Some legacy decorations only have a render mesh. Never add a collider to an empty transform.
        for mesh in children:
            if mesh.IsA(UsdGeom.Mesh) and UsdGeom.Imageable(mesh).ComputeVisibility() != UsdGeom.Tokens.invisible:
                UsdPhysics.CollisionAPI.Apply(mesh).CreateCollisionEnabledAttr(True)
    for child in children:
        if child.HasAPI(UsdLux.LightAPI) and not item.preserve_lights:
            UsdLux.LightAPI(child).CreateIntensityAttr(0.0)
        if visual_only or item.type == "static":
            if child.IsA(UsdPhysics.Joint) or child.GetTypeName() == "NewtonActuator":
                child.SetActive(False)
                continue
            child.RemoveAPI(UsdPhysics.ArticulationRootAPI)
            child.RemoveAPI(UsdPhysics.RigidBodyAPI)
            child.RemoveAPI(UsdPhysics.MassAPI)
        if child.HasAPI(UsdPhysics.CollisionAPI):
            if visual_only:
                UsdPhysics.CollisionAPI(child).CreateCollisionEnabledAttr(False)
                child.RemoveAPI(UsdPhysics.CollisionAPI)
            else:
                if item.static_scenery:
                    UsdPhysics.CollisionAPI(child).CreateCollisionEnabledAttr(True)
                elif not item.collision_enabled:
                    UsdPhysics.CollisionAPI(child).CreateCollisionEnabledAttr(False)
                if child.IsA(UsdGeom.Mesh) and item.type != "background":
                    UsdPhysics.MeshCollisionAPI.Apply(child).CreateApproximationAttr(item.collision_approximation)
        if visual_only:
            for schema in child.GetAppliedSchemas():
                if schema.startswith(("Physics", "Physx")):
                    child.RemoveAPI(schema)
    if item.type in RIGID_BODY_TYPES and not visual_only:
        body = UsdPhysics.RigidBodyAPI.Apply(prim)
        body.CreateRigidBodyEnabledAttr(True)
        if item.type == "kinematic":
            body.CreateKinematicEnabledAttr(True)
        # Rooms remove the mass API from props but keep its values; without the API importers ignore them.
        mass_attr = UsdPhysics.MassAPI(prim).GetMassAttr()
        if mass_attr and (mass_attr.Get() or 0.0) > 0.0:
            UsdPhysics.MassAPI.Apply(prim)
        if item.mass_kg is not None:
            UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(item.mass_kg)


def _reference_layer(path, source):
    stage = Usd.Stage.CreateNew(str(path))
    root = stage.DefinePrim("/Asset")
    root.GetReferences().AddReference(str(source))
    assert root.GetTypeName() or root.GetChildren(), f"USD source has no content: {source}"
    stage.SetDefaultPrim(root)
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    return stage, root


def prepare_usd_assets(cfg, directory):
    """Return USD sources for the physics and rendering scene, freezing omitted poses in cfg.

    Args:
        cfg: Scene declarations; original sources are retained while inherited poses are filled in.
        directory: Workspace kept alive until the environment is closed.

    Returns:
        Runtime source paths by asset name.
    """
    runtime_paths = {}
    for item in cfg.assets:
        if item.parent_id is not None:
            continue
        if not item.enabled:
            if item.visible_in_replay and item.t_E_O is None:
                source = Usd.Stage.Open(item.usd_path)
                item.t_E_O, item.q_E_O = matrix_pose(
                    UsdGeom.Xformable(source.GetDefaultPrim()).GetLocalTransformation()
                )
            continue
        children = [child for child in cfg.assets if child.parent_id == item.name]
        needs_layer = (
            children
            or item.type in ("background", "static")
            or not item.visible
            or not item.collision_enabled
            or item.replay_visual_only
        )
        if not needs_layer:
            if item.t_E_O is None:
                source = Usd.Stage.Open(item.usd_path)
                item.t_E_O, item.q_E_O = matrix_pose(
                    UsdGeom.Xformable(source.GetDefaultPrim()).GetLocalTransformation()
                )
            runtime_paths[item.name] = item.usd_path
            continue
        path = Path(directory) / f"{item.name}.usda"
        stage, root = _reference_layer(path, item.usd_path)
        if item.t_E_O is None:
            item.t_E_O, item.q_E_O = matrix_pose(UsdGeom.Xformable(root).GetLocalTransformation())
        UsdGeom.Xformable(root).MakeMatrixXform().Set(Gf.Matrix4d(1))
        M_E_R = Gf.Matrix4d().SetScale(Gf.Vec3d(*item.scale)) * pose_matrix(item.t_E_O, item.q_E_O)
        # Resolve every declaration, including inactive capture objects, from the complete source.
        # Apply a nested prop after its parent so parent collision overrides cannot disable it.
        for child in sorted(children, key=lambda item: item.static_scenery):
            prim = stage.GetPrimAtPath(root.GetPath().AppendPath(child.prim_path))
            assert prim and prim.IsActive(), f"{child.name}: missing or inactive source prim {child.prim_path}"
            ancestor = prim
            while ancestor != root:
                if ancestor.IsInstance():
                    ancestor.SetInstanceable(False)
                ancestor = ancestor.GetParent()
            prim = stage.GetPrimAtPath(root.GetPath().AppendPath(child.prim_path))
            cache = UsdGeom.XformCache()
            M_R_O = cache.GetLocalToWorldTransform(prim)
            if child.t_E_O is None:
                child.t_E_O, child.q_E_O = matrix_pose(M_R_O * M_E_R)
            _, _, source_scale = UsdSkel.DecomposeTransform(M_R_O * M_E_R)
            scale = Gf.Vec3d(*[a * b for a, b in zip(source_scale, child.scale)])
            M_E_O = Gf.Matrix4d().SetScale(scale) * pose_matrix(child.t_E_O, child.q_E_O)
            M_R_P = cache.GetLocalToWorldTransform(prim.GetParent())
            UsdGeom.Xformable(prim).MakeMatrixXform().Set(M_E_O * M_E_R.GetInverse() * M_R_P.GetInverse())
            _apply_properties(prim, child)
        _apply_properties(root, item)
        # A disabled assembly can also have a separately declared disabled part.
        for child in sorted(children, key=lambda item: item.prim_path.count("/"), reverse=True):
            if not child.enabled:
                stage.GetPrimAtPath(root.GetPath().AppendPath(child.prim_path)).SetActive(False)
        stage.GetRootLayer().Save()
        runtime_paths[item.name] = str(path)
    return runtime_paths
