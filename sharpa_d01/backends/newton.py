# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""D01 convex collider import and MuJoCo-Warp mesh compilation."""

import itertools
import numpy as np
from scipy.spatial import ConvexHull, QhullError

from newton.solvers import SolverMuJoCo

from isaaclab_arena.environments.isaaclab_arena_manager_based_env_cfg import NewtonArenaMJWarpSolver


def _apply_newton_contact_exclusions(solver):
    """Apply Newton's shape-pair exclusions to MuJoCo-Warp's automatic contact candidates."""
    import warp as wp
    from mujoco_warp import GeomType

    mjw = solver.mjw_model
    geom_pairs = mjw.nxn_geom_pair.numpy()
    pair_ids = mjw.nxn_pairid.numpy().copy()
    # MJWarp shares one collision topology across replicas of the first world.
    shape_pairs = solver.mjc_geom_to_newton_shape[0].numpy()[geom_pairs]
    # Column 0 is -1 for automatic contacts, -2 for disabled contacts, or an
    # explicitly authored MuJoCo pair ID. Column 1 independently requests a sensor query.
    automatic = np.flatnonzero((pair_ids[:, 0] == -1) & (shape_pairs >= 0).all(axis=1))
    excluded = automatic[solver.model.shape_collision_filter_mask(shape_pairs[automatic])]
    if not excluded.size:
        return
    pair_ids[excluded, 0] = -2
    keep = (pair_ids[:, 0] != -2) | (pair_ids[:, 1] >= 0)
    candidates = geom_pairs[keep]

    # SAP consults the full pair-ID table. NXN iterates the compact candidate list.
    mjw.nxn_pairid.assign(pair_ids)
    mjw.nxn_geom_pair_filtered = wp.array(candidates, dtype=wp.vec2i, device=solver.device)
    mjw.nxn_pairid_filtered = wp.array(pair_ids[keep], dtype=wp.vec2i, device=solver.device)

    # Narrowphase dispatch counts candidate types in upper-triangular order.
    type_pairs = np.sort(solver.mj_model.geom_type[candidates], axis=1)
    counts = np.zeros((len(GeomType), len(GeomType)), dtype=np.int64)
    np.add.at(counts, (type_pairs[:, 0], type_pairs[:, 1]), 1)
    mjw.geom_pair_type_count = tuple(counts[np.triu_indices(len(GeomType))].tolist())


class _D01SolverMuJoCo(SolverMuJoCo):
    """Install the D01 collider importer on each source builder before Isaac Lab loads USD."""

    @classmethod
    def register_custom_attributes(cls, builder):
        from newton import GeoType, ShapeFlags
        from pxr import Usd, UsdPhysics

        super().register_custom_attributes(builder)
        add_usd = builder.add_usd

        def add_usd_with_authored_convex_colliders(source, **options):
            options["skip_mesh_approximation"] = True
            imported = add_usd(source, **options)
            stage = source if isinstance(source, Usd.Stage) else Usd.Stage.Open(str(source))
            for path, shape in imported["path_shape_map"].items():
                # Materials authored for a softer default must not be softer than the configured contacts.
                stiffness = max(builder.shape_material_ke[shape], builder.default_shape_cfg.ke)
                builder.shape_material_ke[shape] = stiffness
                if builder.shape_type[shape] != GeoType.MESH:
                    continue
                if not builder.shape_flags[shape] & ShapeFlags.COLLIDE_SHAPES:
                    continue
                prim = stage.GetPrimAtPath(path)
                assert prim.IsValid(), f"Imported collider is missing from USD: {path}"
                if "NewtonSDFCollisionAPI" in prim.GetAppliedSchemas():
                    continue
                if UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get() != "convexHull":
                    continue
                # Honor the authored convex declaration without rebuilding the mesh.
                # Keep every source vertex and triangle instead of reducing the hull
                # to mesh.maxhullvert (64 vertices by default).
                builder.shape_type[shape] = GeoType.CONVEX_MESH
            return imported

        builder.add_usd = add_usd_with_authored_convex_colliders


class NewtonD01MJWarpSolver(NewtonArenaMJWarpSolver):
    solver_class = _D01SolverMuJoCo

    def build(self, model, mode, env_template):
        import warp as wp
        from mujoco import mjtSolver
        from newton import GeoType, Mesh

        types = model.shape_type.numpy()
        scales = model.shape_scale.numpy()
        originals = list(model.shape_source)
        replacements = {}
        repairs = []
        for i, source in enumerate(originals):
            if source is None or types[i] not in (GeoType.MESH, GeoType.CONVEX_MESH):
                continue
            key = (id(source), tuple(scales[i]))
            if key in replacements:
                model.shape_source[i] = replacements[key]
                continue
            vertices = source.vertices.astype(np.float64) * scales[i]
            # Signed mesh volume can cancel on imperfect meshes; use the actual convex hull.
            try:
                volume = ConvexHull(vertices).volume
            except QhullError:
                volume = 0.0
            replacement = source
            if volume < 1e-12:
                center = (vertices.max(axis=0) + vertices.min(axis=0)) * 0.5
                half = np.maximum(np.ptp(vertices, axis=0) * 0.5, 0.0001)
                corners = center + np.array(list(itertools.product((-1, 1), repeat=3))) * half
                corners /= scales[i]
                hull = ConvexHull(corners)
                replacement = Mesh(corners, hull.simplices.flatten(), compute_inertia=False)
                repairs.append(
                    {"shape": model.shape_label[i], "volume_m3": float(volume), "export_minimum_half_extent_m": 0.0001}
                )
            replacements[key] = replacement
            model.shape_source[i] = replacement
        self.export_repairs = repairs
        self.shape_count = model.shape_count
        print(f"D01_MJCF_EXPORT tiny_mesh_repairs={len(repairs)} shapes={model.shape_count}", flush=True)
        try:
            solver = super().build(model, mode, env_template)
        finally:
            model.shape_source[:] = originals

        if self.cfg.use_mujoco_contacts and not solver.use_mujoco_cpu:
            _apply_newton_contact_exclusions(solver)
        if solver.use_mujoco_cpu or not model.device.is_cuda or mode != wp.DeterministicMode.NOT_GUARANTEED:
            return solver
        mjw_model = solver.mjw_model
        if solver.mjw_data.nworld == 1 and mjw_model.is_sparse and mjw_model.opt.solver == mjtSolver.mjSOL_NEWTON:
            # For one D01 world each of these blocks works on the full robot's constraint system.
            block_dim = mjw_model.block_dim
            block_dim.linesearch_iterative = 128
            block_dim.update_gradient_cholesky_blocked = 128
        return solver
