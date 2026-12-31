# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Sample reset poses and check placement against the scene's collision geometry."""

import hashlib
import numpy as np
import torch
from collections import Counter
from dataclasses import field
from scipy.spatial.transform import Rotation

from isaaclab.managers import EventTermCfg
from isaaclab.utils import configclass

from isaaclab_arena.variations.choice_sampler import ChoiceSampler
from isaaclab_arena.variations.sampler_base import SamplerBase, SamplerBaseCfg
from isaaclab_arena.variations.uniform_sampler import UniformSampler
from isaaclab_arena.variations.variation_base import RunTimeVariationBase, VariationBaseCfg

MAX_PLACEMENT_ATTEMPTS = 200
OBJECT_GAP_M = 0.01
"""Minimum XY clearance between two randomized objects."""
DROP_M = 0.003
"""Objects are released this far above their nominal height so they settle onto, not into, their support."""
SUPPORT_TOL_M = 0.03
"""Height difference between an object's bottom and a box top that still counts as resting on it."""
Z_OVERLAP_M = 0.005
"""Height overlap below which two footprints count as stacked (resting contact), not colliding."""


def _z_overlap(a, b):
    return min(a[1], b[1]) - max(a[0], b[0]) > Z_OVERLAP_M


def _supports(box, center):
    """Whether a fixed box's counter-clockwise XY rectangle holds a footprint centre."""
    edges = np.roll(box[0], -1, axis=0) - box[0]
    to_center = center - box[0]
    return bool(np.all(edges[:, 0] * to_center[:, 1] - edges[:, 1] * to_center[:, 0] >= 0.0))


def _hull_2d(points):
    """Counter-clockwise convex hull of XY points (monotone chain)."""
    pts = sorted(set(map(tuple, np.round(points, 6))))
    if len(pts) <= 2:
        return np.asarray(pts)

    def half(seq):
        out = []
        for p in seq:
            while (
                len(out) >= 2
                and (out[-1][0] - out[-2][0]) * (p[1] - out[-2][1]) - (out[-1][1] - out[-2][1]) * (p[0] - out[-2][0])
                <= 0
            ):
                out.pop()
            out.append(p)
        return out[:-1]

    return np.asarray(half(pts) + half(pts[::-1]))


def _separation(a, b):
    """Largest gap between two convex XY polygons along their edge normals; negative when they overlap."""
    best = -np.inf
    for poly in (a, b):
        edges = np.roll(poly, -1, axis=0) - poly
        for nx, ny in np.stack((edges[:, 1], -edges[:, 0]), axis=1):
            norm = np.hypot(nx, ny)
            if norm < 1e-12:
                continue
            axis = np.array((nx, ny)) / norm
            pa, pb = a @ axis, b @ axis
            best = max(best, pb.min() - pa.max(), pa.min() - pb.max())
    return best


def _shapes_hit(a, b, gap):
    """Footprints are (XY convex polygon, z range); they collide when heights overlap and the XY gap is below gap."""
    return _z_overlap(a[1], b[1]) and _separation(a[0], b[0]) < gap


class RootPoseSampler(SamplerBase):
    """Draw final E-frame poses with independent streams for each target and environment.

    Offsets are relative to each target's nominal pose, along the axes of the heading frame H: E turned about z
    to the robot's nominal heading, so x points ahead of the robot and y to its left.
    """

    def __init__(self, poses, rules, seed, pose_groups=None, robot_heading_rad=0.0, seed_per_env=False, env_offset=0):
        super().__init__()
        self.poses = poses
        self.rules = rules
        self.seed = seed
        self.env_offset = env_offset
        self.seed_per_env = seed_per_env
        """Whether environment i draws from the streams of environment 0 under seed + i."""
        self.pose_groups = pose_groups or {}
        self.q_E_H = Rotation.from_euler("z", robot_heading_rad)
        """Rotation of the heading frame H in E."""
        self.randomize = True
        """Whether sample() draws; otherwise it returns the in-range placement closest to the scene's poses."""
        self._streams = {}
        self._draw_indices = Counter()
        self._env_stream_seeds = {}
        self.drop_m = 0.0
        self.kinematic_names = set()
        self.group_targets = set()
        for choices in self.pose_groups.values():
            for offsets in choices.values():
                self.group_targets.update(offsets)
        self._choice_sampler = ChoiceSampler()
        self._uniform_samplers = {}
        for name, rule in self.rules.items():
            bounds = [rule.offset_x_m, rule.offset_y_m]
            if rule.uniform_orientation:
                # ZYZ angles: uniform azimuth, uniform cosine of inclination, uniform spin.
                bounds.extend([(-180.0, 180.0), (-1.0, 1.0), (-180.0, 180.0)])
            else:
                bounds.append(rule.yaw_offset_deg)
            # A follower without its own range shares the leader transform and takes no draw.
            if rule.enabled and (rule.follow is None or any(v != (0.0, 0.0) for v in bounds)):
                self._uniform_samplers[name] = UniformSampler([v[0] for v in bounds], [v[1] for v in bounds])

    def set_generator(self, generator):
        super().set_generator(generator)
        self._streams.clear()
        self._draw_indices.clear()
        self._env_stream_seeds.clear()

    def seed_environment(self, env_id, seed):
        """Restart the named placement streams of one environment from an explicit episode seed."""
        self._restart_streams(env_id + self.env_offset, (seed, 0))

    def _stream_seed_inputs(self, world_id):
        if world_id in self._env_stream_seeds:
            return self._env_stream_seeds[world_id]
        return (self.seed + world_id, 0) if self.seed_per_env else (self.seed, world_id)

    def _restart_streams(self, world_id, seed_inputs):
        self._env_stream_seeds[world_id] = seed_inputs
        for key in tuple(self._streams):
            if key[1] == world_id:
                del self._streams[key]
                del self._draw_indices[key]

    def save_state(self, env_id):
        """Copy this environment's placement streams and draw counts without sampling."""
        world = env_id + self.env_offset
        streams = {
            name: (generator.get_state(), self._draw_indices[name, world])
            for (name, stream_world), generator in self._streams.items()
            if stream_world == world
        }
        return self._stream_seed_inputs(world), streams

    def load_state(self, env_id, state):
        """Restore only this environment's placement streams, including streams not drawn yet."""
        world = env_id + self.env_offset
        seed_inputs, saved = state
        if not isinstance(seed_inputs, tuple) or len(seed_inputs) != 2 or any(type(n) is not int for n in seed_inputs):
            raise ValueError("Invalid placement stream seed")
        streams = {}
        for name, (bits, count) in saved.items():
            if not isinstance(name, str) or type(count) is not int or count < 0:
                raise ValueError("Invalid placement stream or draw count")
            streams[name] = torch.Generator().set_state(bits)
        self._restart_streams(world, seed_inputs)
        for name, generator in streams.items():
            self._streams[name, world] = generator
            self._draw_indices[name, world] = saved[name][1]

    def sample(self, env_ids):
        """Return one named pose mapping per requested environment, or recorded samples."""
        rows = self._get_replay_samples(len(env_ids), env_ids)
        if rows is None:
            rows = [self._sample_environment(int(env_id)) for env_id in env_ids]
        self._notify(rows, env_ids)
        # Older Arena recordings supply the pose mapping directly.
        return [row["poses_xyzw"] if isinstance(row.get("poses_xyzw"), dict) else row for row in rows]

    def _draw_offsets(self, name, env_id):
        sampler = self._uniform_samplers[name]
        if self.randomize:
            value, info = self._draw(name, env_id, sampler)
        else:
            value, info = torch.zeros_like(sampler.low).clamp(sampler.low, sampler.high), {}
        dx, dy, *angles = value.tolist()
        if self.rules[name].uniform_orientation:
            azimuth, cos_inclination, spin = angles
            inclination = np.rad2deg(np.arccos(cos_inclination))
            q_delta_E = Rotation.from_euler("ZYZ", [azimuth, inclination, spin], degrees=True)
            if not self.randomize:
                q_delta_E = Rotation.identity()
            info["rotation_offset_xyzw"] = q_delta_E.as_quat().tolist()
        else:
            yaw = angles[0]
            q_delta_E = Rotation.from_euler("z", yaw, degrees=True)
            info["yaw_offset_deg"] = yaw
        return dx, dy, q_delta_E, dict(info, offset_x_m=dx, offset_y_m=dy)

    def _draw_choice(self, group, env_id):
        choices = self.pose_groups[group]
        if not self.randomize:
            # A choice without offsets keeps the scene's poses.
            return next((name for name in sorted(choices) if not choices[name]), min(choices)), {}
        return self._draw(f"group:{group}", env_id, self._choice_sampler, choices=sorted(choices))

    def _draw(self, stream_name, env_id, sampler, **kwargs):
        env_id += self.env_offset
        key = (stream_name, env_id)
        if key not in self._streams:
            seed, stream_env_id = self._stream_seed_inputs(env_id)
            digest = hashlib.sha256(f"{seed}:{stream_name}:{stream_env_id}".encode()).digest()
            self._streams[key] = torch.Generator().manual_seed(int.from_bytes(digest[:8], "big"))
        generator = self._streams[key]
        sampler.set_generator(generator)
        value = sampler.sample(1, **kwargs)[0]
        info = {"seed": generator.initial_seed(), "draw_index": self._draw_indices[key]}
        self._draw_indices[key] += 1
        return value, info

    def set_footprints(self, footprints, obstacles, drop_m, kinematic_names=()):
        """Enable overlap rejection with oriented bounding boxes, in frame E.

        footprints maps a target to its 8 bounding-box corners in its body frame; obstacles are fixed
        (XY polygon, z range) shapes. A follower may overlap its selected container. Sibling contents
        may touch. Obstacles already intersecting an object's nominal pose (supports, containers)
        are ignored for that object. Dynamic objects can drop onto their support after placement.
        """
        self.footprints = footprints
        self.drop_m = drop_m
        self.kinematic_names = set(kinematic_names)
        nominal = {name: self._footprint_at(name, self.poses[name]) for name in footprints}
        # Supports: fixed boxes whose top meets the object's bottom. Checked only for objects that are not
        # followers and that rest on such a box at their nominal pose (not leaning or held inside a container).
        # The probes are the centre, plus the points halfway to each footprint corner when those are supported
        # at the nominal pose too (a pan handle sticking out keeps only the centre probe).
        self._supports = {}
        for name, (_, (bottom, _)) in nominal.items():
            rule = self.rules.get(name)
            if rule is not None and rule.follow is not None:
                continue
            boxes = [o for o in obstacles if abs(o[1][1] - bottom) < SUPPORT_TOL_M]
            for halfway in (True, False):
                self._supports[name] = (boxes, halfway)
                if self._supported(name, self.poses[name]):
                    break
                del self._supports[name]
        self._obstacles = {
            name: [o for o in obstacles if not _shapes_hit(nominal[name], o, 0.0)] for name in footprints
        }
        names = sorted(footprints)
        self._pairs = [(a, b) for i, a in enumerate(names) for b in names[i + 1 :]]

    def _footprint_at(self, name, pose):
        corners_E = np.asarray(pose[:3]) + Rotation.from_quat(pose[3:]).apply(self.footprints[name])
        return _hull_2d(corners_E[:, :2]), (float(corners_E[:, 2].min()), float(corners_E[:, 2].max()))

    def _footprint_center(self, name, pose):
        return (np.asarray(pose[:3]) + Rotation.from_quat(pose[3:]).apply(self.footprints[name].mean(axis=0)))[:2]

    def _supported(self, name, pose):
        boxes, halfway = self._supports[name]
        center = self._footprint_center(name, pose)
        probes = [center]
        if halfway:
            probes += [(center + corner) / 2 for corner in self._footprint_at(name, pose)[0]]
        return all(any(_supports(o, probe) for o in boxes) for probe in probes)

    def _conflicts(self, poses, placement):
        shapes = {name: self._footprint_at(name, poses.get(name, self.poses[name])) for name in self.footprints}
        leaders = {name: item["follow"] for name, item in placement.items() if "follow" in item}
        hits = []
        for a, b in self._pairs:
            if a not in poses and b not in poses:
                continue
            leader_a, leader_b = leaders.get(a), leaders.get(b)
            if leader_a == b or leader_b == a:
                continue
            # The contents of a shared holder can be packed closer than independent tabletop objects.
            gap = 0.0 if leader_a is not None and leader_a == leader_b else OBJECT_GAP_M
            if _shapes_hit(shapes[a], shapes[b], gap):
                hits.append((a, b))
        for name, shape in shapes.items():
            if name not in poses:
                continue
            if any(_shapes_hit(shape, o, 0.0) for o in self._obstacles[name]):
                hits.append((name, "fixed"))
        for name in self._supports:
            if name in poses and not self._supported(name, poses[name]):
                hits.append((name, "unsupported"))
        return hits

    def _sample_environment(self, env_id):
        if not getattr(self, "footprints", None):
            return self._draw_environment(env_id)
        # Without randomization every attempt gives the same placement.
        for attempt in range(MAX_PLACEMENT_ATTEMPTS if self.randomize else 1):
            row = self._draw_environment(env_id)
            conflicts = self._conflicts(row["poses_xyzw"], row["placement"])
            if not conflicts:
                break
        row["placement_attempts"] = attempt + 1
        if conflicts:
            row["unresolved_conflicts"] = [list(pair) for pair in conflicts]
            self._restore_nominal_placement(row)
            row["nominal_fallback"] = True
        return row

    def _restore_nominal_placement(self, row):
        """Restore authored poses and record the offsets that actually apply after the last attempt."""
        placement = row["placement"]
        keep_robot_pose = "follow" not in placement.get("robot", {})
        for name in row["poses_xyzw"]:
            if name == "robot" and keep_robot_pose:
                continue
            row["poses_xyzw"][name] = list(self.poses[name])
            item = placement.get(name, {})
            if "offset_x_m" in item:
                item.update(offset_x_m=0.0, offset_y_m=0.0)
                if "rotation_offset_xyzw" in item:
                    item["rotation_offset_xyzw"] = [0.0, 0.0, 0.0, 1.0]
                else:
                    item["yaw_offset_deg"] = 0.0
            if "follow" in item:
                item["follow"] = self.rules[name].follow
        for group in row["pose_groups"].values():
            offsets = group["offsets"]
            retained = {}
            if keep_robot_pose and "robot" in offsets:
                retained["robot"] = offsets["robot"]
            if retained != offsets:
                group.update(choice=None, offsets=retained)

    def _draw_environment(self, env_id):
        nominal = dict(self.poses)
        groups = {}
        followers = {}
        for group, choices in self.pose_groups.items():
            choice, info = self._draw_choice(group, env_id)
            offsets = choices[choice]
            groups[group] = dict(info, choice=choice, offsets=offsets)
            for name, offset in offsets.items():
                pose = nominal[name]
                if "follow" in offset:
                    followers[name] = offset["follow"]
                t_E_O = np.asarray(pose[:3]) + self.q_E_H.apply(offset.get("offset_xyz_m", [0, 0, 0]))
                q_delta_H = Rotation.from_euler("xyz", offset.get("rotation_xyz_deg", [0, 0, 0]), degrees=True)
                q_E_O = self.q_E_H * q_delta_H * self.q_E_H.inv() * Rotation.from_quat(pose[3:])
                nominal[name] = [*t_E_O.tolist(), *q_E_O.as_quat().tolist()]
        poses = {name: nominal[name] for name in sorted(self.group_targets)}
        items = {}
        for name in self._uniform_samplers:
            if self.rules[name].follow is not None:
                continue
            dx, dy, q_delta_E, info = self._draw_offsets(name, env_id)
            items[name] = info
            pose = nominal[name]
            q_E_O = q_delta_E * Rotation.from_quat(pose[3:])
            t_E_O = np.asarray(pose[:3]) + self.q_E_H.apply([dx, dy, 0.0])
            poses[name] = [*t_E_O.tolist(), *q_E_O.as_quat().tolist()]
        for name, rule in self.rules.items():
            if not rule.enabled or rule.follow is None:
                continue
            pose = nominal[name]
            leader_nominal = self.poses[rule.follow]
            leader_name = followers.get(name, rule.follow)
            items[name] = {"follow": leader_name}
            if name in self._uniform_samplers:
                dx, dy, q_delta_E, info = self._draw_offsets(name, env_id)
                items[name] = dict(info, follow=leader_name)
                # Offsets inside the leader: x/y along the leader's nominal heading, yaw about E z at the
                # follower origin.
                heading = Rotation.from_quat(leader_nominal[3:]).as_euler("ZYX")[0]
                t_E_O = np.asarray(pose[:3]) + Rotation.from_euler("z", heading).apply([dx, dy, 0.0])
                q_E_O = q_delta_E * Rotation.from_quat(pose[3:])
                pose = [*t_E_O.tolist(), *q_E_O.as_quat().tolist()]
            leader = poses.get(leader_name, self.poses[leader_name])
            q_delta_E = Rotation.from_quat(leader[3:]) * Rotation.from_quat(leader_nominal[3:]).inv()
            t_E_O = np.asarray(leader[:3]) + q_delta_E.apply(np.asarray(pose[:3]) - leader_nominal[:3])
            q_E_O = q_delta_E * Rotation.from_quat(pose[3:])
            poses[name] = [*t_E_O.tolist(), *q_E_O.as_quat().tolist()]
        # A follower shares its holder's drop. Kinematic bodies stay at the sampled height.
        if self.randomize:
            drop_leaders = self._uniform_samplers.keys() - self.kinematic_names - {"robot"}
            for name, item in items.items():
                leader = item.get("follow", name)
                if leader in drop_leaders and name not in self.kinematic_names:
                    height = self.rules[leader].release_height_m
                    poses[name][2] += self.drop_m if height is None else height
        return dict(poses_xyzw=poses, placement=items, pose_groups=groups)


@configclass
class RootPoseSamplerCfg(SamplerBaseCfg):
    poses: dict = field(default_factory=dict)
    rules: dict = field(default_factory=dict)
    seed: int = 42
    pose_groups: dict = field(default_factory=dict)
    robot_heading_rad: float = 0.0
    """Robot's nominal heading about E z, the direction of the x offsets."""
    seed_per_env: bool = False
    """Whether environment i draws from the streams of environment 0 under seed + i."""

    env_offset: int = 0
    """Global environment ID of the first local world."""

    def build(self):
        return RootPoseSampler(
            self.poses,
            self.rules,
            self.seed,
            self.pose_groups,
            self.robot_heading_rad,
            self.seed_per_env,
            self.env_offset,
        )


class DirectPlacementVariation(RunTimeVariationBase):
    """Write sampled poses after ordinary root, velocity and joint reset events."""

    def __init__(self, poses, rules, seed, pose_groups=None, robot_heading_rad=0.0, seed_per_env=False, env_offset=0):
        super().__init__(
            VariationBaseCfg(
                enabled=True,
                sampler_cfg=RootPoseSamplerCfg(
                    poses=poses,
                    rules=rules,
                    seed=seed,
                    pose_groups=pose_groups or {},
                    robot_heading_rad=robot_heading_rad,
                    seed_per_env=seed_per_env,
                    env_offset=env_offset,
                ),
            ),
            "direct_placement",
        )

    def build_event_cfg(self):
        return "d01_direct_placement", EventTermCfg(func=self.reset_poses, mode="reset")

    def reset_poses(self, env, env_ids):
        """Overwrite only enabled root poses in the resetting environments."""
        if env_ids is None:
            env_ids = torch.arange(env.num_envs, device=env.device)
        if not hasattr(self, "_footprints_loaded"):
            self._load_footprints(env)
            self._footprints_loaded = True
        rows = self.sampler.sample(env_ids)
        if not rows:
            return
        for name in rows[0]:
            T_W_O = torch.tensor([row[name] for row in rows], device=env.device, dtype=torch.float32)
            T_W_O[:, :3] += env.scene.env_origins[env_ids]
            env.scene[name].write_root_pose_to_sim(T_W_O, env_ids=env_ids)

    def _articulation_body_moves(self, env, xforms, t_U_W):
        """Return, per articulated scene body path, the USD-stage transform from its authored to its reset pose.

        Doors and drawers may reset to other joint positions than the ones their USD was authored at.
        t_U_W maps simulation world points into the USD stage frame U.
        """
        import isaaclab.sim as sim_utils
        from pxr import Gf, Usd, UsdPhysics

        moves = {}
        external_links = {}
        for name, asset in env.scene.articulations.items():
            if name == "robot":
                continue
            root = sim_utils.find_first_matching_prim(asset.cfg.prim_path)
            poses_W = asset.data.body_link_pose_w.torch[0].detach().cpu().numpy()
            bodies = [prim for prim in Usd.PrimRange(root) if prim.HasAPI(UsdPhysics.RigidBodyAPI)]
            prims = {prim.GetName(): prim for prim in bodies}
            # USD may author joint-connected links as siblings of the root body.
            if set(asset.body_names).difference(prims):
                view = asset.root_view
                for body_name, path in zip(view.link_names, view.link_labels, strict=True):
                    if body_name not in prims:
                        prim = root.GetStage().GetPrimAtPath(path)
                        assert prim and prim.HasAPI(UsdPhysics.RigidBodyAPI), f"Missing articulation link {path}"
                        prims[body_name] = prim
                        external_links.setdefault(name, []).append(prim)
            for body_name, pose_W in zip(asset.body_names, poses_W):
                prim = prims[body_name]
                authored = Gf.Transform(xforms.GetLocalToWorldTransform(prim))
                q = authored.GetRotation().GetQuat()
                q_U_authored = Rotation.from_quat([*q.GetImaginary(), q.GetReal()])
                q_move = Rotation.from_quat(pose_W[3:]) * q_U_authored.inv()
                M = np.eye(4)
                M[:3, :3] = q_move.as_matrix()
                t_U_body = pose_W[:3] + t_U_W
                M[:3, 3] = t_U_body - q_move.apply(np.asarray(authored.GetTranslation()))
                moves[prim.GetPath()] = M
        return moves, external_links

    def _load_footprints(self, env):
        """Read target footprints and fixed collision boxes of environment 0 from collision mesh points."""
        import isaaclab.sim as sim_utils
        from pxr import Gf, Usd, UsdGeom, UsdPhysics

        time = Usd.TimeCode.Default()
        xforms = UsdGeom.XformCache(time)
        cache = UsdGeom.BBoxCache(
            time, [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy, UsdGeom.Tokens.guide]
        )
        # U is the USD stage frame and W the simulation world. Environment 0 sits at t_W_E in W but may sit
        # elsewhere in U: with the Newton preset its prims stay at the stage origin while env_origins[0] is not 0.
        # Stage points are therefore taken relative to the environment prim, and simulation poses are moved into U.
        env_root = sim_utils.find_first_matching_prim(env.scene["robot"].cfg.prim_path).GetParent()
        t_U_E = np.asarray(Gf.Transform(xforms.GetLocalToWorldTransform(env_root)).GetTranslation())
        t_W_E = env.scene.env_origins[0].detach().cpu().numpy()
        body_moves_U, external_links = self._articulation_body_moves(env, xforms, t_U_E - t_W_E)

        def points_U(prim):
            points = authored_points_U(prim)
            for path in reversed(prim.GetPath().GetPrefixes()):
                M = body_moves_U.get(path)
                if M is not None:
                    return points @ M[:3, :3].T + M[:3, 3]
            return points

        def authored_points_U(prim):
            # Authored extents can be stale, so meshes use their points; other gprims fall back to their bound.
            if prim.IsA(UsdGeom.Mesh):
                points = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(time), dtype=float)
                if len(points):
                    M = np.asarray(xforms.GetLocalToWorldTransform(prim))
                    return points @ M[:3, :3] + M[3, :3]
            bound = cache.ComputeWorldBound(prim)
            extent = bound.GetRange()
            if extent.IsEmpty():
                return np.empty((0, 3))
            return np.array([bound.GetMatrix().Transform(extent.GetCorner(i)) for i in range(8)])

        def collision_enabled(prim):
            collider = UsdPhysics.CollisionAPI(prim)
            return bool(collider) and collider.GetCollisionEnabledAttr().Get(time)

        def colliders(root):
            prims = list(Usd.PrimRange(root, Usd.TraverseInstanceProxies()))
            authored = [prim for prim in prims if prim.HasAPI(UsdPhysics.CollisionAPI)]
            if authored:
                return [prim for prim in authored if collision_enabled(prim)]
            return [prim for prim in prims if prim.IsA(UsdGeom.Gprim)]

        moving, footprints = [], {}
        kinematic_names = set()
        scene_names = set(env.scene.keys())
        for name in self.sampler.poses:
            if name not in scene_names:
                continue  # A disabled nominal leader can still supply a reference pose.
            prim = sim_utils.find_first_matching_prim(env.scene[name].cfg.prim_path)
            if prim is None:
                continue
            moving.append(str(prim.GetPath()))
            if name == "robot":
                continue
            body = UsdPhysics.RigidBodyAPI(prim)
            if body and body.GetKinematicEnabledAttr().Get():
                kinematic_names.add(name)
            # Body-frame box of the collision points, using the rigid part of the root's transform.
            T_U_O = Gf.Transform(xforms.GetLocalToWorldTransform(prim))
            q = T_U_O.GetRotation().GetQuat()
            q_U_O = Rotation.from_quat([*q.GetImaginary(), q.GetReal()])
            shapes = colliders(prim)
            for link in external_links.get(name, ()):
                moving.append(str(link.GetPath()))
                shapes.extend(colliders(link))
            if not shapes:
                continue
            points = np.vstack([points_U(shape) for shape in shapes])
            if not len(points):
                continue
            points_O = q_U_O.inv().apply(points - np.asarray(T_U_O.GetTranslation()))
            lo, hi = points_O.min(axis=0), points_O.max(axis=0)
            corners = [[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
            footprints[name] = np.array(corners)
        obstacles = []
        for prim in Usd.PrimRange(env_root, Usd.TraverseInstanceProxies()):
            path = str(prim.GetPath())
            if not collision_enabled(prim) or any(path == m or path.startswith(m + "/") for m in moving):
                continue
            points = points_U(prim)
            if not len(points):
                continue
            # Boxes are aligned with the heading frame, like the offset ranges.
            points_H = self.sampler.q_E_H.inv().apply(points - t_U_E)
            lo, hi = points_H.min(axis=0), points_H.max(axis=0)
            corners_H = np.array([[lo[0], lo[1], 0], [hi[0], lo[1], 0], [hi[0], hi[1], 0], [lo[0], hi[1], 0]])
            obstacles.append((self.sampler.q_E_H.apply(corners_H)[:, :2], (lo[2], hi[2])))
        self.sampler.set_footprints(footprints, obstacles, DROP_M, kinematic_names)


def attach_uniform_placement(scene, embodiment, cfg, env_offset=0):
    """Attach a single recorded variation to the robot, leaving ordinary resets intact."""
    if not cfg.randomization.enabled:
        return
    assert not cfg.relations and not cfg.object_references, "Uniform placement does not evaluate spatial relations"
    assets = dict(scene.assets, robot=embodiment)
    rules = {name: rule for name, rule in cfg.randomization.placement.items() if name in assets}
    groups = cfg.randomization.pose_groups
    if not groups and not any(rule.enabled for rule in rules.values()):
        return
    poses = {}
    targets = set(rules)
    targets.update(rule.follow for rule in rules.values() if rule.follow in assets)
    for choices in groups.values():
        for offsets in choices.values():
            targets.update(offsets)
            targets.update(offset["follow"] for offset in offsets.values() if "follow" in offset)
    for name in targets:
        pose = assets[name].get_initial_pose()
        assert pose is not None, f"Missing nominal pose for {name}"
        poses[name] = [*pose.position_xyz, *pose.rotation_xyzw]
    for rule in rules.values():
        if rule.follow is not None and rule.follow not in poses:
            item = next(item for item in cfg.assets if item.name == rule.follow)
            assert item.t_E_O is not None and item.q_E_O is not None, "Follower requires a nominal leader pose"
            w, x, y, z = item.q_E_O
            poses[rule.follow] = [*item.t_E_O, x, y, z, w]
    robot_heading_rad = float(Rotation.from_quat(embodiment.get_initial_pose().rotation_xyzw).as_euler("ZYX")[0])
    embodiment.add_variation(
        DirectPlacementVariation(
            poses, rules, cfg.randomization.seed, groups, robot_heading_rad, cfg.randomization.seed_per_env, env_offset
        )
    )
