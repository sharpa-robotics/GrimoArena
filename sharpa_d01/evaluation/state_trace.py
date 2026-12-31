# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Per-step object states of D01 scene tasks, and an environment stand-in that replays them for offline judging.

``StateTraceRecorder`` keeps, for each active episode, the state the task's stages see after every control step:
root poses and velocities of the rigid objects and non-robot articulations, the articulations' joint positions and
body poses, the contact-material counters, and the static scene extras' poses at the episode's first step.
``TraceEnv`` serves such traces through the accessors the success predicates read, so the same Arena progress
tracker can judge them again with changed stages.
"""

from __future__ import annotations

import numpy as np
import torch

from isaaclab.managers import RecorderTerm, RecorderTermCfg
from isaaclab.utils import configclass

ROBOT = "robot"


class StateTraceRecorder(RecorderTerm):
    """Buffer each active episode's object states after every control step; records nothing in the dataset.

    Arena updates task progress before post-step recorders run, so row ``i`` holds the state the stages judged at
    episode step ``i + 1``. A finished episode's trace stays available through ``take`` until the environment
    finishes another episode.
    """

    def __init__(self, cfg: StateTraceRecorderCfg, env):
        super().__init__(cfg, env)
        scene = env.scene
        self.articulations = sorted(name for name in scene.articulations.keys() if name != ROBOT)
        self.objects = sorted(scene.rigid_objects.keys()) + self.articulations
        self.static_names: list[str] | None = None
        """Scene extras with a readable pose, found on the first recorded step."""
        self._rows: list[list[dict]] = [[] for _ in range(env.num_envs)]
        self._static_poses_by_env: list[np.ndarray | None] = [None] * env.num_envs
        self._finished: dict[int, dict] = {}
        env.d01_state_trace = self

    def record_post_step(self):
        env = self._env
        world = env.arena_world
        active = env.active_episode_mask.cpu().numpy()
        if not active.any():
            return None, None
        row = {
            "step_index": env.episode_length_buf,
            "poses": torch.stack([world.get_pose_w(name) for name in self.objects], dim=1),
            "lin_vel": torch.stack([world.get_root_linear_velocity_w(name) for name in self.objects], dim=1),
            "ang_vel": torch.stack(
                [world.get_root_angular_velocity_w(name) for name in self.objects],
                dim=1,
            ),
        }
        for name in self.articulations:
            data = env.scene.articulations[name].data
            row[f"joint_pos__{name}"] = data.joint_pos.torch
            row[f"body_poses__{name}"] = data.body_link_pose_w.torch
        materials = getattr(env, "d01_contact_materials", None)
        if materials is not None:
            row["material_remaining"] = materials.remaining
        row = {key: value.detach().cpu().numpy() for key, value in row.items()}
        if self.static_names is None:
            self.static_names = []
            for name in sorted(env.scene.extras.keys()):
                try:
                    world.get_pose_w(name)
                except Exception:  # noqa: BLE001 - extras without a pose (e.g. lights) are skipped
                    continue
                self.static_names.append(name)
        need_static_poses = [env_id for env_id in np.flatnonzero(active) if self._static_poses_by_env[env_id] is None]
        if need_static_poses and self.static_names:
            static_poses = torch.stack([world.get_pose_w(name) for name in self.static_names], dim=1).cpu().numpy()
        for env_id in np.flatnonzero(active):
            self._rows[env_id].append({key: value[env_id].copy() for key, value in row.items()})
            if self._static_poses_by_env[env_id] is None:
                self._static_poses_by_env[env_id] = (
                    static_poses[env_id] if self.static_names else np.zeros((0, 7), np.float32)
                )
        return None, None

    def record_pre_reset(self, env_ids):
        for env_id in range(self._env.num_envs) if env_ids is None else [int(i) for i in env_ids]:
            if self._rows[env_id]:
                self._finished[env_id] = self._stack(env_id)
            self._rows[env_id] = []
            self._static_poses_by_env[env_id] = None
        return None, None

    def take(self, env_id: int) -> dict | None:
        """Return and forget the environment's last finished trace, else its running one; None when empty.

        Returns:
            Arrays keyed as in ``TraceEnv``'s input, with one row per recorded step.
        """
        trace = self._finished.pop(env_id, None)
        if trace is None and self._rows[env_id]:
            trace = self._stack(env_id)
        return trace

    def _stack(self, env_id: int) -> dict:
        import warp as wp

        rows = self._rows[env_id]
        trace = {key: np.stack([row[key] for row in rows]) for key in rows[0]}
        trace["step_index"] = trace["step_index"].astype(np.int64)
        trace["objects"] = np.array(self.objects)
        trace["static_names"] = np.array(self.static_names)
        trace["static_poses"] = self._static_poses_by_env[env_id]
        trace["step_dt"] = np.float64(self._env.step_dt)
        for name in self.articulations:
            data = self._env.scene.articulations[name].data
            trace[f"joint_names__{name}"] = np.array(data.joint_names)
            trace[f"joint_limits__{name}"] = wp.to_torch(data.joint_pos_limits)[env_id].cpu().numpy()
            trace[f"body_names__{name}"] = np.array(data.body_names)
        materials = getattr(self._env, "d01_contact_materials", None)
        if materials is not None:
            trace["materials"] = np.array(materials.names)
        return trace


@configclass
class StateTraceRecorderCfg(RecorderTermCfg):
    class_type: type[RecorderTerm] = StateTraceRecorder


class _TorchView:
    """Holds a tensor under ``.torch``, like Isaac Lab's warp-backed data fields."""

    def __init__(self, value: torch.Tensor):
        self.torch = value


class _TraceArticulation:
    def __init__(self, joint_names: list[str], limits: torch.Tensor, body_names: list[str]):
        import warp as wp

        self.joint_names = joint_names
        self.num_joints = len(joint_names)
        self.body_names = body_names
        self.data = type("TraceArticulationData", (), {})()
        self.data.joint_names = joint_names
        self.data.body_names = body_names
        self.data.joint_pos = _TorchView(torch.zeros(0))
        self.data.body_link_pose_w = _TorchView(torch.zeros(0))
        wp.init()
        self.data.joint_pos_limits = wp.from_torch(limits.contiguous())

    def find_joints(self, names, joint_subset=None, preserve_order=False):
        names = [names] if isinstance(names, str) else list(names)
        if not preserve_order:
            names = [name for name in self.joint_names if name in names]
        ids = [self.joint_names.index(name) for name in names]
        return ids, names


class TraceEnv:
    """Serve recorded traces of parallel episodes, one environment per trace, through the predicates' accessors.

    Call ``set_row(i)`` before judging step ``i + 1``; a trace shorter than ``i + 1`` rows repeats its last row.

    Args:
        traces: Traces from ``StateTraceRecorder.take`` of episodes in the same scene.
    """

    def __init__(self, traces: list[dict]):
        first = traces[0]
        for trace in traces[1:]:
            assert list(trace["objects"]) == list(first["objects"]), "Traces must share one scene"
        self.num_envs = len(traces)
        self.device = "cpu"
        self.unwrapped = self
        self.step_dt = float(first["step_dt"])
        self.lengths = np.array([len(trace["step_index"]) for trace in traces])
        self._traces = traces
        self._objects = {name: i for i, name in enumerate(first["objects"])}
        self._static_index = {name: i for i, name in enumerate(first["static_names"])}
        self._static_poses = torch.from_numpy(np.stack([trace["static_poses"] for trace in traces])).float()
        names = [key[len("joint_names__") :] for key in first if key.startswith("joint_names__")]
        self.articulations = {}
        for name in names:
            limits = torch.from_numpy(np.stack([trace[f"joint_limits__{name}"] for trace in traces])).float()
            joints = [str(joint) for joint in first[f"joint_names__{name}"]]
            bodies = [str(body) for body in first[f"body_names__{name}"]]
            self.articulations[name] = _TraceArticulation(joints, limits, bodies)
        self.rigid_objects = {name: None for name in self._objects if name not in self.articulations}
        self.scene = self
        self.arena_world = self
        if "materials" in first:
            self.d01_contact_materials = type("TraceMaterials", (), {})()
            self.d01_contact_materials.names = tuple(str(name) for name in first["materials"])
        self._row = {}
        self.set_row(0)

    def keys(self) -> list[str]:
        return list(self._objects) + list(self._static_index)

    def __getitem__(self, name: str):
        return self.articulations[name]

    def set_row(self, index: int) -> torch.Tensor:
        """Load row ``index`` of every trace (the last row of shorter ones); returns their step indices."""
        rows = np.minimum(index, self.lengths - 1)
        for key in ("poses", "lin_vel", "ang_vel", "step_index", "material_remaining"):
            if key in self._traces[0]:
                self._row[key] = torch.from_numpy(np.stack([t[key][r] for t, r in zip(self._traces, rows)]))
        for name, articulation in self.articulations.items():
            joint = np.stack([t[f"joint_pos__{name}"][r] for t, r in zip(self._traces, rows)])
            body = np.stack([t[f"body_poses__{name}"][r] for t, r in zip(self._traces, rows)])
            articulation.data.joint_pos.torch = torch.from_numpy(joint).float()
            articulation.data.body_link_pose_w.torch = torch.from_numpy(body).float()
        if "material_remaining" in self._row:
            self.d01_contact_materials.remaining = self._row["material_remaining"]
        return self._row["step_index"]

    def get_pose_w(self, name: str) -> torch.Tensor:
        if name in self._objects:
            return self._row["poses"][:, self._objects[name]].float()
        assert name in self._static_index, f"The trace has no pose of {name!r}"
        return self._static_poses[:, self._static_index[name]]

    def get_root_linear_velocity_w(self, name: str) -> torch.Tensor:
        return self._row["lin_vel"][:, self._objects[name]].float()

    def get_root_angular_velocity_w(self, name: str) -> torch.Tensor:
        return self._row["ang_vel"][:, self._objects[name]].float()

    def get_body_pose_w(self, name: str, body: str) -> torch.Tensor:
        data = self.articulations[name].data
        return data.body_link_pose_w.torch[:, data.body_names.index(body)]
