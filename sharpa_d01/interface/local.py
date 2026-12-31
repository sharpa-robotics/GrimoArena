# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Start one D01 simulation and drive it step by step from Python, in the same process."""

from contextlib import ExitStack, contextmanager
from functools import cached_property
from scipy.spatial.transform import Rotation
from types import SimpleNamespace

from sharpa_d01.camera.config import camera_config
from sharpa_d01.config import interactive_physics_solver
from sharpa_d01.runtime import launch_d01

from .kinematics import PART_JOINTS, UsdKinematics
from .messages import RobotAction, RobotState, checked_targets
from .privileged import PrivilegedObservations
from .simulator_interface import D01SimulatorInterface


def _camera_mounts():
    """Return each camera's parent link and optical frame, in the form UsdKinematics reads."""
    mounts = {}
    for group, prefix in (("head", "stereo"), ("wrist", "wrist")):
        config = camera_config(group)
        for side in ("left", "right"):
            mount = config[side]
            mounts[f"{prefix}_{side}"] = SimpleNamespace(
                extrinsics_valid=True,
                base_link=mount["parent_prim_path"].rsplit("/", 1)[1],
                translation=mount["translation_m"],
                rotation_matrix=Rotation.from_quat(mount["quaternion_xyzw"]).as_matrix(),
            )
    return SimpleNamespace(**mounts)


def seed_slot_reset(base, env_id, seed, reset_scope):
    """Temporarily seed one slot's reset events without reseeding other worlds."""
    import torch

    if type(seed) is not int or not 0 <= seed <= 2**63 - 1:
        raise ValueError("Seed must be a nonnegative 63-bit integer")
    device = torch.device(base.device)
    # Seed only this reset. Passing seed to Lab's reset() would reseed unrelated worlds globally.
    devices = [device] if device.type == "cuda" else []
    reset_scope.enter_context(torch.random.fork_rng(devices=devices))
    torch.default_generator.manual_seed(seed)
    if devices:
        torch.cuda.default_generators[device.index or 0].manual_seed(seed)
    events = base.event_manager
    generator = torch.Generator().manual_seed(seed)
    for name in events.active_terms.get("reset", ()):
        cfg = events.get_term_cfg(name)
        if name == "d01_direct_placement":
            cfg.func.__self__.sampler.seed_environment(env_id, seed)
        elif "sampler" in cfg.params:
            # Keep the event's ordinary generator and all its other slots at their current positions.
            sampler = cfg.params["sampler"]
            reset_scope.callback(sampler.set_generator, sampler._generator)
            sampler.set_generator(generator)


class LocalAgent:
    """One local, synchronous Agent. Only step() advances physics and only reset() starts a new trial."""

    def __init__(self, interface):
        self.interface = interface
        self.base = interface.env.unwrapped
        self.step_dt = self.base.step_dt
        self._observations = PrivilegedObservations(self.base)

    @cached_property
    def _kinematics(self):
        return UsdKinematics(_camera_mounts())

    def get_state(self, include_fk=True):
        """Return the last completed motion feedback, with optional chassis-relative forward kinematics."""
        frame = self.interface.get_states()[0]
        parts = {name: getattr(frame.robot, name) for name in PART_JOINTS}
        positions, velocities = {}, {}
        for name, part in parts.items():
            joints = part if name == "torso" else part.joint
            positions[name] = list(joints.position)
            velocities[name] = list(joints.velocity)
        poses = self._kinematics.link_poses(positions) if include_fk else {}
        return RobotState(parts, positions, velocities, {}, {}, poses)

    def send_action(self, action=None, **parts):
        """Submit absolute joint positions in radians and device order; omitted parts keep their targets."""
        if action is not None and parts:
            raise TypeError("Pass either a RobotAction or keyword targets")
        if action is None:
            action = RobotAction(**parts)
        if not isinstance(action, RobotAction):
            raise TypeError("Expected a RobotAction")
        targets = checked_targets(action)
        if any(targets.get("chassis", ())):
            raise ValueError("The local Agent has a stationary chassis")
        self.interface.send_targets(targets)

    def get_images(self, camera_ids=None):
        """Return the latest sampled RGB frames by camera ID, or None for a camera without a sample.

        Args:
            camera_ids: IDs such as head_left; None selects every configured camera.
        """
        return self.interface.get_images(camera_ids=camera_ids)[0]

    def get_tactile(self, sensor_ids=None):
        """Return the latest fingertip samples by sensor ID, or None for a fingertip without a sample.

        Args:
            sensor_ids: IDs such as left_index; None selects every configured fingertip.
        """
        return self.interface.get_tactile(sensor_ids=sensor_ids)[0]

    def query(self, items):
        """Read scene truth without advancing time."""
        frame = self.interface.get_states()[0]
        result = self._observations.read(0, items)
        result.update(sim_time_ns=round(frame.sim_step * self.step_dt * 1e9), epoch=frame.episode_id)
        return result

    @property
    def sim_step(self):
        return self.interface.sim_step

    def step(self, action=None):
        """Optionally submit targets and advance exactly one control interval."""
        if action is not None:
            self.send_action(action)
        self.interface.step()
        return self.get_state(include_fk=False)

    def reset(self, seed=None):
        """Request a normal Arena reset, with an optional seed for this single-world reset."""
        with ExitStack() as scope:
            if seed is not None:
                seed_slot_reset(self.base, 0, seed, scope)
            self.interface.reset()
        return self.get_state(include_fk=False)

    def get_task_progress(self):
        """Return the formal task result or None for a free scene."""
        return self.interface.get_task_progress()


@contextmanager
def open_agent(
    scene_config=None,
    *,
    physics_solver=None,
    device="cuda:0",
    seed=42,
    robot_config=None,
    enable_cameras=False,
    enable_tactile=False,
    start_at_home=True,
):
    """Start one D01 simulation and yield its agent after the first reset.

    Args:
        scene_config: D01 scene JSON path, defaulting to Grimo T01.
        physics_solver: Select mujoco_cpu (default) or mujoco_warp. Explicit robot profiles keep their own solver.
        device: Newton state and sensor device, independent of the MuJoCo solver.
        seed: Randomization seed for this session.
        robot_config: Optional D01 robot JSON path.
        enable_cameras: Sample the head and wrist cameras.
        enable_tactile: Collect tactile observations.
        start_at_home: Start at the Home pose used by the task preview.

    Yields:
        A LocalAgent. Each step advances one control interval, and a scene task is scored as it runs.
    """
    if physics_solver is None and not robot_config:
        physics_solver = interactive_physics_solver(1)
    args = SimpleNamespace(
        scene_config=str(scene_config) if scene_config else "",
        robot_config=str(robot_config) if robot_config else "",
        robot_usd="",
        physics_solver=physics_solver,
        device=device,
        seed=seed,
        randomization_seed=seed,
        start_at_home=start_at_home,
        num_envs=1,
        env_spacing=10.0,
        viz="none",
        window_width=800,
        window_height=600,
        enable_cameras=enable_cameras,
        enable_tactile=enable_tactile,
    )
    with launch_d01(args) as env:
        env.reset()
        yield LocalAgent(D01SimulatorInterface(env, track_task=True))
