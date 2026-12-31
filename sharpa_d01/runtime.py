# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Native Newton lifecycle and OVRTX frame validation shared by D01 entry points."""

import os
import sys
from contextlib import contextmanager
from functools import cache


@cache
def load_cuda_compiler_libraries() -> tuple:
    """Load the installed NVRTC libraries matching PyTorch's CUDA major version."""
    import ctypes
    import torch
    from importlib.metadata import distribution

    if torch.version.cuda is None:
        return ()
    major = torch.version.cuda.split(".")[0]
    package = "nvidia-cuda-nvrtc" if int(major) >= 13 else f"nvidia-cuda-nvrtc-cu{major}"
    installed = distribution(package)
    if installed.version.split(".")[0] != major:
        raise RuntimeError(f"{package} {installed.version} does not match PyTorch CUDA {torch.version.cuda}")
    libraries = []
    # PyTorch's preload search checks the legacy CUDA 12 directory first when
    # both wheels are installed. Load the matching compiler and builtins by
    # absolute path, without changing process-wide CUDA search paths.
    for name in (f"libnvrtc-builtins.so.{major}.", f"libnvrtc.so.{major}"):
        matches = [entry for entry in installed.files or () if entry.name.startswith(name)]
        if len(matches) != 1:
            raise RuntimeError(f"Expected one {name} library in {package}; run uv sync --locked")
        libraries.append(ctypes.CDLL(str(installed.locate_file(matches[0]))))
    return tuple(libraries)


def assert_no_kit() -> None:
    """Reject accidental Kit runtime imports in a D01 process."""
    loaded = [name for name in ("omni.kit.app", "isaacsim.simulation_app") if name in sys.modules]
    if loaded:
        raise RuntimeError(f"Kit runtime modules unexpectedly loaded: {loaded}")


@contextmanager
def launch_runtime(device: str = "cuda:0"):
    """Initialize native schemas before importing Arena components."""
    if device.startswith("cuda"):
        load_cuda_compiler_libraries()
    # MuJoCo is physics-only; its EGL context must not interfere with the viewer.
    os.environ["MUJOCO_GL"] = "disable"
    from isaaclab.app import launch_simulation
    from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg

    args = {"device": device, "livestream": 0}
    with launch_simulation(NewtonCfg(solver_cfg=MJWarpSolverCfg()), args):
        from sharpa_d01.registration import register_components

        register_components()
        assert_no_kit()
        try:
            yield
        finally:
            assert_no_kit()


@contextmanager
def launch_d01(args, *, camera_capture=None):
    """Build a registered D01 environment for the demo or benchmark CLI."""
    from sharpa_d01.config import CameraCaptureCfg, RenderCfg

    render = RenderCfg(
        backend=args.viz,
        width=args.window_width,
        height=args.window_height,
        preview=getattr(args, "preview", "full"),
        preview_fps=getattr(args, "preview_fps", 15.0),
    )
    with launch_runtime(args.device):
        from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder
        from isaaclab_arena.environments.arena_env_builder_cfg import ArenaEnvBuilderCfg
        from isaaclab_arena.evaluation.resource_cleanup import close_environment
        from sharpa_d01.environment import D01Environment, D01EnvironmentCfg

        definition = D01Environment().build(
            D01EnvironmentCfg(
                robot_usd=args.robot_usd or "",
                robot_config=args.robot_config or "",
                scene_config=getattr(args, "scene_config", None) or "",
                randomization_seed=getattr(args, "randomization_seed", None),
                terminate_on_task_result=False,
                start_at_home=getattr(args, "start_at_home", False),
                render=render,
                enable_cameras=getattr(args, "enable_cameras", False),
                camera_fps=getattr(args, "camera_fps", 30.0),
                camera_output_device=getattr(args, "camera_output_device", "gpu"),
                camera_capture=(camera_capture if camera_capture is not None else CameraCaptureCfg()),
                control_processing=getattr(args, "control_processing", True),
                control_command_guard=getattr(args, "control_command_guard", False),
                physics_solver=getattr(args, "physics_solver", None),
                control_backend=getattr(args, "control_backend", "cuda"),
                chassis_control=getattr(args, "chassis_control", False),
                enable_tactile=getattr(args, "enable_tactile", False),
                tactile_config=getattr(args, "tactile_config", "") or "",
                no_deform=getattr(args, "no_deform", False),
                aggregate_tactile_forces=getattr(args, "aggregate_tactile_forces", False) and args.num_envs == 1,
                camera_groups=tuple(getattr(args, "camera_groups", ("head", "wrist"))),
                head_camera=getattr(args, "head_camera", {}),
                wrist_camera=getattr(args, "wrist_camera", {}),
            )
        )
        from scene_builder.config import load_scene_config, set_randomization_seed

        scene = load_scene_config(getattr(args, "scene_config", None))
        randomization = set_randomization_seed(scene, getattr(args, "randomization_seed", None)).randomization
        builder = ArenaEnvBuilder(
            definition,
            ArenaEnvBuilderCfg(
                num_envs=args.num_envs,
                env_spacing=args.env_spacing,
                solve_relations=definition.placer_params is not None,
                presets="newton",
                device=args.device,
                seed=randomization.seed if randomization.enabled else args.seed,
            ),
        )
        env = builder.make_registered()
        try:
            yield env
        finally:
            try:
                processor = env.unwrapped.action_manager.get_term("joint_positions").processor
                if processor is not None:
                    processor.close()
            finally:
                try:
                    chassis = getattr(env.unwrapped, "d01_chassis", None)
                    if chassis is not None:
                        chassis.close()
                finally:
                    close_environment(env)


def get_window_visualizer(sim):
    """Require exactly one running local preview window."""
    active = [viz for viz in sim.visualizers if not viz.is_closed and viz.is_running()]
    assert len(active) == 1, "D01 preview failed or was closed; inspect the renderer log"
    return active[0]


def get_ovrtx_visualizer(sim):
    """Require a live OVRTX viewer, detecting the backend's silent fallback."""
    active = [
        viz
        for viz in sim.visualizers
        if viz.cfg.backend.visualizer_type == "newton_rtx" and not viz.is_closed and viz.is_running()
    ]
    if len(active) != 1:
        raise RuntimeError("OVRTX viewer failed or was closed; inspect the renderer log")
    return active[0]


def read_ovrtx_frame(sim):
    """Return a nonuniform uint8 RGB frame, failing if OVRTX did not produce pixels."""
    import numpy as np

    frame = get_ovrtx_visualizer(sim).render_rgb_array()
    if frame is None or frame.ndim != 3 or frame.shape[2] != 3 or frame.size == 0:
        raise RuntimeError("OVRTX did not produce an RGB frame")
    if frame.dtype != np.uint8 or int(frame.max()) == int(frame.min()):
        raise RuntimeError("OVRTX produced an invalid or uniform framebuffer")
    return frame
