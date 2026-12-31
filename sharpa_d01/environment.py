# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Registered foundation scene for D01 joint-space control."""

from dataclasses import asdict, dataclass, field, replace
from functools import partial

from isaaclab_arena.assets.register import register_environment
from isaaclab_arena.environments.arena_environment_factory import ArenaEnvironmentCfg, ArenaEnvironmentFactory
from scene_builder.config import SceneViewerCfg
from sharpa_d01.config import PHYSICS_SOLVERS, CameraCaptureCfg, PhysicsCfg, RenderCfg, load_robot_config
from sharpa_d01.tactile.config import TactileCfg


@dataclass
class D01EnvironmentCfg(ArenaEnvironmentCfg):
    """External robot asset, control, physics and optional OVRTX viewer settings."""

    robot_usd: str = ""
    """Robot USD path; an empty value uses SHARPA_D01_USD or the robot JSON."""
    robot_config: str = ""
    """Robot JSON path; an empty value uses the package's robot_config.json."""
    render: RenderCfg = field(default_factory=RenderCfg)
    camera_fps: float | None = 30.0
    """Periodic RGB observation frequency. None leaves the cameras available for explicit sampling."""
    camera_output_device: str = "gpu"
    """Deliver RGB batches on gpu or copy each new batch to cpu."""
    camera_capture: CameraCaptureCfg = field(default_factory=CameraCaptureCfg)
    """Per-environment camera selection, resolution and renderer overrides."""
    camera_groups: tuple[str, ...] = ("head", "wrist")
    """Camera pairs to create when cameras are enabled."""
    head_camera: dict = field(default_factory=dict)
    """Optional complete head calibration, including output image_size."""
    wrist_camera: dict = field(default_factory=dict)
    """Optional complete wrist calibration, including output image_size."""
    scene_config: str = ""
    """Scene JSON including optional randomization; empty uses Grimo T01."""
    randomization_seed: int | None = None
    """Seed that replaces the scene JSON's randomization seed; None keeps the JSON's."""
    terminate_on_task_result: bool = True
    """End policy episodes on task success or timeout."""
    record_state_trace: bool = False
    """Keep each episode's per-step object states for offline re-judging (see sharpa_d01.evaluation.state_trace)."""
    control_processing: bool = True
    """Enable the native position-command processor for policy and teleoperation."""
    control_command_guard: bool = False
    """Enable torso/arm catch-up and Hold, and arm position tracking-error protection."""
    start_at_home: bool = False
    """Reset the body, arm and hand joints to the teleoperation Home pose instead of the robot JSON's."""
    physics_solver: str | None = None
    """Override physics.solver from the robot JSON for this run."""
    control_backend: str = "cuda"
    """Device for the joint and chassis SDKs. Native MuJoCo selects cpu."""
    chassis_control: bool = False
    """Enable planar body commands through the shared batched chassis SDK."""
    enable_tactile: bool = False
    """Collect tactile frames and show panels when a GUI is present."""
    aggregate_tactile_forces: bool = False
    """Accumulate contact forces directly for capture without allocating per-object sensor matrices."""
    tactile_config: str = ""
    """Tactile JSON path; an empty value uses the package's tactile_config.json."""
    no_deform: bool = False
    """Disable tactile geometry capture while retaining contact forces."""

    def __post_init__(self):
        if self.physics_solver is not None and self.physics_solver not in PHYSICS_SOLVERS:
            raise ValueError(f"Unknown D01 physics solver: {self.physics_solver}")

    def with_physics_solver(self, physics: PhysicsCfg):
        """Return a run configuration with its effective solver and control backend."""
        solver = self.physics_solver or physics.solver
        backend = "cpu" if solver == "mujoco_cpu" else self.control_backend
        return replace(self, physics_solver=solver, control_backend=backend)


def initialize_tactile(env, env_ids, tactile_cfg):
    """Create the tactile manager and bind existing GUI panels during the startup event.

    Physics, scene sensors and observation shapes are ready before this event runs.
    Episode resets retain this manager and use the separate tactile reset event.
    """
    from sharpa_d01.runtime import load_cuda_compiler_libraries
    from sharpa_d01.tactile.manager import TactileManager

    if str(env.device).startswith("cuda"):
        load_cuda_compiler_libraries()
    assert not hasattr(env, "d01_tactile_manager"), "Tactile manager is already initialized"
    env.d01_tactile_manager = TactileManager(tactile_cfg, env)
    for visualizer in env.sim.visualizers:
        panel = getattr(visualizer, "_tactile_gui_panel", None)
        if panel is not None:
            panel.tactile_manager = env.d01_tactile_manager


def configure_simulation(
    env_cfg,
    *,
    physics: PhysicsCfg,
    physics_solver: str | None = None,
    render: RenderCfg,
    viewer: SceneViewerCfg | None = None,
    camera_fps: float | None = 30.0,
    viewer_focal_length: float | None = None,
    camera_output_device: str = "gpu",
    camera_renderer_cfg=None,
    tactile_cfg: TactileCfg | None = None,
    scene_metadata: dict | None = None,
    usd_workspace=None,
):
    """Apply D01 solver settings and reject any Kit-dependent configuration."""
    from isaaclab.app.sim_launcher import validate_launch
    from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg

    from sharpa_d01.backends.newton import NewtonD01MJWarpSolver

    assert isinstance(env_cfg.sim.physics, NewtonCfg), "D01 requires Newton"
    assert isinstance(env_cfg.sim.physics.solver_cfg, MJWarpSolverCfg), "D01 requires the Newton MuJoCo solver"
    solver = env_cfg.sim.physics.solver_cfg
    if physics_solver is None:
        physics_solver = physics.solver
    if physics_solver not in PHYSICS_SOLVERS:
        raise ValueError(f"Unknown D01 physics solver: {physics_solver}")
    solver.use_mujoco_cpu = physics_solver == "mujoco_cpu"
    if solver.use_mujoco_cpu:
        if env_cfg.scene.num_envs != 1:
            raise ValueError("Native MuJoCo requires one D01 environment. Use --num_envs 1 or GPU physics.")
        env_cfg.sim.physics.use_cuda_graph = False
    env_cfg.d01_physics_solver = physics_solver
    print(
        f"D01_PHYSICS solver={physics_solver} state_device={env_cfg.sim.device}"
        f" cuda_graph={env_cfg.sim.physics.use_cuda_graph}",
        flush=True,
    )
    solver_class = NewtonD01MJWarpSolver
    if render.realtime_preview:
        assert render.backend == "ovrtx" and render.preview == "third_person"
        env_cfg.d01_realtime_preview = True
    if render.preview_quality is not None:
        assert render.backend == "ovrtx" and render.preview == "third_person" and camera_renderer_cfg is None
        env_cfg.d01_preview_quality = render.preview_quality
    scene = (scene_metadata or {}).get("scene", {})
    contact_rules = scene.get("contact_materials", {})

    # Tactile override:
    # 1. select a Newton/MJWarp solver with configured contact compliance;
    # 2. add observations and explicitly create/bind the manager at startup.
    if tactile_cfg is not None:
        from isaaclab.managers import EventTermCfg

        from sharpa_d01.tactile.config import make_tactile_observation_cfg, make_tactile_solver_class

        assert tactile_cfg.frequency_hz * physics.dt * physics.decimation <= 1
        solver_class = make_tactile_solver_class(tactile_cfg)
        env_cfg.observations.tactile = make_tactile_observation_cfg(tactile_cfg)
        env_cfg.events.initialize_tactile = EventTermCfg(
            func=initialize_tactile, mode="startup", params={"tactile_cfg": tactile_cfg}
        )

    if physics.hand_contact_time_constant_s is not None:
        from sharpa_d01.backends.hand_contact import with_hand_contacts

        solver_class = with_hand_contacts(solver_class, physics.hand_contact_time_constant_s)

    if physics.full_object_hulls:
        from sharpa_d01.backends.object_hulls import with_full_object_hulls

        solver_class = with_full_object_hulls(solver_class)

    if contact_rules:
        from isaaclab.managers import EventTermCfg

        from sharpa_d01.backends.contact_material import (
            ContactMaterialPhysics,
            reset_contact_materials,
            with_contact_materials,
        )

        assets = {item["name"]: item for item in scene["assets"]}
        solver_class = with_contact_materials(solver_class, contact_rules, assets)
        env_cfg.sim.physics.class_type = ContactMaterialPhysics
        env_cfg.events.reset_contact_materials = EventTermCfg(func=reset_contact_materials, mode="reset")

    solver.class_type = solver_class
    shape_cfg = env_cfg.sim.physics.default_shape_cfg
    shape_cfg.gap = physics.collision_gap
    shape_cfg.ke = 1.0 / physics.contact_time_constant_s**2
    shape_cfg.kd = 2.0 / physics.contact_time_constant_s
    solver.ls_iterations = physics.line_search_iterations
    solver.iterations = physics.iterations
    solver.nconmax = physics.nconmax
    solver.njmax = physics.njmax
    solver.use_mujoco_contacts = True
    solver.enable_multiccd = True
    if any(item["enabled"] and item["type"] == "kinematic" for item in scene.get("assets", ())):
        # MJWarp gates pose imports on a Python step counter. A single-substep CUDA graph can capture
        # only the skipped import, letting welded colliders drift away from their prescribed Newton poses.
        solver.update_data_interval = 1
    # Native convex detection allocates EPA workspace per contact and CCD iteration.
    solver.ccd_iterations = MJWarpSolverCfg().ccd_iterations
    env_cfg.sim.dt = physics.dt
    env_cfg.sim.physics.num_substeps = physics.num_substeps
    env_cfg.decimation = physics.decimation
    env_cfg.sim.render_interval = physics.decimation
    viewer = viewer or SceneViewerCfg()
    env_cfg.viewer.eye = viewer.eye
    env_cfg.viewer.lookat = viewer.lookat
    env_cfg.sim.visualizer_cfgs = []

    from sharpa_d01.camera.cameras import HeadCamera, WristCamera

    camera_names = []
    for group in (HeadCamera, WristCamera):
        enabled = [getattr(env_cfg.scene, name, None) is not None for name in group.camera_names]
        assert enabled[0] == enabled[1], f"D01 {group.name} requires both left and right cameras"
        if enabled[0]:
            camera_names.extend(group.camera_names)

    if camera_names:
        from sharpa_d01.camera.camera_stream import CameraSchedule, make_camera_observation_cfg
        from sharpa_d01.camera.cameras import make_camera_viewer_cfg

        if camera_output_device not in ("gpu", "cpu"):
            raise ValueError("camera_output_device must be gpu or cpu")
        env_cfg.scene.lazy_sensor_update = True
        if camera_fps is not None:
            CameraSchedule(camera_fps, physics.dt * physics.decimation)
            env_cfg.observations.cameras = make_camera_observation_cfg(
                camera_fps, camera_output_device, tuple(camera_names)
            )
        if render.backend == "ovrtx" and render.preview == "full":
            env_cfg.sim.visualizer_cfgs = [make_camera_viewer_cfg(render.width, render.height)]
    elif render.backend == "ovrtx" and render.preview == "full":
        from sharpa_d01.preview.visualization import make_scene_viewer_cfg

        env_cfg.sim.visualizer_cfgs = [make_scene_viewer_cfg(render.width, render.height)]

    if render.backend == "ovrtx" and render.preview == "mono":
        from sharpa_d01.preview.mono_preview import make_mono_viewer_cfg

        assert "head_camera_left" in camera_names, "Mono preview requires the head cameras"
        env_cfg.sim.visualizer_cfgs = [make_mono_viewer_cfg(render.width, render.height, render.preview_fps)]

    if render.backend == "ovrtx" and render.preview == "third_person":
        from sharpa_d01.preview.third_person_preview import attach_third_person_preview

        attach_third_person_preview(env_cfg, render, viewer, camera_renderer_cfg)

    if tactile_cfg is not None and render.preview == "full":
        from sharpa_d01.tactile.gui_panel import attach_tactile_gui_panel

        env_cfg.sim.visualizer_cfgs = [attach_tactile_gui_panel(v, tactile_cfg) for v in env_cfg.sim.visualizer_cfgs]

    for visualizer in env_cfg.sim.visualizer_cfgs:
        if viewer_focal_length is not None:
            visualizer.focal_length = viewer_focal_length
        visualizer.eye = viewer.eye
        visualizer.lookat = viewer.lookat

    _, kit_sources = validate_launch(env_cfg, {"livestream": 0})
    assert not kit_sources, f"D01 environment unexpectedly requires Kit: {kit_sources}"
    if scene_metadata is not None:
        from isaaclab.managers import EventTermCfg

        from scene_builder.runtime import initialize_scene_runtime

        env_cfg.d01_scene_metadata = scene_metadata
        # Config copies share ownership so delayed renderer reads outlive the builder.
        env_cfg.d01_usd_workspace = usd_workspace
        env_cfg.events.initialize_d01_scene = EventTermCfg(func=initialize_scene_runtime, mode="startup")
    return env_cfg


@register_environment
class D01Environment(ArenaEnvironmentFactory[D01EnvironmentCfg]):
    """Build the existing D01 robot in the configured room, with the scene task's success condition if it has one."""

    name = "sharpa_d01"

    def build(self, cfg: D01EnvironmentCfg):
        from isaaclab_arena.environments.isaaclab_arena_environment import IsaacLabArenaEnvironment
        from isaaclab_arena.utils.physics_backend import PhysicsBackend
        from scene_builder.builder import build_scene
        from scene_builder.config import load_scene_config, set_randomization_seed
        from sharpa_d01.robot.embodiment import D01Embodiment

        if cfg.enable_cameras or (cfg.render.backend == "ovrtx" and cfg.render.preview == "third_person"):
            from isaaclab_ov.app import OvrtxLauncher

            # Register camera schemas before read_joint_parameters opens the first USD stage.
            OvrtxLauncher()

        tactile_cfg = None
        if cfg.enable_tactile:
            from sharpa_d01.tactile.config import load_tactile_config

            tactile_cfg = load_tactile_config(cfg.tactile_config)
            tactile_cfg.aggregate_forces = cfg.aggregate_tactile_forces
            if cfg.no_deform:
                tactile_cfg.deform_enabled = False

        robot_config = load_robot_config(cfg.robot_config)
        cfg = cfg.with_physics_solver(robot_config.physics)
        scene_config = load_scene_config(cfg.scene_config)
        seed_metadata = {}
        if cfg.randomization_seed is not None:
            # Snapshots keep the JSON's seed next to the seed the layouts were drawn with.
            seed_metadata["scene_seed"] = scene_config.randomization.seed
            set_randomization_seed(scene_config, cfg.randomization_seed)
        if scene_config.robot is not None:
            robot_config.initial_state = replace(robot_config.initial_state, **asdict(scene_config.robot))
        if cfg.start_at_home:
            from sharpa_d01.robot.home import home_joint_positions

            joint_pos = {**robot_config.initial_state.joint_pos, **home_joint_positions()}
            robot_config.initial_state = replace(robot_config.initial_state, joint_pos=joint_pos)
        camera_capture = cfg.camera_capture
        if camera_capture.export_render:
            from sharpa_d01.recording.renderer_cfg import export_renderer_cfg

            camera_capture = replace(camera_capture, export_render=False, renderer_cfg=export_renderer_cfg())
        embodiment = D01Embodiment(
            cfg.robot_usd,
            robot_config=robot_config,
            enable_cameras=cfg.enable_cameras,
            camera_capture=camera_capture,
            control_processing=cfg.control_processing,
            control_command_guard=cfg.control_command_guard,
            control_backend=cfg.control_backend,
            chassis_control=cfg.chassis_control,
            tactile_cfg=tactile_cfg,
            camera_groups=cfg.camera_groups,
            head_camera=cfg.head_camera or None,
            wrist_camera=cfg.wrist_camera or None,
        )
        from sharpa_d01.evaluation.scene_task import D01ControlTask, D01SceneTask

        if cfg.terminate_on_task_result and scene_config.task is not None and "success" in scene_config.task:
            step_dt = robot_config.physics.dt * robot_config.physics.decimation
            task = D01SceneTask(scene_config.task, step_dt, record_state_trace=cfg.record_state_trace)
        else:
            task = D01ControlTask()
        from scene_builder.appearance import attach_appearance
        from scene_builder.placement import attach_placement

        scene = build_scene(scene_config)
        placer_params = attach_placement(scene, embodiment, scene_config)
        material_names = attach_appearance(scene, scene_config)
        return IsaacLabArenaEnvironment(
            name=self.name,
            scene=scene,
            placer_params=placer_params,
            embodiment=embodiment,
            task=task,
            default_physics_backend=PhysicsBackend.NEWTON,
            env_cfg_callback=partial(
                configure_simulation,
                physics=robot_config.physics,
                physics_solver=cfg.physics_solver,
                render=cfg.render,
                viewer=scene_config.viewer,
                camera_fps=cfg.camera_fps,
                camera_output_device=cfg.camera_output_device,
                camera_renderer_cfg=camera_capture.renderer_cfg,
                tactile_cfg=tactile_cfg,
                scene_metadata={
                    "scene": asdict(scene_config),
                    "material_names": material_names,
                    **seed_metadata,
                },
                usd_workspace=scene.usd_workspace,
            ),
        )
