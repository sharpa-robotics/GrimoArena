# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""D01 floating-base articulation and batched position/velocity actions."""

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.envs import mdp
from isaaclab.managers import EventTermCfg, ObservationGroupCfg, ObservationTermCfg, SceneEntityCfg
from isaaclab.utils import configclass

from isaaclab_arena.assets.register import register_asset
from isaaclab_arena.embodiments.common.arm_mode import ArmMode
from isaaclab_arena.embodiments.embodiment_base import EmbodimentBase
from isaaclab_arena.utils.configclass import combine_configclass_instances
from isaaclab_arena.utils.physics_backend import PhysicsBackend
from sharpa_d01.config import CameraCaptureCfg, RobotCfg, asset_path, load_robot_config, read_joint_parameters
from sharpa_d01.control.actions import D01PositionActionCfg, D01WheelVelocityActionCfg
from sharpa_d01.robot.events import reset_robot_state
from sharpa_d01.robot.joints import ALL_JOINTS, POSITION_JOINTS, WHEEL_JOINTS
from sharpa_d01.tactile.config import TactileCfg


def spawn_robot_without_preview_ground(prim_path, cfg, translation=None, orientation=None, **kwargs):
    """Spawn D01 and deactivate its embedded preview floor in the session layer only."""
    from pxr import Usd

    prim = sim_utils.spawn_from_usd(prim_path, cfg, translation, orientation, **kwargs)
    stage = prim.GetStage()
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        for root in sim_utils.find_matching_prims(prim_path, stage=stage):
            ground = stage.GetPrimAtPath(root.GetPath().AppendPath("Geometry/ground"))
            if ground:
                ground.SetActive(False)
    return prim


@configclass
class RobotSceneCfg:
    robot: ArticulationCfg = None


@configclass
class ActionsCfg:
    joint_positions = D01PositionActionCfg(
        asset_name="robot",
        joint_names=POSITION_JOINTS,
        preserve_order=True,
        scale=1.0,
        use_default_offset=False,
    )
    wheel_velocities = D01WheelVelocityActionCfg(
        asset_name="robot",
        joint_names=WHEEL_JOINTS,
        preserve_order=True,
        scale=1.0,
        use_default_offset=False,
    )


@configclass
class ProprioCfg(ObservationGroupCfg):
    joint_pos = ObservationTermCfg(
        func=mdp.joint_pos,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=ALL_JOINTS, preserve_order=True)},
    )
    joint_vel = ObservationTermCfg(
        func=mdp.joint_vel,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=ALL_JOINTS, preserve_order=True)},
    )

    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = True


@configclass
class ObservationsCfg:
    proprio: ProprioCfg = ProprioCfg()


@configclass
class EventsCfg:
    reset_robot = EventTermCfg(func=reset_robot_state, mode="reset")


@register_asset
class D01Embodiment(EmbodimentBase):
    """Floating D01 with absolute joint-position and wheel-velocity control."""

    registry_name = "sharpa_d01"
    default_arm_mode = ArmMode.DUAL_ARM

    def get_bounding_box(self, prim_path=None):
        """Bound D01's articulated geometry, excluding the USD's embedded preview floor."""
        from pxr import Usd

        source = self.get_placement_geometry_source()
        stage = Usd.Stage.Open(source.usd_path)
        root = str(stage.GetDefaultPrim().GetPath())
        return super().get_bounding_box(prim_path or root + "/Geometry/north")

    def __init__(
        self,
        usd_path: str | None = None,
        robot_config: RobotCfg | None = None,
        enable_cameras: bool = False,
        control_processing: bool = True,
        control_backend: str = "cuda",
        tactile_cfg: TactileCfg | None = None,
        camera_capture: CameraCaptureCfg | None = None,
        camera_groups: tuple[str, ...] = ("head", "wrist"),
        head_camera: dict | None = None,
        wrist_camera: dict | None = None,
        control_command_guard: bool = False,
        chassis_control: bool = False,
    ):
        super().__init__(enable_cameras=enable_cameras)
        robot_config = robot_config or load_robot_config()
        usd_path = asset_path(usd_path, robot_config)
        metadata = read_joint_parameters(usd_path)
        # D01 configuration uses wxyz; Isaac Lab's initial state requires xyzw.
        q_E_B_w, q_E_B_x, q_E_B_y, q_E_B_z = robot_config.initial_state.q_E_B
        actuators = {}
        # Joint-space implicit PD; not a replica of the hardware's coupled motor controllers.
        for name in ALL_JOINTS:
            kp, kd, effort, armature = robot_config.control.joint_parameters(name, metadata[name])
            actuators[name] = ImplicitActuatorCfg(
                joint_names_expr=[name],
                stiffness=kp,
                damping=kd,
                joint_effort_limit=effort,
                actuator_effort_limit=effort,
                armature=armature,
                friction=robot_config.control.friction.get(name),
                viscous_friction=robot_config.control.viscous_friction.get(name),
            )
        self.scene_config = RobotSceneCfg(
            robot=ArticulationCfg(
                prim_path="{ENV_REGEX_NS}/Robot",
                articulation_root_prim_path="/Geometry/north",
                spawn=sim_utils.UsdFileCfg(
                    func=spawn_robot_without_preview_ground,
                    usd_path=str(usd_path),
                    articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                        fix_root_link=False,
                        enabled_self_collisions=True,
                    ),
                ),
                init_state=ArticulationCfg.InitialStateCfg(
                    pos=tuple(robot_config.initial_state.t_E_B),
                    rot=(q_E_B_x, q_E_B_y, q_E_B_z, q_E_B_w),
                    joint_pos=robot_config.initial_state.joint_pos,
                ),
                actuators=actuators,
            )
        )

        self.action_config = ActionsCfg()
        assert control_backend in ("cuda", "cpu"), "control_backend must be cuda or cpu"
        self.action_config.joint_positions.usd_path = str(usd_path)
        self.action_config.joint_positions.control_processing = control_processing
        self.action_config.joint_positions.control_command_guard = control_command_guard
        self.action_config.joint_positions.control_backend = control_backend
        self.action_config.wheel_velocities.chassis_control = chassis_control
        self.action_config.wheel_velocities.control_backend = control_backend
        self.action_config.joint_positions.command_delay_s = dict(robot_config.control.command_delay_s)
        self.action_config.joint_positions.target_limit_margin_deg = dict(robot_config.control.target_limit_margin_deg)
        self.observation_config = ObservationsCfg()
        self.event_config = EventsCfg()

        if enable_cameras:
            from sharpa_d01.camera.cameras import HeadCamera, WristCamera

            camera_capture = camera_capture or CameraCaptureCfg()
            assert camera_groups and len(set(camera_groups)) == len(camera_groups)
            assert set(camera_groups) <= {"head", "wrist"}, "Unknown camera group"
            head = HeadCamera(head_camera)
            if camera_capture.head_image_size is not None:
                head.config["image_size"] = list(camera_capture.head_image_size)
            selected = {"head": head, "wrist": WristCamera(wrist_camera)}
            groups = [selected[name] for name in camera_groups if name != "wrist" or camera_capture.wrist_enabled]
            self.scene_config = combine_configclass_instances(
                "D01RobotCameraSceneCfg",
                self.scene_config,
                *(group.make_scene_cfg(camera_capture.renderer_cfg) for group in groups),
            )

        if tactile_cfg is not None:
            from sharpa_d01.tactile.config import make_tactile_contact_scene_cfg, make_tactile_event_cfg

            if not tactile_cfg.aggregate_forces:
                self.scene_config = combine_configclass_instances(
                    "D01RobotTactileSceneCfg", self.scene_config, make_tactile_contact_scene_cfg(tactile_cfg)
                )
            self.event_config = combine_configclass_instances(
                "D01RobotTactileEventsCfg", self.event_config, make_tactile_event_cfg()
            )

    def _configure_physics_backend(self, backend: PhysicsBackend) -> None:
        if backend != PhysicsBackend.NEWTON:
            raise ValueError("D01 supports only Newton + MuJoCo Warp")

    def get_ee_frame_transformer_names(self) -> list[str]:
        return []
