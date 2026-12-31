# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""D01 head and wrist camera groups with parent-link attachment and live viewing."""

import json
from copy import deepcopy
from pathlib import Path


def get_rgb_images(scene, camera_names: tuple[str, ...]):
    """Refresh the requested cameras together and return their RGB tensors in order."""
    from isaaclab.sensors import SensorBase

    cameras = [scene[name] for name in camera_names]
    SensorBase._process_batch(cameras)
    return tuple(camera.data.output["rgb"].torch for camera in cameras)


class _CameraGroup:
    """Create a left/right camera group attached using JSON mount parameters."""

    name: str
    camera_names: tuple[str, str]
    config_filename: str
    distortion_model: str
    config: dict

    def __init__(self, config: dict | None = None):
        """Load the group's default calibration and mounts unless supplied explicitly."""
        if config is None:
            config = json.loads(Path(__file__).with_name(self.config_filename).read_text(encoding="utf-8"))
        self.config = config

    @staticmethod
    def _make_rgb_camera_cfg(name: str, image_size, spawn, mount: dict):
        """Build an OVRTX RGB sensor with a ROS optical offset and the supplied lens."""
        from isaaclab.sensors import CameraCfg
        from isaaclab_ov.renderers import OVRTXRendererCfg

        width, height = image_size
        return CameraCfg(
            prim_path=f"{mount['parent_prim_path']}/{name}",
            width=width,
            height=height,
            data_types=["rgb"],
            update_latest_camera_pose=True,
            spawn=spawn,
            offset=CameraCfg.OffsetCfg(
                pos=tuple(mount["translation_m"]),
                rot=tuple(mount["quaternion_xyzw"]),
                convention="ros",
            ),
            renderer_cfg=OVRTXRendererCfg(log_level="warn"),
        )

    def make_scene_cfg(self, renderer_cfg=None):
        """Return the camera sensors attached to their configured parent links."""
        from isaaclab_arena.utils.configclass import make_configclass

        fields = []
        for side, name in zip(("left", "right"), self.camera_names):
            camera_cfg = self._make_rgb_camera_cfg(
                name, self.config["image_size"], self._make_spawn_cfg(side), self.config[side]
            )
            if renderer_cfg is not None:
                camera_cfg.renderer_cfg = deepcopy(renderer_cfg)
            fields.append((name, type(camera_cfg), camera_cfg))
        scene_cfg_type = make_configclass(f"{type(self).__name__}SceneCfg", fields)
        return scene_cfg_type()

    def scale_intrinsics_to_image_size(self, side: str) -> tuple[int, int, float, float, float, float]:
        """Scale one camera's calibrated intrinsics to its configured output size."""
        width, height = self.config["image_size"]
        calibration_width, calibration_height = self.config["calibration_image_size"]
        matrix = self.config[side]["camera_matrix"]
        scale_x, scale_y = width / calibration_width, height / calibration_height
        return (
            width,
            height,
            matrix[0][0] * scale_x,
            matrix[1][1] * scale_y,
            matrix[0][2] * scale_x,
            matrix[1][2] * scale_y,
        )

    def _make_spawn_cfg(self, side: str):
        """Return an OpenCV lens with intrinsics scaled to the output image size."""
        import isaaclab.sim as sim_utils

        if self.distortion_model == "opencvFisheye" and "fov_deg" in self.config:
            raise ValueError(
                "Equidistant wrist calibration is no longer supported; provide an OpenCV fisheye calibration"
            )
        width, height, fx, fy, cx, cy = self.scale_intrinsics_to_image_size(side)
        lens_parameters = dict(fx=fx, fy=fy, cx=cx, cy=cy, image_size=(width, height))
        coefficients = self.config[side]["distortion_coefficients"]
        if self.distortion_model == "opencvPinhole":
            k1, k2, p1, p2, k3 = coefficients
            distortion = sim_utils.OpenCvPinholeDistortionCfg(**lens_parameters, k1=k1, k2=k2, k3=k3, p1=p1, p2=p2)
        else:
            assert self.distortion_model == "opencvFisheye", "Unsupported camera distortion model"
            k1, k2, k3, k4 = coefficients
            distortion = sim_utils.OpenCvFisheyeDistortionCfg(**lens_parameters, k1=k1, k2=k2, k3=k3, k4=k4)
        return sim_utils.PinholeCameraCfg(distortion=distortion, clipping_range=tuple(self.config["clipping_range_m"]))


class HeadCamera(_CameraGroup):
    """Configure the calibrated left and right pinhole head cameras."""

    name = "head_camera"
    camera_names = ("head_camera_left", "head_camera_right")
    config_filename = "head_camera.json"
    distortion_model = "opencvPinhole"


def stereo_calibration(left, right):
    """Export the fixed optical calibration of the configured head rig in metres."""
    import numpy as np
    from scipy.spatial.transform import Rotation

    if left.prim_path.rsplit("/", 1)[0] != right.prim_path.rsplit("/", 1)[0]:
        raise ValueError("Stereo cameras must share a rigid mount")
    calibration = {}
    for side, camera in (("left", left), ("right", right)):
        if camera.offset.convention != "ros" or camera.renderer_cfg.async_rendering:
            raise ValueError("Stereo requires synchronous cameras with ROS optical offsets")
        lens = camera.spawn.distortion
        calibration["K_" + side] = np.array([[lens.fx, 0, lens.cx], [0, lens.fy, lens.cy], [0, 0, 1.0]])
        calibration["D_" + side] = np.array([lens.k1, lens.k2, lens.p1, lens.p2, lens.k3])
    right_from_mount = Rotation.from_quat(right.offset.rot).inv()
    calibration["R_right_left"] = (right_from_mount * Rotation.from_quat(left.offset.rot)).as_matrix()
    calibration["t_right_left_m"] = right_from_mount.apply(np.subtract(left.offset.pos, right.offset.pos))
    return calibration


class WristCamera(_CameraGroup):
    """Configure the calibrated left and right OpenCV fisheye wrist cameras."""

    name = "wrist_camera"
    camera_names = ("wrist_camera_left", "wrist_camera_right")
    config_filename = "wrist_camera.json"
    distortion_model = "opencvFisheye"


def make_camera_viewer_cfg(width: int, height: int):
    """Return the Newton GL viewer with independent head and wrist image windows."""
    import warp as wp
    from isaaclab.visualizers.visualizer_cfg import VisualizerCfg, WindowCfg
    from isaaclab_visualizers.newton import NewtonGLBackendCfg, NewtonGLVisualizer

    class D01CameraGLVisualizer(NewtonGLVisualizer):
        """Display each robot-camera stream in an independently controlled window."""

        camera_names = HeadCamera.camera_names + WristCamera.camera_names

        def initialize(self, sim, *, cameras) -> None:
            """Initialize the GL viewer inside the first room."""
            super().initialize(sim, cameras=cameras)
            from sharpa_d01.preview.visualization import set_first_room_camera_view

            self._configure_camera_windows(sim.get_scene_data_provider().get_camera_sensors())
            set_first_room_camera_view(self)

        def _update_state(self):
            """Display the latest published frames without triggering sensor rendering."""
            for name, camera in self._robot_cameras.items():
                stream = getattr(camera, "_d01_camera_stream", None)
                if not self._camera_windows_visible[name] or stream is None or not stream.frames:
                    continue
                rgb = stream.frames[name]
                self._camera_output_shapes[name] = tuple(rgb.shape[-3:-1])
                index = self._selected_env_index
                self._viewer.log_image(name, wp.from_torch(rgb[index : index + 1]))
            return super()._update_state()

        def _configure_camera_windows(self, cameras) -> None:
            """Install robot-camera controls through Newton GL's camera setup hook."""
            self.camera_names = tuple(name for name in self.camera_names if name in cameras)
            self._robot_cameras = {name: cameras[name] for name in self.camera_names}
            assert self._robot_cameras, "D01 camera viewer requires camera sensors"
            self._camera_output_shapes = {name: camera.image_shape for name, camera in self._robot_cameras.items()}
            num_envs = next(iter(self._robot_cameras.values())).num_instances
            assert all(camera.num_instances == num_envs for camera in self._robot_cameras.values())
            self._robot_labels = [f"Robot {index} (env_{index})" for index in range(num_envs)]
            self._selected_env_index = 0
            viewer = self._viewer
            image_logger = viewer._image_logger
            self._camera_windows_visible = dict.fromkeys(self.camera_names, True)

            def draw_camera_controls(imgui) -> None:
                panel_pos = imgui.get_window_pos()
                panel_size = imgui.get_window_size()
                self._camera_panel_right = panel_pos.x + panel_size.x
                imgui.set_next_item_open(True, imgui.Cond_.appearing)
                if not imgui.collapsing_header("Cameras"):
                    return
                imgui.text("Robot")
                changed, selected = imgui.combo("##camera_robot", self._selected_env_index, self._robot_labels)
                if changed:
                    self._selected_env_index = selected
                for group in (HeadCamera, WristCamera):
                    group_names = [name for name in group.camera_names if name in self._robot_cameras]
                    if not group_names:
                        continue
                    imgui.separator()
                    imgui.text(group.name)
                    for name in group_names:
                        side = name.removeprefix(f"{group.name}_").capitalize()
                        changed, visible = imgui.checkbox(f"{side}##{name}", self._camera_windows_visible[name])
                        if changed:
                            self._camera_windows_visible[name] = visible
                        height, width = self._camera_output_shapes[name]
                        imgui.same_line()
                        imgui.text(f"{width} x {height} px")

            def draw_camera_windows(ui, sidebar_width_px=0.0) -> None:
                imgui = ui.imgui
                previous_selection = image_logger._selected
                viewport = imgui.get_main_viewport()
                scale = ui.dpi_scale
                margin = 16.0 * scale
                gap = 10.0 * scale
                sidebar_right = getattr(self, "_camera_panel_right", viewport.work_pos.x + sidebar_width_px * scale)
                left_edge = max(viewport.work_pos.x, sidebar_right) + margin
                available_width = max(0.0, viewport.work_pos.x + viewport.work_size.x - left_edge - margin)
                window_width = min(360.0 * scale, max(180.0 * scale, (available_width - gap) / 2.0))
                first_row_height = (
                    max(
                        window_width * self._robot_cameras[name].cfg.height / self._robot_cameras[name].cfg.width
                        for name in self.camera_names[:2]
                    )
                    + 34.0 * scale
                )
                for index, name in enumerate(self.camera_names):
                    if not self._camera_windows_visible[name]:
                        continue
                    entry = image_logger._images.get(name)
                    if entry is None or entry.tex_id == 0:
                        continue
                    entry.window_initialized = True
                    camera = self._robot_cameras[name]
                    window_height = window_width * camera.cfg.height / camera.cfg.width + 34.0 * scale
                    column, row = index % 2, index // 2
                    x = left_edge + column * (window_width + gap)
                    y = viewport.work_pos.y + 40.0 * scale + row * (first_row_height + gap)
                    imgui.set_next_window_pos(imgui.ImVec2(x, y), imgui.Cond_.once)
                    imgui.set_next_window_size(imgui.ImVec2(window_width, window_height), imgui.Cond_.once)
                    image_logger._selected = name
                    type(image_logger).draw(image_logger, ui, sidebar_width_px=sidebar_width_px)
                    if image_logger._selected is None:
                        self._camera_windows_visible[name] = False
                image_logger._selected = previous_selection

            image_logger.draw = draw_camera_windows
            self._draw_camera_controls = draw_camera_controls

        def _draw_streaming_view_controls(self, imgui):
            self._draw_camera_controls(imgui)

    return VisualizerCfg(
        backend=NewtonGLBackendCfg(class_type=D01CameraGLVisualizer), window=WindowCfg(size=(width, height))
    )
