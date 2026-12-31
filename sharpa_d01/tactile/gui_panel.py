# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Tactile panels hosted by the demo's existing Newton GUI lifecycle."""

import numpy as np

import cv2


class TactileGUIPanel:
    """Display selected-environment heatmaps in NewtonViewerGL without changing sensor sampling or physics."""

    def __init__(self, viewer, scene, tactile_cfg):
        import warp as wp
        from newton._src.viewer.image_logger import ImageLogger

        self.scene = scene
        self.tactile_manager = None
        self.names = tuple(tactile_cfg.sites)
        self.visible = dict.fromkeys(self.names, True)
        self.env_index = 0
        self.dpi_scale = viewer.ui.dpi_scale
        self.row_height = 240.0 * self.dpi_scale
        self.sidebar_right = 0.0  # Updated by the sidebar callback before drawing the fingertip windows.
        self.images = ImageLogger(wp.get_device(str(scene.device)))
        self.uploaded = {}
        viewer.register_ui_callback(self.controls, position="side")
        viewer.register_ui_callback(self.draw, position="free")

    def controls(self, imgui):
        """Offer environment selection and reopening of each fingertip window."""
        self.sidebar_right = imgui.get_window_pos().x + imgui.get_window_size().x
        if imgui.collapsing_header("Tactile", imgui.TreeNodeFlags_.default_open):
            _, self.env_index = imgui.slider_int("Environment##tactile", self.env_index, 0, self.scene.num_envs - 1)
            for name in self.names:
                _, self.visible[name] = imgui.checkbox(name, self.visible[name])

    def draw(self, imgui):
        """Copy only visible images from the selected environment when their frame changes."""
        tactile_manager = self.tactile_manager
        if tactile_manager is None:
            return
        tactile_data = tactile_manager.data
        env = self.env_index
        geometry_time = tactile_data["geometry_time_s"][env, 0].item() if "geometry_time_s" in tactile_data else None
        force_time = tactile_data["force_time_s"][env, 0].item()
        viewport = imgui.get_main_viewport()
        margin, gap = 12.0 * self.dpi_scale, 4.0 * self.dpi_scale
        left = max(viewport.work_pos.x, self.sidebar_right) + margin
        available_width = viewport.work_pos.x + viewport.work_size.x - left - margin
        width = min(160.0 * self.dpi_scale, (available_width - gap * (len(self.names) - 1)) / len(self.names))
        top = viewport.work_pos.y + viewport.work_size.y - self.row_height - margin
        for i, name in enumerate(self.names):
            if not self.visible[name]:
                continue
            # Start each session with one compact row below the camera windows.
            imgui.set_next_window_pos(imgui.ImVec2(left + i * (width + gap), top), imgui.Cond_.once)
            imgui.set_next_window_size(imgui.ImVec2(width, self.row_height), imgui.Cond_.once)
            side, finger = name.split("_", 1)
            expanded, self.visible[name] = imgui.begin(f"{side[0].upper()} {finger}###tactile_{name}", True)
            if expanded:
                stamp = (env, geometry_time)
                if geometry_time is not None and self.uploaded.get(name) != stamp:
                    pixels = tactile_data["image"][env, i].cpu().numpy()
                    rgb = cv2.applyColorMap(pixels, cv2.COLORMAP_INFERNO)[..., ::-1]
                    self.images.log(name, np.ascontiguousarray(rgb))
                    self.uploaded[name] = stamp
                if geometry_time is not None:
                    texture, _, _ = self.images.get_texture(name)
                    available = imgui.get_content_region_avail()
                    text_height = 5 * imgui.get_text_line_height_with_spacing()
                    size = max(1.0, min(140.0 * self.dpi_scale, available.x, available.y - text_height))
                    imgui.image(imgui.ImTextureRef(texture), imgui.ImVec2(size, size))
                force = tactile_data["force6d"][env, i, :3].tolist()
                for axis, value in zip("xyz", force):
                    imgui.text(f"F{axis}: {value:.2f} N")
                if geometry_time is not None:
                    imgui.text(f"G: {geometry_time:.2f} s")
                imgui.text(f"F: {force_time:.2f} s")
            imgui.end()

    def close(self):
        """Release textures while the owning viewer still has its graphics context."""
        self.images.clear()
        self.tactile_manager = None


def attach_tactile_gui_panel(visualizer_cfg, tactile_cfg):
    """Add tactile panels to either existing D01 viewer, including the camera viewer."""
    base_visualizer_class = visualizer_cfg.backend.class_type

    class D01TactileVisualizer(base_visualizer_class):
        _tactile_gui_panel = None

        def initialize(self, sim, *, cameras):
            super().initialize(sim, cameras=cameras)
            self._tactile_gui_panel = TactileGUIPanel(
                self._viewer, sim.get_scene_data_provider().get_interactive_scene(), tactile_cfg
            )

        def close(self):
            if self._tactile_gui_panel is not None:
                self._tactile_gui_panel.close()
                self._tactile_gui_panel = None
            super().close()

    return visualizer_cfg.replace(backend=visualizer_cfg.backend.replace(class_type=D01TactileVisualizer))
