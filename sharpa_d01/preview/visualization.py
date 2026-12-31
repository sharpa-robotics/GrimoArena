# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Display configured static USD and Gaussian assets in D01's OVRTX viewer."""

from pxr import Sdf, UsdShade


def set_first_room_camera_view(visualizer) -> None:
    """Place the configured room-relative view inside the first environment."""
    scene = visualizer._sim.get_scene_data_provider().get_interactive_scene()
    t_W_E = scene.env_origins[0].tolist()
    visualizer.set_camera_view(
        tuple(value + offset for value, offset in zip(visualizer.cfg.eye, t_W_E)),
        tuple(value + offset for value, offset in zip(visualizer.cfg.lookat, t_W_E)),
    )


def bind_gaussian_material(prim) -> None:
    """Supply the standard emissive Gaussian material when an asset has no material binding."""
    if UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]:
        return
    stage = prim.GetStage()
    material = UsdShade.Material.Define(stage, prim.GetPath().AppendChild("GaussianMaterial"))
    shader = UsdShade.Shader.Define(stage, material.GetPath().AppendChild("Shader"))
    shader.CreateImplementationSourceAttr("sourceAsset")
    shader.SetSourceAsset(Sdf.AssetPath("ParticleFieldEmissive.mdl"), "mdl")
    shader.SetSourceAssetSubIdentifier("ParticleFieldEmissive", "mdl")
    shader.CreateInput("apply_inverse_tonemap", Sdf.ValueTypeNames.Bool).Set(True)
    shader.CreateInput("apply_srgb_linear", Sdf.ValueTypeNames.Bool).Set(True)
    output = shader.CreateOutput("out", Sdf.ValueTypeNames.Token)
    material.CreateSurfaceOutput("mdl").ConnectToSource(output)
    material.CreateDisplacementOutput("mdl").ConnectToSource(output)
    material.CreateVolumeOutput("mdl").ConnectToSource(output)
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(material)


def make_scene_viewer_cfg(width: int, height: int):
    """Show the simulation's USD scene through the shared OVRTX perspective camera."""
    from isaaclab.visualizers.visualizer_cfg import VisualizerCfg, WindowCfg
    from isaaclab_visualizers.newton import NewtonRTXBackendCfg, NewtonRTXVisualizer

    class D01RTXVisualizer(NewtonRTXVisualizer):
        """Open the perspective camera in the first robot's room."""

        def initialize(self, sim, *, cameras):
            super().initialize(sim, cameras=cameras)
            set_first_room_camera_view(self)

    return VisualizerCfg(
        backend=NewtonRTXBackendCfg(class_type=D01RTXVisualizer), window=WindowCfg(size=(width, height))
    )
