# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Bind declared material targets and reuse Arena variation samplers."""

from dataclasses import field

from isaaclab.assets import AssetBaseCfg, VisualMaterialCfg
from isaaclab.sim import MdlFileCfg, PreviewSurfaceCfg
from isaaclab.utils import configclass

from isaaclab_arena.assets.asset import Asset
from isaaclab_arena.variations.choice_sampler import ChoiceSamplerCfg
from isaaclab_arena.variations.uniform_sampler import UniformSamplerCfg
from isaaclab_arena.variations.variation_base import BuildTimeVariationBase, VariationBaseCfg
from isaaclab_arena.variations.visual_material_variation import VisualMaterialVariation, VisualMaterialVariationCfg


def material_spawner(material):
    """Build a numeric surface or an explicit MDL resource without altering source USD files."""
    if material.get("mdl_path"):
        return MdlFileCfg(mdl_path=material["mdl_path"])
    return PreviewSurfaceCfg(
        diffuse_color=tuple(float(value) for value in material.get("color", (0.18, 0.18, 0.18))),
        roughness=float(material.get("roughness", 0.5)),
        metallic=float(material.get("metallic", 0.0)),
    )


class MaterialAsset(Asset):
    """Scene-declared material following the normal Isaac Lab asset lifecycle."""

    def __init__(self, name, prim_path, material, channels):
        super().__init__(name)
        spawn = material_spawner(material) if material is not None else None
        self.object_cfg = (
            VisualMaterialCfg(prim_path=prim_path, spawn=spawn, channels=channels)
            if channels
            else AssetBaseCfg(prim_path=prim_path, spawn=spawn)
        )

    def get_object_cfg(self):
        return self.name, self.object_cfg

    def get_event_cfg(self):
        return self.name, None


@configclass
class MaterialSelectionCfg(VariationBaseCfg):
    """Build-time material candidates, with actual selections recorded by Arena."""

    sampler_cfg: ChoiceSamplerCfg = field(default_factory=ChoiceSamplerCfg)
    materials: list[dict] = field(default_factory=list)


class MaterialSelectionVariation(BuildTimeVariationBase):
    """Select the material resource before the environment is constructed."""

    def __init__(self, asset, materials):
        super().__init__(MaterialSelectionCfg(enabled=True, materials=materials), "material_resource")
        self.asset = asset

    def _realize_at_build_time(self):
        selected = self.sampler.sample(1, choices=self.cfg.materials)[0]
        self.asset.object_cfg.spawn = material_spawner(selected)


def attach_appearance(scene, cfg):
    """Declare materials and enabled runtime variations; return asset-to-material scene keys."""
    randomization = cfg.randomization
    material_names = {}
    for name, rule in cfg.contact_materials.items():
        owner, path = rule.material.split("/", 1)
        key = f"contact_material_{name}"
        assert key not in scene.assets, f"Reserved scene asset name: {key}"
        scene.add_asset(MaterialAsset(key, f"{scene.assets[owner].prim_path}/{path}", None, tuple(rule.on_contact)))
    assert not (
        randomization.enabled and randomization.light and not cfg.light.enabled
    ), "Enable the scene light before varying it"
    if randomization.enabled:
        unknown = set(randomization.appearance) - {a.name for a in cfg.assets if a.enabled}
        assert not unknown, f"Unknown appearance targets: {sorted(unknown)}"
    for item in cfg.assets:
        if not item.enabled:
            continue
        variation = randomization.appearance.get(item.name) if randomization.enabled else None
        if variation is not None and not variation.enabled:
            variation = None
        if variation is not None:
            assert item.material_paths, f"{item.name}: declare material_paths before enabling appearance variation"
        if not item.material_paths:
            continue
        owner = scene.assets[item.name]
        name = f"{item.name}_appearance"
        assert name not in scene.assets, f"Reserved material asset name: {name}"
        channels = ("color", "roughness", "metallic") if not item.material.get("mdl_path") else ()
        if variation is not None and any(m.get("mdl_path") for m in variation.materials):
            assert (
                not variation.color_rgb and variation.roughness is None and variation.metallic is None
            ), "Arbitrary MDL choices are build-time only; use a numeric surface target for reset-time channels"
            channels = ()
        material = MaterialAsset(name, owner.prim_path + "/D01Material", item.material, channels)
        scene.add_asset(material)
        if item.parent_id is None:
            owner.object_cfg.spawn.visual_material_bindings = {path: "./D01Material" for path in item.material_paths}
        else:
            parent = scene.assets[item.parent_id]
            bindings = dict(parent.object_cfg.spawn.visual_material_bindings or {})
            for path in item.material_paths:
                bindings[f"{item.prim_path}/{path}"] = f"./{item.prim_path}/D01Material"
            parent.object_cfg.spawn.visual_material_bindings = bindings
        if channels:
            material_names[item.name] = name
        if variation is None:
            continue
        if variation.materials:
            owner.add_variation(MaterialSelectionVariation(material, variation.materials))
        for channel in ("color", "roughness", "metallic"):
            values = variation.color_rgb if channel == "color" else getattr(variation, channel)
            if not values:
                continue
            assert channel in channels, f"{item.name}: channel {channel} is unavailable for this material"
            if channel == "color":
                variation_cfg = VisualMaterialVariationCfg(enabled=True, sampler_cfg=ChoiceSamplerCfg(), choices=values)
            else:
                variation_cfg = VisualMaterialVariationCfg(
                    enabled=True,
                    sampler_cfg=UniformSamplerCfg(low=[values[0]], high=[values[1]]),
                )
            owner.add_variation(VisualMaterialVariation(name, channel, variation_cfg))
    if cfg.light.enabled:
        light = scene.assets["light"]
        if cfg.light.texture_file:
            light.object_cfg.spawn.texture_file = cfg.light.texture_file
            light.spawner_cfg.texture_file = cfg.light.texture_file
        if randomization.enabled and randomization.light:
            from isaaclab_arena.variations.hdr_image_variation import HDRImageVariationCfg
            from isaaclab_arena.variations.light_color_variation import LightColorVariationCfg
            from isaaclab_arena.variations.light_intensity_variation import LightIntensityVariationCfg

            spec = randomization.light
            if "intensity" in spec:
                low, high = spec["intensity"]
                light.get_variation("intensity").apply_cfg(
                    LightIntensityVariationCfg(
                        enabled=True,
                        sampler_cfg=UniformSamplerCfg(low=[low], high=[high]),
                    )
                )
            if spec.get("color_rgb"):
                light.get_variation("color").apply_cfg(
                    LightColorVariationCfg(
                        enabled=True,
                        sampler_cfg=ChoiceSamplerCfg(),
                        colors=spec["color_rgb"],
                    )
                )
            if spec.get("texture_files"):
                light.get_variation("hdr_image").apply_cfg(
                    HDRImageVariationCfg(enabled=True, hdr_paths=spec["texture_files"])
                )
    return material_names
