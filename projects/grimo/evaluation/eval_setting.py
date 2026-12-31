# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Evaluation settings of the Grimo tasks: conditions, evaluation layouts and the per-Run scenes they derive.

A setting (``projects/grimo/evaluation/eval_settings/<name>.yaml``) evaluates every task on ``layouts`` layouts per condition, one
episode each. Layout ``i`` uses placement seed ``seed_base + i`` under every condition, so all conditions start from
the same layouts. Condition ``A`` keeps the scene as recorded, ``B`` rescales and recolors the room's ceiling panels,
and ``C`` hides the room's walls, ceiling and carpet, lays a textured floor where the carpet was, paints the surface
under the task's objects in the color of one of them, so the object hardly stands out from its background, and lights
the scene with an HDR environment. Lighting, floor and background are build-time, so B and C split the layouts into
``visual_variants`` consecutive groups and run each group as one Run under one lighting or HDR, the same for every
task. The surface color follows the task's objects and differs between a Run's environments, through the scene's
``env_materials``. A shares the recorded lighting, so any
consecutive layouts may share a Run. A Run's environments take consecutive seeds through the scene's
``randomization.seed_per_env``.
"""

from __future__ import annotations

import copy
import json
import math
import numpy as np
import yaml
from dataclasses import dataclass
from pathlib import Path

from scene_builder.paths import scene_with_absolute_paths
from scene_builder.snapshot import show_replay_scenery

SETTINGS = Path(__file__).resolve().parent / "eval_settings"

UNPAUSED_LIMIT_FACTOR = 3.0
"""Time limit of an episode whose simulation keeps running during inference, relative to the longest recording."""


@dataclass
class EvalRun:
    """One Run of an evaluation setting: consecutive layouts of a task under one condition, one environment each."""

    task: str
    condition: str
    layouts: list[int]
    """Layout indices; environment ``i`` starts from layout ``layouts[i]``."""
    scene: dict
    """Derived scene configuration; its file references are absolute."""
    parameters: dict
    """What the Run varies, for the evaluation record."""
    visual_variant: int | None = None
    """Lighting (B) or HDR (C) index; None under A."""

    @property
    def name(self) -> str:
        """Run name: ``T01_A_l00-07`` for layouts 0 to 7 under A, ``T01_B_v03`` for the fourth lighting of B."""
        if self.visual_variant is not None:
            return f"{self.task}_{self.condition}_v{self.visual_variant:02d}"
        if len(self.layouts) == 1:
            return f"{self.task}_{self.condition}_l{self.layouts[0]:02d}"
        return f"{self.task}_{self.condition}_l{self.layouts[0]:02d}-{self.layouts[-1]:02d}"


def setting_path(name_or_path: str) -> Path:
    """Return the YAML of a setting named under projects/grimo/evaluation/eval_settings, or the given YAML path."""
    path = Path(name_or_path)
    return path if path.suffix else SETTINGS / f"{name_or_path}.yaml"


def load_setting(name_or_path: str) -> dict:
    """Return the setting with the given name under projects/grimo/evaluation/eval_settings or at the given YAML path."""
    path = setting_path(name_or_path)
    setting = yaml.safe_load(path.read_text())
    assert set(setting["conditions"]) <= {"A", "B", "C"}, f"{path}: unknown conditions {sorted(setting['conditions'])}"
    return setting


def unpaused_limit_s(limits: dict) -> float:
    """Return a task's time limit with a running simulation, rounded up to 10 s, from its ``time_limits`` entry."""
    return math.ceil(round(UNPAUSED_LIMIT_FACTOR * limits["longest_s"], 6) / 10) * 10.0


def _over_tree(prim_paths: list[str], body: list[str]) -> list[str]:
    """Return USD lines of nested overs from the room's default prim down to every path, each leaf holding ``body``."""
    tree: dict = {}
    for prim_path in prim_paths:
        node = tree
        for part in prim_path.split("/"):
            node = node.setdefault(part, {})

    def overs(node: dict, indent: str) -> list[str]:
        lines = []
        for name, children in node.items():
            lines += [f'{indent}over "{name}"', f"{indent}{{"]
            lines += overs(children, indent + "    ") if children else [f"{indent}    {line}" for line in body]
            lines.append(f"{indent}}}")
        return lines

    return overs(tree, "    ")


def _room_layer(room_usd: str, default_prim: str, body: list[str]) -> str:
    """Return a USD layer that sublayers the room and adds ``body`` inside its default prim."""
    header = ["#usda 1.0", "(", f'    defaultPrim = "{default_prim}"', f"    subLayers = [@{room_usd}@]", ")", ""]
    return "\n".join([*header, f'over "{default_prim}"', "{", *body, "}"]) + "\n"


def panel_light_layer(room_usd: str, room: dict, intensity: float, rgb: list[float]) -> str:
    """Return a USD layer over the room that sets every ceiling panel to one intensity and color."""
    color = ", ".join(f"{value:.4f}" for value in rgb)
    body = [f"color3f inputs:color = ({color})", f"float inputs:intensity = {intensity:.1f}"]
    return _room_layer(room_usd, room["default_prim"], _over_tree(room["panel_lights"], body))


def surface_paint_layer(room_usd: str, room: dict, colors: dict[str, np.ndarray], roughness: float) -> str:
    """Return a USD layer over the room that adds plain materials without binding them to anything.

    Args:
        room_usd: Room USD the layer goes over.
        room: The setting's ``room`` entry.
        colors: Linear diffuse color of each material by its name below ``EvalSurface``.
        roughness: UsdPreviewSurface roughness of the materials.
    """
    materials = []
    for name, rgb in colors.items():
        color = ", ".join(f"{value:.4f}" for value in rgb)
        materials += [
            f'        def Material "{name}"',
            "        {",
            (
                "            token outputs:surface.connect ="
                f" </{room['default_prim']}/EvalSurface/{name}/Surface.outputs:surface>"
            ),
            '            def Shader "Surface"',
            "            {",
            '                uniform token info:id = "UsdPreviewSurface"',
            f"                color3f inputs:diffuseColor = ({color})",
            f"                float inputs:roughness = {roughness}",
            "                float inputs:metallic = 0",
            "                token outputs:surface",
            "            }",
            "        }",
        ]
    return _room_layer(room_usd, room["default_prim"], ['    def Scope "EvalSurface"', "    {", *materials, "    }"])


def split_material_subsets(layer: Path, room: dict, prim_paths: list[str]) -> dict[str, str]:
    """Give the material subsets among ``prim_paths`` meshes of their own and return every path's mesh.

    The renderer ignores a material bound to a subset after loading, but not one bound to a mesh. In ``layer``, each
    mesh holding such a subset is deactivated and replaced by one sibling ``<mesh>_<subset>`` per subset, with the
    subset's faces and material, so the room looks the same.

    Args:
        layer: USD layer over the room; the replacements are saved to it.
        room: The setting's ``room`` entry.
        prim_paths: Meshes and material subsets relative to the room's default prim.
    """
    from pxr import Usd, UsdGeom, UsdShade

    stage = Usd.Stage.Open(str(layer))
    root = f"/{room['default_prim']}"
    meshes = {}
    split = []
    for prim_path in prim_paths:
        prim = stage.GetPrimAtPath(f"{root}/{prim_path}")
        if prim.IsA(UsdGeom.Subset):
            mesh_path, _, name = prim_path.rpartition("/")
            meshes[prim_path] = f"{mesh_path}_{name}"
            if mesh_path not in split:
                split.append(mesh_path)
        else:
            assert prim.IsA(UsdGeom.Mesh), f"{prim_path} is neither a mesh nor a material subset"
            meshes[prim_path] = prim_path
    for mesh_path in split:
        prim = stage.GetPrimAtPath(f"{root}/{mesh_path}")
        mesh = UsdGeom.Mesh(prim)
        face_counts = np.array(mesh.GetFaceVertexCountsAttr().Get())
        corner_starts = np.cumsum(face_counts) - face_counts
        subsets = [UsdGeom.Subset(child) for child in prim.GetChildren()]
        covered = np.sort(np.concatenate([np.array(subset.GetIndicesAttr().Get()) for subset in subsets]))
        assert np.array_equal(covered, np.arange(len(face_counts))), f"{mesh_path}: subsets do not partition the faces"
        for subset in subsets:
            faces = np.array(subset.GetIndicesAttr().Get())
            corners = np.concatenate([np.arange(corner_starts[f], corner_starts[f] + face_counts[f]) for f in faces])
            part = UsdGeom.Mesh.Define(stage, f"{root}/{mesh_path}_{subset.GetPrim().GetName()}").GetPrim()
            for attribute in prim.GetAuthoredAttributes():
                name = attribute.GetName()
                value = attribute.Get()
                if value is None or name.startswith("subsetFamily:"):
                    continue
                # An indexed primvar varies through its indices; its values stay whole.
                base = name.removesuffix(":indices")
                interpolation = prim.GetAttribute(base).GetMetadata("interpolation")
                rows = {"faceVarying": corners, "uniform": faces}.get(interpolation)
                if name == "faceVertexIndices":
                    rows = corners
                elif name == "faceVertexCounts":
                    rows = faces
                elif name == base and prim.GetAttribute(f"{name}:indices").HasAuthoredValue():
                    rows = None
                if rows is not None:
                    value = type(value).FromNumpy(np.array(value)[rows])
                copy_attribute = part.CreateAttribute(name, attribute.GetTypeName(), custom=attribute.IsCustom())
                copy_attribute.Set(value)
                if interpolation and name == base:
                    copy_attribute.SetMetadata("interpolation", interpolation)
            material, _ = UsdShade.MaterialBindingAPI(subset.GetPrim()).ComputeBoundMaterial()
            UsdShade.MaterialBindingAPI.Apply(part).Bind(material)
        prim.SetActive(False)
    stage.GetRootLayer().Save()
    return meshes


def srgb_to_linear(values: np.ndarray) -> np.ndarray:
    """Return the linear values of sRGB-encoded values in [0, 1]."""
    values = np.asarray(values, float)
    return np.where(values <= 0.04045, values / 12.92, ((values + 0.055) / 1.055) ** 2.4)


def hex_to_linear(color: str) -> np.ndarray:
    """Return the linear RGB of an sRGB hex color such as ``#d91a1b``."""
    return srgb_to_linear(np.array([int(color[i : i + 2], 16) for i in (1, 3, 5)]) / 255.0)


def linear_to_hex(rgb: np.ndarray) -> str:
    """Return the sRGB hex color of a linear RGB color in [0, 1]."""
    rgb = np.clip(rgb, 0.0, 1.0)
    encoded = np.where(rgb <= 0.0031308, 12.92 * rgb, 1.055 * rgb ** (1 / 2.4) - 0.055)
    return "#" + "".join(f"{int(round(value * 255)):02x}" for value in encoded)


_XYZ_RGB = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
"""Linear sRGB to CIE XYZ; its row sums are the D65 white point."""


def linear_to_lab(rgb: np.ndarray) -> np.ndarray:
    """Return the CIELAB (D65) coordinates of linear RGB colors, shape (..., 3)."""
    t = np.asarray(rgb, float) @ _XYZ_RGB.T / _XYZ_RGB.sum(axis=1)
    f = np.where(t > (6 / 29) ** 3, np.cbrt(t), t / (3 * (6 / 29) ** 2) + 4 / 29)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], axis=-1)


def lab_to_linear(lab: np.ndarray) -> np.ndarray:
    """Return the linear RGB of a CIELAB (D65) color; components leave [0, 1] outside the sRGB gamut."""
    y = (lab[0] + 16) / 116
    f = np.array([y + lab[1] / 500, y, y - lab[2] / 200])
    t = np.where(f > 6 / 29, f**3, 3 * (6 / 29) ** 2 * (f - 4 / 29))
    return np.linalg.solve(_XYZ_RGB, t * _XYZ_RGB.sum(axis=1))


@dataclass
class SurfaceMatch:
    """How condition C colors the surface under a layout's objects."""

    match: str
    """``same`` as the object's color, ``near`` it, or ``recorded`` for the surface as it was recorded."""
    surfaces: list[str]
    """Painted surfaces of the setting's ``surface_color``; empty for ``recorded``."""
    matched_object: str | None = None
    rgb: np.ndarray | None = None
    """Linear color of the painted surfaces."""
    delta_e: float | None = None
    """CIE76 distance between the surface's and the object's color."""


def surface_match(setting: dict, paint: dict, task: str, layout: int) -> SurfaceMatch:
    """Return the surface color of a layout under condition C.

    ``paint`` is condition C's ``surface_color`` entry. Its ``layout_matches`` repeat in every visual variant. The
    task's objects take turns over the ``same`` layouts and over the ``near`` ones. A ``near`` color is
    ``near_delta_e`` (CIE76) away from the object's in a random direction, its own for every layout.
    """
    matches = paint["layout_matches"]
    assert len(matches) == layouts_per_variant(setting), "layout_matches needs one entry per layout of a visual variant"
    group, position = divmod(layout, len(matches))
    match = matches[position]
    if match == "recorded":
        return SurfaceMatch(match, [])
    assert match in ("same", "near"), f"Unknown surface match {match!r}"
    entry = paint["tasks"][task]
    objects = entry["objects"]
    turn = group * matches.count(match) + matches[:position].count(match)
    name = list(objects)[turn % len(objects)]
    surfaces = entry["surfaces"] + entry.get("extra_surfaces", {}).get(name, [])
    rgb = hex_to_linear(objects[name])
    if match == "same":
        return SurfaceMatch(match, surfaces, name, rgb, 0.0)
    rng = np.random.default_rng([setting["seed_base"], layout, int(task[1:])])
    distance = float(rng.uniform(*paint["near_delta_e"]))
    for _ in range(1000):
        direction = rng.normal(size=3)
        near = lab_to_linear(linear_to_lab(rgb) + distance * direction / np.linalg.norm(direction))
        if near.min() >= 0.0 and near.max() <= 1.0:
            return SurfaceMatch(match, surfaces, name, near, distance)
    raise AssertionError(f"{task} layout {layout}: no displayable color {distance:.1f} away from {objects[name]}")


def _plane(name: str, x: tuple[float, float], y: tuple[float, float], z: float, material: str) -> list[str]:
    """Return the USD lines of a visual-only, upward-facing rectangle over ``x`` by ``y`` at height ``z``."""
    corners = [(x[0], y[0]), (x[1], y[0]), (x[1], y[1]), (x[0], y[1])]
    points = ", ".join(f"({px}, {py}, {z})" for px, py in corners)
    return [
        f'        def Mesh "{name}" (prepend apiSchemas = ["MaterialBindingAPI"])',
        "        {",
        "            int[] faceVertexCounts = [4]",
        "            int[] faceVertexIndices = [0, 1, 2, 3]",
        f"            point3f[] points = [{points}]",
        '            normal3f[] normals = [(0, 0, 1), (0, 0, 1), (0, 0, 1), (0, 0, 1)] (interpolation = "vertex")',
        '            uniform token subdivisionScheme = "none"',
        f"            rel material:binding = <{material}>",
        '            texCoord2f[] primvars:st = [(0, 0), (1, 0), (1, 1), (0, 1)] (interpolation = "vertex")',
        "        }",
    ]


def floor_layer(room_usd: str, room: dict, floor: dict, texture: Path, roughness: float) -> str:
    """Return a USD layer over the room that lays a textured floor over its footprint.

    The HDR shows around the floor.

    Args:
        room_usd: Room USD the layer goes over.
        room: The setting's ``room`` entry.
        floor: Condition C's ``floor`` entry.
        texture: Floor texture image, stretched over the footprint.
        roughness: UsdPreviewSurface roughness of the floor.
    """
    root = room["default_prim"]
    looks = f"/{root}/EvalFloor/Looks"
    (x0, y0), (x1, y1) = floor["footprint_xy"]
    lines = [
        "#usda 1.0",
        "(",
        f'    defaultPrim = "{root}"',
        f"    subLayers = [@{room_usd}@]",
        ")",
        "",
        f'over "{root}"',
        "{",
        '    def Xform "EvalFloor"',
        "    {",
        *_plane("Floor", (x0, x1), (y0, y1), floor["height_m"], f"{looks}/Floor"),
        '        def Scope "Looks"',
        "        {",
        '            def Material "Floor"',
        "            {",
        f"                token outputs:surface.connect = <{looks}/Floor/Surface.outputs:surface>",
        '                def Shader "Surface"',
        "                {",
        '                    uniform token info:id = "UsdPreviewSurface"',
        f"                    color3f inputs:diffuseColor.connect = <{looks}/Floor/Texture.outputs:rgb>",
        f"                    float inputs:roughness = {roughness}",
        "                    float inputs:metallic = 0",
        "                    token outputs:surface",
        "                }",
        '                def Shader "Texture"',
        "                {",
        '                    uniform token info:id = "UsdUVTexture"',
        f"                    asset inputs:file = @{texture}@",
        '                    token inputs:sourceColorSpace = "sRGB"',
        f"                    float2 inputs:st.connect = <{looks}/Floor/St.outputs:result>",
        "                    float3 outputs:rgb",
        "                }",
        '                def Shader "St"',
        "                {",
        '                    uniform token info:id = "UsdPrimvarReader_float2"',
        '                    string inputs:varname = "st"',
        "                    float2 outputs:result",
        "                }",
        "            }",
        "        }",
        "    }",
        "}",
    ]
    return "\n".join(lines) + "\n"


def floor_order(setting: dict, floor: dict) -> list[str]:
    """Return condition C's floor texture names in visual-variant order, a different floor for every variant."""
    names = list(floor["textures"])
    variants = setting["visual_variants"]
    assert len(names) == variants, f"{len(names)} floor textures for {variants} visual variants"
    return names


def layouts_per_variant(setting: dict) -> int:
    """Return how many consecutive layouts each lighting of B and HDR of C covers."""
    layouts, variants = setting["layouts"], setting["visual_variants"]
    assert layouts % variants == 0, f"{setting['name']}: {layouts} layouts do not split into {variants} variants"
    return layouts // variants


def benchmark_scene(scene_path: Path) -> dict:
    """Return a task scene with its replay-only scenery shown as fixed static bodies with collision.

    Policies train on replay-exported images, which show the scenery that capture leaves out; development and
    evaluation on every track add it with collision, so the robot cannot reach through it.

    Args:
        scene_path: The task's Grimo scene file.
    """
    scene = scene_with_absolute_paths(json.loads(scene_path.read_text()), scene_path.parent)
    added = set(show_replay_scenery(scene["assets"]))
    # Disabled capture props can still carry dormant placement rules for movable bodies.
    placement = scene.get("randomization", {}).get("placement", {})
    for name, rule in list(placement.items()):
        if name in added or rule.get("follow") in added:
            if rule.get("enabled", True):
                raise ValueError(f"{name}: active placement conflicts with static scenery")
            del placement[name]
    for asset in scene["assets"]:
        if asset["name"] not in added:
            continue
        asset.pop("replay_visual_only")
        asset.pop("mass_kg", None)
        asset.update(type="static", static_scenery=True, collision_enabled=True)
    return scene


def eval_runs(
    setting: dict,
    task: str,
    scene_path: Path,
    conditions: list[str],
    num_layouts: int,
    hdr_dir: Path | None,
    layer_dir: Path,
    layouts_per_run: int = 1,
    floor_dir: Path | None = None,
    unpaused: bool = False,
) -> list[EvalRun]:
    """Return the Runs of one task under the given conditions, in condition-then-layout order.

    Args:
        setting: Evaluation setting from load_setting.
        task: Task ID, for example ``T01``.
        scene_path: The task's Grimo scene file.
        conditions: Conditions to derive, a subset of the setting's.
        num_layouts: Layouts per condition, the first of the setting's; under B and C a whole number of
            variants.
        hdr_dir: Directory holding the setting's HDR files; required for condition C.
        layer_dir: Directory for the USD layers over the room under conditions B and C.
        layouts_per_run: Most consecutive layouts of condition A in one Run; B and C run one variant each, as their
            lighting, HDR and floor are shared by the scene's environments.
        floor_dir: Directory holding the floor textures; required for a condition C with a ``floor``.
        unpaused: The simulation keeps running during inference. An episode then lasts up to unpaused_limit_s and
            also ends once the setting's ``limit_s`` passes without a newly completed stage.
    """
    assert num_layouts <= setting["layouts"], f"{setting['name']} has {setting['layouts']} layouts, not {num_layouts}"
    per_variant = layouts_per_variant(setting)
    base = benchmark_scene(scene_path)
    limits = setting["time_limits"][task]
    time_limits = {"episode_length_s": float(limits["limit_s"])}
    if unpaused:
        time_limits = {"episode_length_s": unpaused_limit_s(limits), "no_progress_s": float(limits["limit_s"])}
    base["task"].update(time_limits)
    room_cfg = setting["room"]
    runs = []
    for condition in conditions:
        assert condition in setting["conditions"], f"{setting['name']} has no condition {condition}"
        spec = setting["conditions"][condition]
        if condition == "C":
            assert hdr_dir is not None, "Condition C needs --hdr_dir"
            hdrs = [(hdr_dir / name).resolve() for name in spec["hdr_files"]]
            assert len(hdrs) == setting["visual_variants"], "Condition C needs one HDR per visual variant"
            missing = [str(path) for path in hdrs if not path.is_file()]
            assert not missing, f"HDR files missing: {missing}"
            floors = []
            if "floor" in spec:
                assert floor_dir is not None, "Condition C needs --floor_dir"
                floors = floor_order(setting, spec["floor"])
                textures = {
                    name: (floor_dir / entry["file"]).resolve() for name, entry in spec["floor"]["textures"].items()
                }
                missing = [str(path) for path in textures.values() if not path.is_file()]
                assert not missing, f"Floor textures missing: {missing}"
        if condition == "A":
            groups = [
                (None, list(range(first, min(first + layouts_per_run, num_layouts))))
                for first in range(0, num_layouts, layouts_per_run)
            ]
        else:
            assert num_layouts % per_variant == 0, f"{condition} runs {per_variant} layouts per visual variant"
            groups = [
                (variant, list(range(variant * per_variant, (variant + 1) * per_variant)))
                for variant in range(num_layouts // per_variant)
            ]
        for variant, layouts in groups:
            scene = copy.deepcopy(base)
            seed = setting["seed_base"] + layouts[0]
            scene.setdefault("randomization", {})["seed"] = seed
            if len(layouts) > 1:
                scene["randomization"]["seed_per_env"] = True
            parameters = {
                "layouts": layouts,
                "seeds": [setting["seed_base"] + layout for layout in layouts],
                "visual_variant": variant,
                **time_limits,
            }
            run = EvalRun(task, condition, layouts, scene, parameters, variant)
            room = next(asset for asset in scene["assets"] if asset["name"] == room_cfg["asset"])
            if condition == "B":
                assert len(spec["lightings"]) == setting["visual_variants"], "Condition B needs a lighting per variant"
                lighting = spec["lightings"][variant]
                scale, rgb = lighting["intensity_scale"], lighting["rgb"]
                intensity = room_cfg["panel_intensity"] * scale
                layer = layer_dir / f"B_v{variant:02d}_room.usda"
                layer.parent.mkdir(parents=True, exist_ok=True)
                layer.write_text(panel_light_layer(room["usd_path"], room_cfg, intensity, rgb))
                room["usd_path"] = str(layer)
                parameters.update(
                    panel_intensity_scale=round(scale, 3),
                    panel_intensity=round(intensity, 1),
                    panel_color=lighting["label"],
                    panel_rgb=[round(value, 3) for value in rgb],
                )
            elif condition == "C":
                for prim_path in spec["hidden_room_prims"]:
                    scene["assets"].append({
                        "name": f"eval_hidden_{prim_path.rsplit('/', 1)[-1]}",
                        "type": "visual",
                        "parent_id": room["name"],
                        "prim_path": prim_path,
                        "enabled": False,
                    })
                scene["light"]["texture_file"] = str(hdrs[variant])
                parameters.update(hdr=hdrs[variant].name)
                if floors:
                    name = floors[variant]
                    layer = layer_dir / f"C_v{variant:02d}_room.usda"
                    layer.parent.mkdir(parents=True, exist_ok=True)
                    roughness = spec["floor"]["textures"][name]["roughness"]
                    layer.write_text(floor_layer(room["usd_path"], room_cfg, spec["floor"], textures[name], roughness))
                    room["usd_path"] = str(layer)
                    parameters.update(floor=name)
                if "surface_color" in spec:
                    paint = spec["surface_color"]
                    matches = [surface_match(setting, paint, task, layout) for layout in layouts]
                    names = [f"Paint_l{layout:03d}" for layout in layouts]
                    colors = {name: match.rgb for name, match in zip(names, matches) if match.rgb is not None}
                    # Named by task, as the colors follow the task's objects.
                    layer = layer_dir / f"C_{task}_v{variant:02d}_room.usda"
                    layer.parent.mkdir(parents=True, exist_ok=True)
                    layer.write_text(surface_paint_layer(room["usd_path"], room_cfg, colors, paint["roughness"]))
                    room["usd_path"] = str(layer)
                    # The task's surfaces, whether or not this Run paints them all, so that its Runs share the meshes.
                    entry = paint["tasks"][task]
                    extra = [surface for surfaces in entry.get("extra_surfaces", {}).values() for surface in surfaces]
                    surfaces = dict.fromkeys(entry["surfaces"] + extra)
                    prim_paths = [prim_path for surface in surfaces for prim_path in paint["surfaces"][surface]]
                    meshes = split_material_subsets(layer, room_cfg, prim_paths)
                    # One environment per layout; a recorded surface keeps its own material.
                    scene["env_materials"] = [
                        {
                            f"{room['name']}/{meshes[prim_path]}": f"{room['name']}/EvalSurface/{name}"
                            for surface in match.surfaces
                            for prim_path in paint["surfaces"][surface]
                        }
                        for name, match in zip(names, matches)
                    ]
                    parameters.update(
                        layout_surfaces=[
                            {
                                "match": match.match,
                                "surfaces": match.surfaces,
                                "matched_object": match.matched_object,
                                "surface_color": None if match.rgb is None else linear_to_hex(match.rgb),
                                "object_color": entry["objects"].get(match.matched_object),
                                "delta_e": None if match.delta_e is None else round(match.delta_e, 1),
                            }
                            for match in matches
                        ]
                    )
            runs.append(run)
    return runs
