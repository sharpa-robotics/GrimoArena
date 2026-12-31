# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Capture actual scene appearance alongside Arena's existing motion and sample records."""

from copy import deepcopy

from scene_builder.config import RIGID_BODY_TYPES


def _json_value(value):
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, dict):
        return {k: _json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(v) for v in value]
    return value


def capture_scene_snapshot(env, env_ids=None):
    """Return independent environment snapshots without duplicating per-step motion state."""
    from isaaclab_arena.variations.variation_base import variation_stream_seed

    base = env.unwrapped
    metadata = base.cfg.d01_scene_metadata
    ids = range(base.num_envs) if env_ids is None else [int(i) for i in env_ids]
    snapshots = []
    for env_id in ids:
        if not 0 <= env_id < base.num_envs:
            raise ValueError(f"Invalid environment ID: {env_id}")
        scene = deepcopy(metadata["scene"])
        episode_idx = base.get_episode_index(env_id)
        records = base.variation_recorder
        samples = (
            {}
            if records is None
            else {
                key: _json_value(record.sample_for_episode(env_id, episode_idx))
                for key, record in records.records.items()
            }
        )
        for item in scene["assets"]:
            if not item["enabled"]:
                continue
            if item["type"] not in RIGID_BODY_TYPES:
                T_E_O = base.arena_world.get_snapshot_pose_e(item["name"], env_id)
                item["t_E_O"] = T_E_O[:3]
                item["q_E_O"] = [T_E_O[6], *T_E_O[3:6]]
            selected = samples.get(f'{item["name"]}.material_resource')
            if selected is not None:
                item["material"] = selected
        materials = {}
        for target, name in metadata["material_names"].items():
            material = base.scene[name]
            materials[target] = {key: value[env_id].detach().cpu().tolist() for key, value in material.data.items()}
        if scene["light"]["enabled"]:
            spawn = base.cfg.scene.light.spawn
            scene["light"].update(
                intensity=spawn.intensity,
                color=list(spawn.color),
                texture_file=spawn.texture_file or "",
            )
        placement = None
        if records is not None and records.placement_record is not None:
            placement = _json_value(records.placement_record.sample_for_episode(env_id, episode_idx))
        spec = scene["randomization"]
        randomization = {
            "enabled": spec["enabled"],
            "seed": spec["seed"],
            "placement_mode": spec["placement_mode"],
            "env_id": env_id,
            "reset_epoch": episode_idx + 1,
        }
        if "scene_seed" in metadata:
            randomization["scene_seed"] = metadata["scene_seed"]
        direct = samples.get("sharpa_d01.direct_placement")
        if direct is not None:
            if isinstance(direct.get("poses_xyzw"), dict):
                randomization.update(direct)
                # Keep the pose-only scene snapshot field readable by existing clients.
                samples["sharpa_d01.direct_placement"] = direct["poses_xyzw"]
            else:
                randomization["poses_xyzw"] = direct
        if placement is not None:
            randomization["layout"] = placement
        other_samples = {
            key: value for key, value in samples.items() if key != "sharpa_d01.direct_placement" and value is not None
        }
        if other_samples:
            randomization["variations"] = {
                key: {
                    "value": value,
                    "seed": (
                        variation_stream_seed(base.cfg.seed, key) if base.variation_replay_scheduler is None else None
                    ),
                }
                for key, value in other_samples.items()
            }
        snapshots.append(
            dict(
                version=1,
                env_id=env_id,
                reset_epoch=episode_idx + 1,
                scene=scene,
                materials=materials,
                samples=samples,
                randomization_sample=randomization,
                placement=placement,
            )
        )
    return snapshots


def restore_material_snapshot(env, snapshot, env_id):
    """Restore recorded numeric values through the same renderer writer used by variations."""
    if not snapshot.get("materials"):
        return
    import torch

    from isaaclab.assets import VisualMaterial

    base = env.unwrapped
    for target, values in snapshot.get("materials", {}).items():
        name = base.cfg.d01_scene_metadata["material_names"][target]
        channels = {
            key: torch.tensor([[value]], dtype=torch.float32, device=base.device) for key, value in values.items()
        }
        VisualMaterial.write_channels(
            [base.scene[name]],
            channels,
            torch.tensor([env_id], dtype=torch.int32, device=base.device),
        )


def show_replay_scenery(assets: list[dict]) -> list[str]:
    """Apply each scene asset's ``visible_in_replay`` in place, as replay export renders the scene.

    Assets disabled during capture but visible in replay become static visual scenery without physics.

    Args:
        assets: Scene asset dictionaries, modified in place.

    Returns:
        Names of the assets added as scenery.
    """
    supplemental = []
    for item in assets:
        visible = item.get("visible_in_replay")
        if visible is None:
            continue
        item["visible"] = visible
        if visible and not item.get("enabled", True):
            item["enabled"] = True
            item["replay_visual_only"] = True
            item["collision_enabled"] = False
            supplemental.append(item["name"])
    return supplemental


def prepare_replay_snapshot(snapshot, *, mode, seed, variant_id, recording_id, appearance_rules=None):
    """Return a copy with one deterministic appearance draw, independent of replay batch composition."""
    import hashlib
    import torch

    from isaaclab_arena.variations.choice_sampler import ChoiceSampler
    from isaaclab_arena.variations.uniform_sampler import UniformSampler
    from scene_builder.config import RandomizationCfg

    result = deepcopy(snapshot)
    actual = deepcopy(snapshot.get("scene_state", {"scene": snapshot["scene"], "materials": {}}))
    if mode not in ("random", "recorded"):
        raise ValueError("appearance must be random or recorded")
    supplemental = show_replay_scenery(actual["scene"]["assets"])
    # Earlier traces stored the same profile beside the scene, rather than inside it.
    spec = actual["scene"].get("randomization", actual.get("randomization", {}))
    if mode == "random" and appearance_rules is not None:
        spec = appearance_rules
    spec = RandomizationCfg(**spec)
    appearance_draws = {}

    def sample(key, *, choices=None, bounds=None):
        digest = hashlib.sha256(f"{seed}:{recording_id}:{variant_id}:{key}".encode()).digest()
        generator = torch.Generator().manual_seed(int.from_bytes(digest[:8], "little") % (2**63))
        sampler = ChoiceSampler() if choices is not None else UniformSampler([bounds[0]], [bounds[1]])
        sampler.set_generator(generator)
        value = sampler.sample(1, choices=choices)[0] if choices is not None else float(sampler.sample(1)[0, 0])
        appearance_draws[key] = {"seed": generator.initial_seed(), "value": value}
        return value

    # enabled controls online reset sampling; replay selects its own appearance mode.
    if mode == "random":
        assets = {item["name"]: item for item in actual["scene"]["assets"] if item["enabled"]}
        for target, cfg in spec.appearance.items():
            if not cfg.enabled:
                continue
            if target not in assets or not assets[target].get("material_paths"):
                raise ValueError(f"Replay appearance target {target} has no declared material_paths")
            item = assets[target]
            if cfg.materials:
                item["material"] = deepcopy(sample(target + ".resource", choices=cfg.materials))
                if item["material"].get("mdl_path"):
                    actual["materials"].pop(target, None)
                else:
                    actual["materials"][target] = {
                        "color": item["material"].get("color", [0.18, 0.18, 0.18]),
                        "roughness": item["material"].get("roughness", 0.5),
                        "metallic": item["material"].get("metallic", 0.0),
                    }
            for channel in ("color", "roughness", "metallic"):
                values = cfg.color_rgb if channel == "color" else getattr(cfg, channel)
                if values:
                    if item.get("material", {}).get("mdl_path"):
                        raise ValueError("Numeric replay channels require a declared numeric surface material")
                    actual["materials"].setdefault(target, {})[channel] = sample(
                        target + "." + channel,
                        **({"choices": values} if channel == "color" else {"bounds": values}),
                    )
        light = actual["scene"]["light"]
        if spec.light and not light["enabled"]:
            raise ValueError("Cannot vary a disabled replay light")
        if "intensity" in spec.light:
            light["intensity"] = sample("light.intensity", bounds=spec.light["intensity"])
        if spec.light.get("color_rgb"):
            light["color"] = sample("light.color", choices=spec.light["color_rgb"])
        if spec.light.get("texture_files"):
            light["texture_file"] = sample("light.hdr", choices=spec.light["texture_files"])
    # Recorded motion owns all dynamic poses. Never solve or reset a layout during state replay.
    actual["scene"].pop("randomization", None)
    actual.pop("randomization", None)
    actual["scene"]["relations"] = []
    actual["scene"]["object_references"] = []
    result["replay_scene_state"] = actual
    result["replay_appearance"] = {
        "mode": mode,
        "seed": seed,
        "variant_id": variant_id,
        "recorded_appearance_available": "scene_state" in snapshot,
        "sampled_channels": list(appearance_draws),
        "samples": appearance_draws,
        "supplemental_objects": supplemental,
    }
    return result


def replay_build_key(snapshot):
    """Keep build resources/static geometry in the key, excluding per-environment numeric samples."""
    import json

    build = deepcopy(snapshot)
    actual = build.pop("replay_scene_state", None)
    build.pop("scene_state", None)
    build.pop("replay_appearance", None)
    if actual is not None:
        build["scene"] = actual["scene"]
        # VisualMaterial.reset() retains its current values. Only channels explicitly
        # written for the same target before every trajectory can vary between slots.
        build["replay_material_channels"] = {
            target: sorted(values) for target, values in actual.get("materials", {}).items()
        }
    for asset in build.get("scene", {}).get("assets", []):
        material = asset.get("material", {})
        if asset.get("material_paths") and not material.get("mdl_path"):
            if actual is None:
                asset["material"] = {}
            elif not build["scene"].get("contact_materials"):
                # Contact-driven shaders capture the authored defaults at construction
                # and can reapply them at any frame, even after restoring a numeric sample.
                restored = build["replay_material_channels"].get(asset["name"], ())
                asset["material"] = {key: value for key, value in material.items() if key not in restored}
    return json.dumps(build, sort_keys=True)
