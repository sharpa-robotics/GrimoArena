# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Select Grimo layouts and bound the number of environments without changing their sampled scenes."""

import copy
import json
from pathlib import Path

from projects.grimo.evaluation.eval_setting import layouts_per_variant, load_setting
from projects.grimo.evaluation.grimo_eval import setting_experiment

SETTING = "grimo24_v1"


def evaluation_scope(conditions, layouts, num_envs):
    """Validate an agent evaluation scope before creating an output directory."""
    setting = load_setting(SETTING)
    available = setting["conditions"]
    names = sorted(available) if conditions is None else [c.strip().upper() for c in conditions.split(",")]
    if len(set(names)) != len(names) or not set(names) <= available.keys():
        raise ValueError(f"Specify unique comma-separated conditions from {','.join(sorted(available))}")
    count = setting["layouts"] if layouts is None else layouts
    if not 1 <= count <= setting["layouts"]:
        raise ValueError(f"--layouts must be between 1 and {setting['layouts']}")
    if num_envs < 1:
        raise ValueError("--num-envs must be positive")
    return names, count


def agent_experiment(*, conditions, layouts, num_envs, layout_index=None, rua_limit=None, **kwargs):
    """Generate complete IL variants, then select or split them for the requested agent runs."""
    width = layouts_per_variant(load_setting(SETTING)) if set(conditions) - {"A"} else 1
    planned = (layouts + width - 1) // width * width
    # RUA launches independent Arena processes so one policy budget can end just its own episode.
    cap = 1 if rua_limit is not None else num_envs
    experiment, record = setting_experiment(SETTING, conditions, planned, layouts_per_run=cap, **kwargs)
    record["num_envs"] = num_envs
    record["robot_config"] = kwargs.get("robot_config", "")
    runs, episodes = {}, {}
    for group, info in record["runs"].items():
        indices = info["layouts"]
        if layout_index is not None and layout_index not in indices:
            continue
        if indices[0] >= layouts:
            continue
        template = experiment["runs"][group]
        if rua_limit is None and len(indices) <= cap and indices[-1] < layouts and layout_index is None:
            runs[group], episodes[group] = template, info
            continue
        source = Path(info["scene_config"])
        scene = json.loads(source.read_text())
        if rua_limit is not None:
            scene["task"]["episode_length_s"] = rua_limit
        for first in range(0, len(indices), cap):
            if indices[first] >= layouts:
                break
            part = slice(first, first + min(cap, layouts - indices[first]))
            subset = indices[part]
            if layout_index is not None and layout_index not in subset:
                continue
            name = f"{info['task']}_{info['condition']}_l{subset[0]:02d}"
            if len(subset) > 1:
                name += f"-{subset[-1]:02d}"
            path = source.with_name(name + ".json")
            episode = dict(info, scene_config=str(path))
            if rua_limit is not None:
                episode.update(task_limit_s=info["episode_length_s"], episode_length_s=rua_limit)
            for key in ("layouts", "seeds", "layout_surfaces"):
                if key in info:
                    episode[key] = info[key][part]
            derived = dict(scene, randomization=dict(scene["randomization"], seed=episode["seeds"][0]))
            if "env_materials" in scene:
                derived["env_materials"] = scene["env_materials"][part]
            path.write_text(json.dumps(derived, indent=2) + "\n")
            run = copy.deepcopy(template)
            run["environment"]["scene_config"] = str(path)
            run["environment_builder"]["num_envs"] = len(subset)
            run["rollout_limit"]["num_episodes"] = len(subset)
            run["policy"]["episode_stems"] = run["policy"]["episode_stems"][part]
            runs[name], episodes[name] = run, episode
    experiment["runs"] = runs
    record["runs"] = episodes
    return experiment, record
