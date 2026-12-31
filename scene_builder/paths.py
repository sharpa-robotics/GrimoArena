# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""File references of D01 scene configurations."""

from __future__ import annotations

import copy
from pathlib import Path


def scene_with_absolute_paths(scene: dict, directory: Path) -> dict:
    """Return a copy of a scene whose file references no longer depend on the scene file's directory."""
    scene = copy.deepcopy(scene)

    def absolute(value: str) -> str:
        path = Path(value).expanduser()
        return str(path if path.is_absolute() else (directory / path).resolve())

    for asset in scene["assets"]:
        if asset.get("parent_id") is None and asset.get("usd_path"):
            asset["usd_path"] = absolute(asset["usd_path"])
        if asset.get("material", {}).get("mdl_path"):
            asset["material"]["mdl_path"] = absolute(asset["material"]["mdl_path"])
    if scene.get("dependency_search_paths"):
        scene["dependency_search_paths"] = [absolute(value) for value in scene["dependency_search_paths"]]
    if scene["light"].get("texture_file"):
        scene["light"]["texture_file"] = absolute(scene["light"]["texture_file"])
    for target in scene.get("randomization", {}).get("appearance", {}).values():
        for material in target.get("materials", []):
            if material.get("mdl_path"):
                material["mdl_path"] = absolute(material["mdl_path"])
    if scene.get("randomization", {}).get("light", {}).get("texture_files"):
        light = scene["randomization"]["light"]
        light["texture_files"] = [absolute(value) for value in light["texture_files"]]
    return scene
