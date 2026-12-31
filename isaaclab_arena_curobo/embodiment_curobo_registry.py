# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Registry of cuRobo descriptions keyed by robot family or embodiment variant."""

from __future__ import annotations

from typing import TYPE_CHECKING

from isaaclab_arena_curobo.curobo_embodiment_cfg import CuroboEmbodimentCfg

if TYPE_CHECKING:
    from isaaclab_arena.embodiments.embodiment_base import EmbodimentBase

_CUROBO_EMBODIMENT_CFGS: dict[str, CuroboEmbodimentCfg] = {}


def register_curobo_cfg(embodiment_name: str, cfg: CuroboEmbodimentCfg) -> None:
    """Register a cuRobo config under an embodiment name, erroring on a duplicate key."""
    assert (
        embodiment_name not in _CUROBO_EMBODIMENT_CFGS
    ), f"A cuRobo config is already registered for embodiment '{embodiment_name}'."
    _CUROBO_EMBODIMENT_CFGS[embodiment_name] = cfg


def get_curobo_cfg_by_name(embodiment_name: str) -> CuroboEmbodimentCfg:
    """Return the cuRobo config registered under an exact embodiment name."""
    cfg = _CUROBO_EMBODIMENT_CFGS.get(embodiment_name)
    assert cfg is not None, (
        f"No cuRobo config registered for '{embodiment_name}'. Register one via register_curobo_cfg(...). "
        f"Known: {sorted(_CUROBO_EMBODIMENT_CFGS)}."
    )
    return cfg


def get_embodiment_curobo_cfg(embodiment: EmbodimentBase) -> CuroboEmbodimentCfg:
    """Return the cuRobo config registered for an embodiment's robot family.

    A variant inherits its robot family configuration unless it registers its own override.
    """
    # Each class contributes the ``registry_name`` defined on it directly (not inherited), most-derived first.
    for cls in type(embodiment).__mro__:
        cfg = _CUROBO_EMBODIMENT_CFGS.get(cls.__dict__.get("registry_name"))
        if cfg is not None:
            return cfg
    raise AssertionError(
        f"No cuRobo config registered for embodiment '{embodiment.name}' or its robot family. "
        f"Register one via register_curobo_cfg(...). Known: {sorted(_CUROBO_EMBODIMENT_CFGS)}."
    )
