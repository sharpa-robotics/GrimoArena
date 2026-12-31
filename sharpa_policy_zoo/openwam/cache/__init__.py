# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""D01 OpenWAM cache utilities."""


def same_contract(saved, current):
    """Accept known loader-only revisions when all effective data settings and inputs match."""
    if saved == current:
        return True
    old_hash = "00c5f530f6054b5b2168f2a8fda0995f79c276562443c382f53413f450d0ddde"
    moved_hash = "fcdbea021cf81a0e317402fff419e2f7ed851662d4cc5dcff40ba71366e856ab"
    saved_code = saved["code"].copy()
    if saved_code["preprocess.py"] == old_hash and current["code"]["preprocess.py"] == moved_hash:
        saved_code["preprocess.py"] = moved_hash
    # These revisions only moved config defaults or ignored the training section.
    loader_versions = {
        "10bcd2e63a165441c84f96980730a4d432be8db56d3662fdd6346d188259fbc5",
        "6535377fb3595ca879b03914c4dbd551c8c4619b506977ecfe5659a3019f571a",
        "d0d34930cc2a7c57ded4c544e3d78210fe6523104b16ded6de6b57221a1e30a9",
    }
    if saved_code["data.py"] in loader_versions and current["code"]["data.py"] in loader_versions:
        saved_code["data.py"] = current["code"]["data.py"]
    return {**saved, "code": saved_code} == current
