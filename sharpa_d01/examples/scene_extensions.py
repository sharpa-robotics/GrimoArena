# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Small adapters for generated layouts and policies that own disjoint action columns."""

import json
from dataclasses import asdict
from pathlib import Path

from isaaclab_arena.policy.policy_base import PolicyBase, PolicyCfg
from scene_builder.config import scene_config_from_graph


def write_generated_layout(graph, asset_catalog, destination):
    """Validate an Arena graph against a supplied catalog and save a D01 scene JSON."""
    scene = scene_config_from_graph(graph, asset_catalog)
    destination = Path(destination)
    destination.write_text(json.dumps(asdict(scene), indent=2) + "\n")
    return destination


class SplitActionPolicy(PolicyBase):
    """Let existing policies own disjoint action columns; unassigned columns retain the baseline policy."""

    def __init__(self, baseline: PolicyBase, parts: list[tuple[list[int], PolicyBase]]):
        super().__init__(PolicyCfg())
        columns = [index for indices, _ in parts for index in indices]
        assert all(type(index) is int and index >= 0 for index in columns), "Invalid action columns"
        assert len(columns) == len(set(columns)), "Agents must have disjoint action ownership"
        self.baseline, self.parts = baseline, parts

    def get_action(self, env, observation):
        action = self.baseline.get_action(env, observation).clone()
        for indices, policy in self.parts:
            proposed = policy.get_action(env, observation)
            assert proposed.shape == action.shape, "Each policy returns the existing full action format"
            action[:, indices] = proposed[:, indices]
        return action

    def reset(self, env_ids=None):
        self.baseline.reset(env_ids)
        for _, policy in self.parts:
            policy.reset(env_ids)

    def close(self):
        self.baseline.close()
        for _, policy in self.parts:
            policy.close()
