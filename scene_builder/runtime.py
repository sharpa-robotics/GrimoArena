# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Owner-thread scene access and explicit reset requests for host applications."""

from copy import deepcopy
from threading import get_ident

from scene_builder.snapshot import capture_scene_snapshot
from sharpa_d01.backends.usd_actuators import run_usd_actuators


class SceneRuntime:
    """Expose scene state and stage a reset without advancing physics or invoking policy code."""

    def __init__(self, env):
        self.env = env
        self._owner = get_ident()
        self._pending = None

    def describe(self, env_ids=None):
        assert get_ident() == self._owner, "Read scene snapshots on the simulation owner thread"
        return capture_scene_snapshot(self.env, env_ids)

    def request_reset(self, scene_cfg=None, *, seed=None, env_ids=None):
        """Stage one request; changed definitions or seeds require host rebuilding at the episode boundary."""
        assert get_ident() == self._owner, "Submit through the host bridge from other threads"
        assert self._pending is None, "A scene reset request is already pending"
        self._pending = dict(scene_cfg=deepcopy(scene_cfg), seed=seed, env_ids=env_ids)

    def take_reset_request(self):
        """Transfer the pending request to the host that owns environment construction and recording."""
        assert get_ident() == self._owner, "Consume reset requests on the simulation owner thread"
        request, self._pending = self._pending, None
        return request


def initialize_scene_runtime(env, env_ids):
    """Attach lightweight scene access after the normal environment startup."""
    env.d01_scene_runtime = SceneRuntime(env)
    run_usd_actuators(env)
    if env.cfg.d01_scene_metadata["scene"].get("contact_materials"):
        from sharpa_d01.backends.contact_material import ContactMaterials

        # D01 success terms read d01_contact_materials; recording and bridge code read scene_contact_materials.
        env.d01_contact_materials = env.scene_contact_materials = ContactMaterials(env)
    if env.cfg.d01_scene_metadata["scene"].get("env_materials"):
        from sharpa_d01.backends.env_material import bind_env_materials

        bind_env_materials(env, env.cfg.d01_scene_metadata["scene"]["env_materials"])
