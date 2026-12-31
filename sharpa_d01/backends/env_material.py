# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Bind materials to prims of single environments, which the renderer otherwise copies from the first one."""


def bind_env_materials(env, env_materials):
    """Bind each environment's materials in every renderer of the environment, once its stage is loaded.

    OVRTX copies environment 0 to the others when it loads the stage, so differing USD bindings would be lost. The
    bindings hold until the environment is rebuilt; episode resets keep them.

    Args:
        env: Environment whose sensors are initialized.
        env_materials: Per environment, the material bound to each prim, both as ``<asset>/<prim>``.
    """
    assert len(env_materials) == env.num_envs, f"{len(env_materials)} env_materials for {env.num_envs} environments"
    for _, renderer in env.sim.render_context._renderer_entries:
        assert hasattr(renderer, "_use_ovstage"), f"env_materials needs OVRTX, not {type(renderer).__name__}"
        assert renderer._initialized_scene and not renderer._use_ovstage, "env_materials needs OVRTX's own loaded stage"
        for env_path, bindings in zip(renderer.scene.clone_env_paths, env_materials, strict=True):
            if bindings:
                renderer.backend.renderer.write_array_attribute(
                    [f"{env_path}/{prim_path}" for prim_path in bindings],
                    "material:binding",
                    [[f"{env_path}/{material_path}"] for material_path in bindings.values()],
                )
