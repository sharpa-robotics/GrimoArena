# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Run the actuators authored in the scene's USD, such as door magnets."""


def run_usd_actuators(env) -> None:
    """Apply the scene's USD actuators on every physics step.

    Isaac Lab's own actuator path also moves the whole decimation loop into one physics call, which would
    change how often D01 updates its robot commands.

    Args:
        env: Base environment whose simulation has started.
    """
    backend = env.sim.backend_manager.backend
    if not backend.model.actuators:
        return
    from isaaclab.actuators.newton import NewtonActuatorAdapter

    num_envs = backend.model.world_count
    adapter = NewtonActuatorAdapter(
        actuators=list(backend.model.actuators),
        num_envs=num_envs,
        num_joints=backend.model.joint_dof_count // num_envs,
        dof_offset=0,
        device=str(backend.device),
    )
    adapter.finalize(backend.control)
    assert adapter.is_all_graphable, "USD actuators must support CUDA graph capture"

    def apply_efforts():
        adapter.step(backend.state_0, backend.control, backend.dt, swap_state=False)

    env.sim.backend_manager.register_post_actuator_callback(apply_efforts)
    backend.invalidate_graph()
