# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Check chassis protection evidence and explicit reset recovery in native physics."""

import argparse
import numpy as np
import torch
from types import SimpleNamespace
from unittest.mock import patch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene_config", default="projects/grimo/scenes/T13_hang_hanger.json")
    args = parser.parse_args()
    from sharpa_d01.interface.simulator_interface import ControlFaultError, D01SimulatorInterface
    from sharpa_d01.runtime import launch_d01

    launch = SimpleNamespace(
        viz="none",
        window_width=800,
        window_height=600,
        robot_config=None,
        robot_usd=None,
        device="cuda:0",
        num_envs=1,
        env_spacing=10.0,
        seed=42,
        chassis_control=True,
        enable_cameras=False,
        enable_tactile=True,
        scene_config=args.scene_config,
    )
    with launch_d01(launch) as env:
        env.reset()
        simulator = D01SimulatorInterface(env)
        base = env.unwrapped
        chassis = base.d01_chassis
        command = torch.zeros((1, 3), device=chassis.device)
        for cycle in range(3):
            simulator.reset()
            episode = base.get_episode_index(0)
            assert torch.isfinite(chassis.feedback()).all()
            assert chassis.time[0] == 0 and chassis.enabled[0] == 0
            command[0, 2] = 0.15
            for _ in range(30):
                chassis.submit(command)
                simulator.step()
            assert base.get_episode_index(0) == episode

            # Fault the first substep only; the trace must retain it even though
            # later feedback is healthy and the native status remains latched.
            feedback = chassis.feedback
            calls = 0

            def invalid_feedback():
                nonlocal calls
                value = feedback()
                if calls == 0:
                    value[0, 0] = float("nan")
                calls += 1
                return value

            fault_step = base.common_step_counter + 1
            with patch.object(chassis, "feedback", side_effect=invalid_feedback):
                try:
                    simulator.step()
                except ControlFaultError as error:
                    assert "Chassis control fault -1" in str(error), error
                else:
                    raise AssertionError("Invalid chassis feedback did not stop control")
            assert base.get_episode_index(0) == episode, "Protection must preserve the faulted episode"
            assert chassis.status[0] == -1
            assert chassis.output[0, 4:].abs().max() == 0
            path = chassis.fault_trace.directory / f"episode_{episode + 1}_step_{fault_step}.npz"
            with np.load(path, allow_pickle=False) as data:
                assert np.isnan(data["feedback"][:, 0, 0]).any()
                assert data["status"][-1, 0] == -1
            simulator.reset()
            assert base.get_episode_index(0) == episode + 1
            assert chassis.status[0] == 0 and chassis.time[0] == 0
            command.zero_()
            for _ in range(30):
                chassis.submit(command)
                simulator.step()
            assert torch.isfinite(base.scene["robot"].data.joint_pos.torch).all()
            assert chassis.status[0] == 0
            print(
                f"D01_CHASSIS_FAULT_RECOVERY cycle={cycle} passed trace={path}",
                flush=True,
            )


if __name__ == "__main__":
    main()
