# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Bounded D01 native processing checks in a fresh simulation process."""

import argparse
import json
import math
import torch
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from sharpa_d01.runtime import launch_d01


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num_envs", type=int, default=2)
    parser.add_argument("--control_backend", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--control_processing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--control_command_guard", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--outer_hz", type=int, choices=(1, 5, 10, 20, 30, 60), default=60)
    cli = parser.parse_args()
    args = SimpleNamespace(
        viz="none",
        window_width=800,
        window_height=600,
        robot_config=None,
        robot_usd=None,
        scene_config=None,
        device="cuda:0",
        num_envs=cli.num_envs,
        env_spacing=10.0,
        seed=42,
        control_processing=cli.control_processing,
        control_command_guard=cli.control_command_guard,
        control_backend=cli.control_backend,
    )
    with ExitStack() as stack:
        from sharpa_d01.config import robot_config_path

        directory = Path(stack.enter_context(TemporaryDirectory()))
        source = robot_config_path()
        config = json.loads(source.read_text())
        config["robot_usd"] = str((source.parent / config["robot_usd"]).resolve())
        config["physics"]["decimation"] = round(1 / config["physics"]["dt"] / cli.outer_hz)
        args.robot_config = str(directory / "robot.json")
        Path(args.robot_config).write_text(json.dumps(config))
        env = stack.enter_context(launch_d01(args))
        env.reset()
        base = env.unwrapped
        robot = base.scene["robot"]
        term = base.action_manager.get_term("joint_positions")
        q = robot.data.joint_pos.torch[:, term._joint_ids].clone()
        action = torch.cat((q, torch.zeros(cli.num_envs, 4, device=base.device)), dim=1)
        action[:, 8] += 0.03
        if not cli.control_processing:
            env.step(action)
            torch.testing.assert_close(term.processed_actions, action[:, :75])
            assert term.processor is None
        else:
            assert term.processor.optimized
            assert term.processor.command_guard == cli.control_command_guard
            assert term.processor.command_period == base.step_dt
            assert term.processor.control_period == 0.001
            assert abs(term.processor.step_period - 1 / cli.outer_hz) < 1e-9
            saw_velocity = False
            with patch.object(term.processor, "step", wraps=term.processor.step) as ticks:
                for _ in range(5):
                    env.step(action)
                    saw_velocity |= bool(torch.any(term._velocity[:, :22] != 0))
                assert ticks.call_count == 5
                before = ticks.call_count
                term.apply_actions()
                term.apply_actions()
                assert ticks.call_count == before
            assert torch.all(term.status >= 0), term.status
            torch.testing.assert_close(term.processed_actions[:, 66:], action[:, 66:75])
            torch.testing.assert_close(term._velocity[:, 66:], torch.zeros_like(term._velocity[:, 66:]))
            if cli.outer_hz >= 20:
                assert saw_velocity
            else:
                # Short moves can settle entirely inside a low-rate interval;
                # its final velocity is correctly zero at the observation.
                torch.testing.assert_close(term.processed_actions[:, 8], action[:, 8], rtol=0, atol=1e-5)
            assert torch.any(term._feedforward[:, 8:22] != 0)
            torch.testing.assert_close(robot.data.joint_pos_target.torch[:, term._joint_ids], term.processed_actions)
            torch.testing.assert_close(robot.data.joint_vel_target.torch[:, term._joint_ids], term._velocity)
            torch.testing.assert_close(robot.data.joint_effort_target.torch[:, term._joint_ids], term._feedforward)
            # Physical state moved with the unchanged implicit PD gains and native references.
            assert torch.any(robot.data.joint_pos.torch[:, term._joint_ids][:, :22] != q[:, :22])
            # Exercise a continuous input stream after restoring Platform limits.
            for frame in range(60):
                action[:, 8] = q[:, 8] + 0.03 + 0.08 * math.sin(frame * base.step_dt * 2)
                env.step(action)
                assert torch.all(term.last_step_status >= 0), term.last_step_status
                assert torch.all((term.status & 0x6) == 0), term.status
            # Rollouts may create processed action tensors in inference mode,
            # while explicit partial resets run after the rollout context exits.
            with torch.inference_mode():
                env.step(action)
            base._reset_idx(torch.tensor([0], device=base.device))
            if cli.num_envs == 1:
                from sharpa_d01.interface.simulator_interface import D01SimulatorInterface

                interface = D01SimulatorInterface(env)
                # Raw targets reach the native processor, including a target outside USD limits.
                interface.send_targets({"left_arm": [100.0] + [0.0] * 6})
                actions, targets = interface.build_step_actions()
                assert actions[0, 8] == 100.0
                assert targets["left_arm"][0] == 100.0
                assert term._command_masks[0].tolist() == [[0, 1, 0, 0, 0]]
                submitted = interface.step()
                assert term.status[0] >= 0
                assert bool(term.status[0].item() & 2) == cli.control_command_guard
                assert submitted["left_arm"][0] == 100.0
                # Explicit env.step(build_step_actions()) also consumes arrivals once.
                next_actions, _ = interface.build_step_actions()
                assert not torch.any(term._command_masks[0])
                env.step(next_actions)
            else:
                original_step = term.processor.step
                emitted = []

                def capture(*args, **kwargs):
                    result = original_step(*args, **kwargs)
                    emitted.append(tuple(value.clone() for value in result))
                    return result

                bad = action.clone()
                bad[0, 8] = float("nan")
                with patch.object(term.processor, "step", side_effect=capture):
                    _, _, terminated, _, _ = env.step(bad)
                assert terminated[0] and not terminated[1]
                assert emitted[0][3][0] < 0 and emitted[0][3][1] >= 0
                torch.testing.assert_close(term.last_step_status, emitted[0][3].to(term.last_step_status.device))
                assert torch.isfinite(term.processed_actions).all()
                other = term.processor.position[1].clone()
                base._reset_idx(torch.tensor([0], device=base.device))
                assert term.status[0] == 0
                assert torch.all(term._velocity[0] == 0) and torch.all(term._feedforward[0] == 0)
                assert torch.all(term.processor.velocity[0] == 0) and torch.all(term.processor.feedforward[0] == 0)
                torch.testing.assert_close(term.processor.position[1], other)
        print(
            json.dumps({
                "control_runtime": "passed",
                "num_envs": cli.num_envs,
                "backend": cli.control_backend,
                "enabled": cli.control_processing,
                "control_command_guard": cli.control_command_guard,
                "outer_hz": cli.outer_hz,
            })
        )


if __name__ == "__main__":
    main()
