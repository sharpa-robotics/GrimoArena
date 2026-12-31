# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0


"""Chassis CPU/CUDA parity, independent clocks, expiry and reset isolation."""

import torch
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sharpa_d01.control.native_sdk.chassis import ChassisProcessor

DIRECTORY = Path(__file__).parents[1] / "control/native_sdk"


class ChassisTests(unittest.TestCase):
    def processor(self, n=4, device="cpu"):
        processor = ChassisProcessor(DIRECTORY, n, device)
        self.addCleanup(processor.close)
        return processor

    def advance(self, processor, command, feedback, fresh, enabled, time, dt=0.005):
        values = [x.to(processor.device).contiguous() for x in (command, feedback, fresh, enabled, time)]
        return tuple(x.cpu().clone() for x in processor.advance(*values, dt))

    def initial(self, n=4):
        feedback = torch.zeros(n, 9)
        feedback[:, 8] = 0.357
        return (
            torch.zeros(n, 3),
            feedback,
            torch.ones(n, dtype=torch.uint8),
            torch.ones(n, dtype=torch.uint8),
            torch.zeros(n, dtype=torch.float64),
        )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_parallel_trace_matches_cpu_and_independent_instances(self):
        cpu, gpu = self.processor(), self.processor(device="cuda")
        single = [self.processor(1) for _ in range(4)]
        command, feedback, fresh, enabled, time = self.initial()
        for step in range(350):
            if step % 25 == 0:
                command[:] = torch.tensor([[0.4, 0, 0], [0, 0.3, 0], [-0.2, 0.1, 0.7], [0, 0, -0.8]])
                command *= (-1) ** (step // 100)
            fresh[:] = int(step % 4 == 0)
            fresh[2] = int(step < 100 and step % 4 == 0)
            enabled[3] = int(step < 150)
            if step == 200:
                mask = torch.tensor([0, 1, 0, 0], dtype=torch.uint8)
                cpu.reset(mask)
                gpu.reset(mask.cuda())
                single[1].reset(torch.ones(1, dtype=torch.uint8))
                time[1] = 0
                feedback[1, :8] = 0
            expected, status = self.advance(cpu, command, feedback, fresh, enabled, time)
            actual, gpu_status = self.advance(gpu, command, feedback, fresh, enabled, time)
            torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-6)
            torch.testing.assert_close(gpu_status, status)
            for row, processor in enumerate(single):
                output, row_status = self.advance(
                    processor, *(x[row : row + 1] for x in (command, feedback, fresh, enabled, time))
                )
                torch.testing.assert_close(output[0], expected[row], atol=0, rtol=0)
                self.assertEqual(row_status.item(), status[row].item())
            # Imperfect tracking exposes alignment gates and hysteresis; widths vary independently.
            feedback[:, :8] += (expected - feedback[:, :8]) * 0.13
            feedback[:, 8] = torch.tensor([0.357, 0.39, 0.44, 0.477])
            time += 0.005
        self.assertEqual(status.tolist(), [0, 0, 1, 2])
        torch.testing.assert_close(expected[2:, 4:], torch.zeros(2, 4), atol=1e-6, rtol=0)

    def test_chassis_feedback_and_steering_follow_live_joint_data(self):
        import warp as wp
        from isaaclab.utils.warp import ProxyArray

        from sharpa_d01.control.chassis import D01ChassisController
        from sharpa_d01.robot.joints import WHEEL_JOINTS

        wp.init()
        backends = [("cpu", "cpu")]
        if torch.cuda.is_available():
            backends.extend([("cuda:0", "cuda"), ("cuda:0", "cpu")])
        for device, backend in backends:
            with self.subTest(device=device, backend=backend):
                q = torch.arange(38, dtype=torch.float32, device=device).reshape(2, 19) / 100
                dq = q.flip([1]) * 5
                lo, hi = torch.full_like(q, -0.4), torch.full_like(q, 0.5)
                steer = [17, 6, 9, 2]
                wheels = [11, 3, 8, 1]
                sliders = [14, 18, 12, 4]
                joint_groups = {
                    tuple(f"chassis_steer_joint_{i}" for i in range(1, 5)): steer,
                    tuple(WHEEL_JOINTS): wheels,
                    tuple(f"chassis_slider_joint_{i}" for i in range(1, 5)): sliders,
                }

                def find(names, **kwargs):
                    ids = torch.tensor(joint_groups[tuple(names)], dtype=torch.int32, device=device)
                    return ProxyArray(wp.from_torch(ids)), names

                def proxy(tensor):
                    return ProxyArray(wp.from_torch(tensor))

                data = SimpleNamespace(
                    joint_pos=proxy(q),
                    joint_vel=proxy(dq),
                    joint_pos_limits_lower=proxy(lo),
                    joint_pos_limits_upper=proxy(hi),
                )
                targets = Mock()
                robot = SimpleNamespace(
                    data=data,
                    device=device,
                    find_joints=find,
                    actuators=SimpleNamespace(target_command=targets),
                )
                env = SimpleNamespace(
                    scene={"robot": robot},
                    num_envs=2,
                    device=device,
                    physics_dt=1 / 240,
                )
                controller = D01ChassisController(env, backend)
                self.addCleanup(controller.close)
                controller.processor.advance = Mock()
                controller.output.copy_(torch.arange(16, device=device).reshape(2, 8) - 4)
                original = controller.feedback()
                expected = torch.cat(
                    (
                        -q[:, steer],
                        dq[:, wheels],
                        0.357 + 0.5 * q[:, sliders].sum(1, keepdim=True),
                    ),
                    1,
                )
                q.add_(0.1)
                torch.testing.assert_close(original, expected.to(controller.device))
                if device != "cpu":
                    stream = torch.cuda.Stream(device=device)
                    stream.wait_stream(torch.cuda.current_stream(device))
                    with torch.cuda.stream(stream):
                        dq.add_(0.25)
                        feedback = controller.feedback()
                        torch.testing.assert_close(feedback[:, 4:8], dq[:, wheels].to(controller.device))
                    torch.cuda.current_stream(device).wait_stream(stream)
                    # Run the simulator on a nonblocking stream while control stays on Torch's default.
                    simulator_stream = wp.stream_from_torch(stream)
                    actual_target = wp.empty((2, 4), dtype=float, device=device)

                    def set_target(*, value, joint_ids):
                        self.assertFalse(wp.get_stream(device).cuda_stream)
                        wp.copy(actual_target, value)

                    with (
                        wp.ScopedStream(simulator_stream, sync_exit=True),
                        torch.cuda.stream(torch.cuda.default_stream(device)),
                        patch.object(targets, "set_position_index", side_effect=set_target),
                    ):
                        data.joint_vel.warp.fill_(0.75)
                        controller.apply()
                        actual = controller.processor.advance.call_args.args[1]
                        torch.testing.assert_close(actual[:, 4:8], torch.full_like(actual[:, 4:8], 0.75))
                        # Consume the submitted actuator target on the simulator's stream.
                        with torch.cuda.stream(stream):
                            sample = wp.to_torch(actual_target).clone()
                    expected_target = torch.clamp(-controller.output[:, :4].to(device), -0.4, 0.5)
                    torch.testing.assert_close(sample, expected_target)
                q[0, steer[1]] = float("nan")
                for bound in (0.125, 0.25):
                    hi[0, steer[0]] = bound
                    lo[1, steer[1]] = float("nan")
                    controller.apply()
                    actual = controller.processor.advance.call_args.args[1].to(device)
                    torch.testing.assert_close(actual[:, :4], -q[:, steer], equal_nan=True)
                    torch.testing.assert_close(actual[:, 4:8], dq[:, wheels])
                    torch.testing.assert_close(actual[:, 8], 0.357 + 0.5 * q[:, sliders].sum(1))
                    expected_steer = torch.maximum(
                        lo[:, steer],
                        torch.minimum(hi[:, steer], -controller.output[:, :4].to(device)),
                    )
                    submitted = targets.set_position_index.call_args.kwargs
                    torch.testing.assert_close(wp.to_torch(submitted["value"]), expected_steer, equal_nan=True)
                    self.assertEqual(wp.to_torch(submitted["joint_ids"]).tolist(), steer)
                    wheel_targets = targets.set_velocity_index.call_args.kwargs
                    torch.testing.assert_close(wheel_targets["value"], controller.output[:, 4:].to(device))
                    self.assertEqual(wp.to_torch(wheel_targets["joint_ids"]).tolist(), wheels)

    def test_actuator_views_follow_live_command_values(self):
        import warp as wp
        from isaaclab.envs.mdp.actions import JointPositionAction

        from sharpa_d01.control.actions import D01PositionAction

        targets = Mock()
        env = SimpleNamespace(num_envs=2, device="cpu", step_dt=1 / 60)
        term = D01PositionAction.__new__(D01PositionAction)
        term._env = env
        term._joint_ids = torch.arange(75, dtype=torch.int32).flip([0])
        term._processed_actions = torch.zeros(2, 75)
        term._asset = SimpleNamespace(
            data=SimpleNamespace(
                joint_pos=SimpleNamespace(torch=torch.zeros(2, 75)),
                joint_pos_limits=SimpleNamespace(torch=torch.zeros(2, 75, 2)),
            ),
            actuators=SimpleNamespace(target_command=targets),
        )
        with patch.object(JointPositionAction, "__init__", return_value=None):
            term.__init__(SimpleNamespace(control_processing=False, command_delay_s={}), env)
        term.processor = object()
        for value in (0.25, -0.5):
            # The parent replaces position storage; velocity and feedforward are updated in place.
            term._processed_actions = torch.full((2, 75), value)
            term._velocity.fill_(value * 2)
            term._feedforward.fill_(value * 3)
            term.apply_actions()
            self.assertIs(targets.set_position_index.call_args.kwargs["value"], term._processed_actions)
            kd = targets.set_velocity_index.call_args.kwargs
            torch.testing.assert_close(wp.to_torch(kd["joint_ids"]), term._joint_ids)
            torch.testing.assert_close(wp.to_torch(kd["value"]), term._velocity)
            torch.testing.assert_close(
                wp.to_torch(targets.set_effort_index.call_args.kwargs["value"]), term._feedforward
            )

    def test_only_skip_wheel_targets_fully_owned_by_the_same_chassis(self):
        from isaaclab.envs.mdp.actions import JointVelocityAction

        from sharpa_d01.control.actions import D01WheelVelocityAction
        from sharpa_d01.robot.joints import WHEEL_JOINTS

        robot = object()
        for controlled, names, asset, expect_wheel_write in (
            (True, WHEEL_JOINTS, robot, False),
            (True, [*WHEEL_JOINTS, "extra"], robot, True),
            (True, WHEEL_JOINTS, object(), True),
            (False, WHEEL_JOINTS, robot, True),
        ):
            with self.subTest(controlled=controlled, names=names, same_asset=asset is robot):
                chassis = Mock(robot=robot)
                term = D01WheelVelocityAction.__new__(D01WheelVelocityAction)
                term._asset, term._joint_names = asset, names
                cfg = SimpleNamespace(chassis_control=controlled, control_backend="cpu")
                with (
                    patch.object(JointVelocityAction, "__init__", return_value=None),
                    patch("sharpa_d01.control.chassis.D01ChassisController", return_value=chassis),
                    patch.object(JointVelocityAction, "apply_actions") as write_wheel_target,
                ):
                    term.__init__(cfg, SimpleNamespace())
                    term.apply_actions()
                    self.assertEqual(write_wheel_target.call_count, int(expect_wheel_write))
                    self.assertEqual(chassis.apply.call_count, int(controlled))

    def test_zero_is_fresh_missing_expires_and_fault_is_local(self):
        processor = self.processor()
        args = self.initial()
        command, feedback, fresh, enabled, time = args
        command[:, 0] = 0.4
        for _ in range(15):
            output, status = self.advance(processor, *args)
            feedback[:, :8] = output
            time += 0.005
        fresh[:] = 0
        fresh[0] = 1
        command[0] = 0
        command[1, 0] = float("nan")  # not a new command: ignored
        for _ in range(30):
            output, status = self.advance(processor, *args)
            time += 0.005
        self.assertEqual(status.tolist(), [0, 1, 1, 1])
        self.assertTrue(torch.isfinite(output).all())
        fresh[1] = 1
        time[2] += 0.1
        output, status = self.advance(processor, *args)
        self.assertEqual(status.tolist(), [0, -1, -2, 1])
        self.assertTrue((output[1:3, 4:] == 0).all())
        time += 0.005
        command.zero_()
        processor.reset(torch.tensor([0, 1, 0, 0], dtype=torch.uint8))
        time[1] = 0
        _, status = self.advance(processor, *args)
        self.assertEqual(status.tolist(), [0, 0, -2, 1])

    def test_interval_partition_and_forward_inverse(self):
        fine, coarse = self.processor(1), self.processor(1)
        args = self.initial(1)
        args[0][0, 0] = 0.2
        for i in range(12):
            args[4][:] = i / 1200
            fine_output, _ = self.advance(fine, *args, dt=1 / 1200)
        args[4].zero_()
        coarse_output, _ = self.advance(coarse, *args, dt=0.01)
        torch.testing.assert_close(fine_output, coarse_output)
        feedback = [0.0] * 4 + [0.2 / 0.0653886625] * 4 + [0.357]
        vx, vy, wz = fine.forward_velocity(feedback)
        self.assertAlmostEqual(vx, 0.2, places=6)
        self.assertAlmostEqual(vy, 0.0)
        self.assertAlmostEqual(wz, 0.0)


if __name__ == "__main__":
    unittest.main()
