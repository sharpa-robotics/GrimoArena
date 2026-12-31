# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Native control contracts, batch isolation and CPU/CUDA differential validation."""

import math
import numpy as np
import shutil
import torch
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from sharpa_d01.config import asset_path, load_robot_config
from sharpa_d01.control.model import read_model
from sharpa_d01.control.native_sdk.bindings import Processor, load_config
from sharpa_d01.control.target_margin import JointTargetMargin, native_target_limits
from sharpa_d01.robot.joints import MOTION_JOINTS
from sharpa_d01.tests.control_reference import feedforward

DIRECTORY = Path(__file__).parents[1] / "control/native_sdk"


class ControlSDKTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = read_model(asset_path())
        cfg = load_robot_config()
        cls.seed = torch.tensor([[cfg.initial_state.joint_pos[n] for n in MOTION_JOINTS]])

    def processor(self, n=1, device="cpu", model=None, dt=0.01, command_guard=True, optimized=True):
        p = Processor(
            DIRECTORY,
            model or self.model,
            n,
            dt,
            device,
            control_period=0.001,
            command_period=dt,
            command_guard=command_guard,
            optimized=optimized,
        )
        self.addCleanup(p.close)
        return p

    def tick(self, p, q, target=None, time=0.0, new=None, velocity=None):
        n = len(q)
        target = q if target is None else target
        new = torch.ones(n, 5, dtype=torch.uint8) if new is None else new
        velocity = torch.zeros_like(q) if velocity is None else velocity
        tensors = [
            v.to(p.device).contiguous()
            for v in (
                target,
                new,
                torch.ones(n, 5, dtype=torch.uint8),
                q,
                velocity,
                torch.tensor([[0.0, 0.0, 0.0, 1.0]]).expand(n, -1),
            )
        ]
        return tuple(v.cpu().clone() for v in p.step(*tensors, time))

    def test_model_limits_and_payload(self):
        self.assertEqual(len(self.model.links), 66)
        self.assertEqual(self.model.links[8].parent, 4)
        self.assertNotEqual(self.model.links[14].upper, math.radians(50))
        for link in self.model.links:
            self.assertGreaterEqual(link.mass, 0)
            self.assertAlmostEqual(list(link.inertia_C)[1], list(link.inertia_C)[3], places=14)
        # Only the final arm body is retained: the fixed hand subtree is represented by the configured load.
        self.assertAlmostEqual(self.model.links[14].mass, 0.24593, places=6)
        self.assertAlmostEqual(self.model.T_C_tool[0][3], 0.003, places=8)

    def test_body_direct_joint_limits_use_motor_coordinates(self):
        config = load_config(DIRECTORY / "ha12.json")
        for index, expected in ((0, (-85.0, 0.0)), (1, (0.0, 140.0))):
            self.assertEqual((config.body_lower[index], config.body_upper[index]), expected)

    def test_parallel_waist_home_pose_is_not_clamped_by_joint_limits_as_motor_limits(self):
        for device in ("cpu", "cuda:0"):
            with self.subTest(device=device):
                p = self.processor(device=device, dt=1 / 60)
                q = self.seed.clone()
                for step in range(240):
                    target = self.seed.clone()
                    target[0, 2] = math.radians(31 * min(step / 150, 1))
                    q, _, _, status = self.tick(p, q, target, step / 60)
                    self.assertEqual(status.item(), 0)
                self.assertAlmostEqual(math.degrees(q[0, 2]), 31, delta=0.01)
                self.assertAlmostEqual(math.degrees(q[0, 3]), 0, delta=0.01)

    def test_body_j1_j2_follow_legal_targets_on_cpu_and_cuda(self):
        for device in ("cpu", "cuda:0"):
            with self.subTest(device=device):
                p = self.processor(device=device)
                q = self.seed.clone()
                # Ramp across the one-sided joint ranges without triggering command Hold.
                for step in range(240):
                    target = self.seed.clone()
                    fraction = min(step / 150, 1.0)
                    target[0, 0] = math.radians(30.0 * fraction)
                    target[0, 1] = math.radians(-45.0 * fraction)
                    position, _, _, status = self.tick(p, q, target, step * 0.01)
                    self.assertEqual(status.item(), 0)
                    q = position
                torch.testing.assert_close(q[:, :2], target[:, :2], atol=math.radians(0.01), rtol=0)
                # Values outside the physical ranges must still clamp at the joint limits.
                for step in range(240, 900):
                    target[0, 0] = math.radians(max(30.0 - (step - 239) * 0.2, -5.0))
                    target[0, 1] = math.radians(min(-45.0 + (step - 239) * 0.3, 5.0))
                    position, _, _, status = self.tick(p, q, target, step * 0.01)
                    self.assertEqual(status.item(), 0)
                    q = position
                torch.testing.assert_close(q[:, :2], torch.zeros(1, 2), atol=math.radians(0.01), rtol=0)

    def test_usd_length_mass_and_inertia_units(self):
        from pxr import Gf, Usd, UsdGeom, UsdPhysics

        with TemporaryDirectory() as folder:
            path = Path(folder) / "scaled.usdc"
            stage = Usd.Stage.CreateNew(str(path))
            UsdGeom.SetStageMetersPerUnit(stage, 1.0)
            UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)
            UsdGeom.Xform.Define(stage, "/Root")
            for i, name in enumerate(MOTION_JOINTS):
                body = UsdGeom.Xform.Define(stage, f"/Root/body_{i}").GetPrim()
                inertia = UsdPhysics.MassAPI.Apply(body)
                inertia.CreateMassAttr(1.0)
                inertia.CreateCenterOfMassAttr(Gf.Vec3f(1, 2, 3))
                inertia.CreateDiagonalInertiaAttr(Gf.Vec3f(1, 2, 3))
                inertia.CreatePrincipalAxesAttr(Gf.Quatf(1))
                joint = UsdPhysics.RevoluteJoint.Define(stage, f"/Root/{name}")
                parent = self.model.links[i].parent
                joint.CreateBody0Rel().SetTargets(["/Root" if parent < 0 else f"/Root/body_{parent}"])
                joint.CreateBody1Rel().SetTargets([body.GetPath()])
                joint.CreateLocalPos0Attr(Gf.Vec3f(1, 0, 0))
                joint.CreateLowerLimitAttr(-10.0)
                joint.CreateUpperLimitAttr(10.0)
            for side, index in (("left", 14), ("right", 21)):
                mount = UsdPhysics.FixedJoint.Define(stage, f"/Root/{side}_mount")
                mount.CreateBody0Rel().SetTargets([f"/Root/body_{index}"])
                mount.CreateBody1Rel().SetTargets([f"/Root/{side}_hand"])
                mount.CreateLocalPos0Attr(Gf.Vec3f(1, 0, 0))
            stage.GetRootLayer().Save()
            original = read_model(path)
            UsdGeom.SetStageMetersPerUnit(stage, 0.01)
            UsdPhysics.SetStageKilogramsPerUnit(stage, 2.0)
            stage.GetRootLayer().Save()
            scaled = read_model(path)
            a, b = original.links[8], scaled.links[8]
            self.assertEqual(a.lower, b.lower)
            self.assertAlmostEqual(b.mass, a.mass * 2.0)
            np.testing.assert_allclose(b.com_C, np.array(a.com_C) * 0.01)
            np.testing.assert_allclose(b.inertia_C, np.array(a.inertia_C) * 0.0002)
            self.assertAlmostEqual(scaled.T_C_tool[0][3], original.T_C_tool[0][3] * 0.01)

    def test_cpu_cuda_sequences_and_reset_isolation(self):
        cpu = self.processor(8)
        gpu = self.processor(8, "cuda:0")
        q = self.seed.repeat(8, 1)
        target = q.clone()
        # Healthy, repeated, reversal, catch-up, Hold, pause/resume, invalid and hand-only streams.
        for step in range(120):
            target[0, 8] = 0.03 * math.sin(step * 0.08)
            target[1, 8] = 0.02
            target[2, 8] = 0.08 if step < 45 else -0.04
            target[3, 8] = math.radians(12)
            target[4, 8] = math.radians(120) if step < 60 else 0.01
            target[5, 8] = 0.04 if step < 90 else -0.03
            target[6, 8] = float("nan") if step >= 15 else 0.0
            target[7, 22:44] = 0.2 if step < 40 else -0.1
            new = torch.ones(8, 5, dtype=torch.uint8)
            if 20 < step < 90:
                new[5] = 0
            if step == 65:
                ids = torch.tensor([4, 6], dtype=torch.int32)
                for p in (cpu, gpu):
                    p.reset(ids.to(p.device), q.to(p.device), torch.zeros_like(q).to(p.device))
                target[6, 8] = 0
            if step > 65:
                target[6, 8] = 0
            a = self.tick(cpu, q, target, step * 0.01, new)
            b = self.tick(gpu, q, target, step * 0.01, new)
            torch.testing.assert_close(a[3], b[3], rtol=0, atol=0)
            for x, y, atol in zip(a[:3], b[:3], (2e-6, 0.0011, 0.08)):
                torch.testing.assert_close(x, y, atol=atol, rtol=1e-5)
                self.assertTrue(torch.isfinite(x).all())
            if step == 20:
                self.assertLess(a[3][6], 0)
                self.assertTrue(torch.all(a[3][[0, 1, 2, 3, 4, 5, 7]] >= 0))
                self.assertNotEqual(a[3][4].item() & 2, 0)
            if step == 66:
                self.assertGreaterEqual(a[3][6], 0)
            q = a[0]

    def test_absent_parts_and_hold_recovery(self):
        p = self.processor()
        q = self.seed.clone()
        first = self.tick(p, q)
        invalid = q.clone()
        invalid[:, 8] = float("nan")
        result = self.tick(p, q, invalid, 0.01, torch.zeros(1, 5, dtype=torch.uint8))
        self.assertEqual(result[3].item(), 0)
        torch.testing.assert_close(result[0], first[0], atol=1e-6, rtol=0)
        target = q.clone()
        target[:, 8] = math.radians(120)
        held = self.tick(p, q, target, 0.02)
        self.assertEqual(held[3].item() & 2, 2)
        recovered = self.tick(p, q, q, 0.03)
        self.assertEqual(recovered[3].item() & 2, 0)

    def test_platform_thresholds_distinguish_catch_up_and_hold(self):
        for device in ("cpu", "cuda:0"):
            with self.subTest(device=device):
                p = self.processor(device=device)
                q = self.seed.clone()
                self.tick(p, q)
                target = q.clone()
                target[0, 7] = math.radians(10)
                target[0, 8] = math.radians(15)
                position, _, _, status = self.tick(p, q, target, 0.01)
                self.assertEqual(status.item() & 0x1F, 0)
                self.assertEqual(status.item() & 0x300, 0x300)
                self.assertLess(position[0, 8], target[0, 8])
                target[0, 7] = math.radians(25)
                target[0, 8] = math.radians(45)
                _, _, _, status = self.tick(p, q, target, 0.02)
                self.assertEqual(status.item() & 0x3, 0x3)

    def test_command_guard_defaults_off_without_changing_other_native_parameters(self):
        p = Processor(DIRECTORY, self.model, 1, 0.01, "cpu")
        self.addCleanup(p.close)
        self.assertFalse(p.command_guard)
        expected = load_config(DIRECTORY / "ha12.json")
        for part in expected.parts:
            part.step[:] = [0.0] * len(part.step)
        for arm in expected.arms:
            arm.tracking_error[:] = [0.0] * len(arm.tracking_error)
        self.assertEqual(bytes(p.config), bytes(expected))

    def test_command_guard_switch_controls_torso_and_both_arms_after_reset(self):
        for device in ("cpu", "cuda:0"):
            for optimized in (False, True):
                for enabled in (False, True):
                    with self.subTest(device=device, optimized=optimized, enabled=enabled):
                        p = self.processor(3, device, dt=1 / 30, command_guard=enabled, optimized=optimized)
                        seed = self.seed.repeat(3, 1)
                        for reset_index, jumps in enumerate(((6, 12, 12), (20, 25, 25))):
                            p.reset(
                                torch.arange(3, dtype=torch.int32, device=p.device),
                                seed.to(p.device),
                                torch.zeros_like(seed).to(p.device),
                            )
                            target = seed.clone()
                            for row, (axis, jump) in enumerate(zip((5, 8, 15), jumps)):
                                target[row, axis] += math.radians(jump)
                            feedback = seed.clone()
                            for frame in range(90):
                                position, _, _, status = self.tick(p, feedback, target, frame / 30)
                                self.assertTrue(torch.all(status >= 0), status)
                                if enabled and frame == 0:
                                    shift = 8 if reset_index == 0 else 0
                                    self.assertEqual(
                                        [s & (0x7 << shift) for s in status.tolist()],
                                        [1 << shift, 2 << shift, 4 << shift],
                                    )
                                if not enabled:
                                    self.assertTrue(torch.all((status & 0x1F1F) == 0), status)
                                    if frame == 0:
                                        # Disabling admission must not bypass ordinary interpolation.
                                        self.assertLess(position[1, 8], target[1, 8])
                                feedback = position
                            if not enabled:
                                torch.testing.assert_close(position[:, :22], target[:, :22], atol=2e-4, rtol=0)

    def test_command_guard_does_not_change_small_command_interpolation(self):
        for device in ("cpu", "cuda:0"):
            enabled = self.processor(device=device)
            disabled = self.processor(device=device, command_guard=False)
            target = self.seed.clone()
            target[:, 5] += math.radians(2)
            target[:, 8] += math.radians(3)
            target[:, 15] += math.radians(3)
            feedback = self.seed.clone()
            for frame in range(30):
                actual = self.tick(disabled, feedback, target, frame * 0.01)
                expected = self.tick(enabled, feedback, target, frame * 0.01)
                for a, b in zip(actual, expected):
                    torch.testing.assert_close(a, b, rtol=0, atol=0)
                feedback = actual[0]

    def test_ordinary_arm_interpolation_can_cross_limits_without_clamping_or_fault(self):
        rows = torch.arange(4)
        axes = torch.tensor([14, 14, 21, 21])
        signs = torch.tensor([1.0, -1.0, 1.0, -1.0])
        bounds = torch.tensor([self.model.links[i].upper for i in axes.tolist()])
        bounds[1::2] = torch.tensor([-self.model.links[i].lower for i in axes[1::2].tolist()])
        feedback = self.seed.repeat(4, 1)
        feedback[rows, axes] = signs * math.radians(20)
        for device in ("cpu", "cuda:0"):
            for optimized in (False, True):
                for enabled in (False, True):
                    with self.subTest(device=device, optimized=optimized, enabled=enabled):
                        # Observe intermediate samples of a 30 Hz command stream;
                        # an overshoot can disappear before the next command arrives.
                        p = Processor(
                            DIRECTORY,
                            self.model,
                            4,
                            1 / 300,
                            device,
                            control_period=0.001,
                            command_period=1 / 30,
                            command_guard=enabled,
                            optimized=optimized,
                        )
                        self.addCleanup(p.close)
                        saw_overshoot = torch.zeros(4, dtype=torch.bool)
                        for frame in range(800):
                            target = feedback.clone()
                            command_frame = frame // 10
                            angle = min(20 + 1.5 * command_frame, 50) if command_frame < 22 else 45
                            target[rows, axes] = signs * math.radians(angle)
                            new = torch.full((4, 5), int(frame % 10 == 0), dtype=torch.uint8)
                            position, _, _, status = self.tick(p, feedback, target, frame / 300, new=new)
                            self.assertTrue(torch.all(status == 0), (frame, status))
                            saw_overshoot |= position[rows, axes] * signs > bounds
                        self.assertTrue(torch.all(saw_overshoot), saw_overshoot)
                        torch.testing.assert_close(position[rows, axes], target[rows, axes], atol=2e-4, rtol=0)

    def test_disabled_command_guard_preserves_feedback_faults(self):
        for device in ("cpu", "cuda:0"):
            p = self.processor(3, device, command_guard=False)
            guarded = self.processor(3, device)
            q = self.seed.repeat(3, 1)
            target = q.clone()
            velocity = torch.zeros_like(q)
            q[0, 8] = self.model.links[8].upper + 0.1
            velocity[1, 8] = 1000
            target[2, 8] = float("nan")
            result = self.tick(p, q, target, velocity=velocity)
            expected = self.tick(guarded, q, target, velocity=velocity)
            self.assertTrue(torch.all(result[3] < 0))
            torch.testing.assert_close(result[3], expected[3])
            self.assertTrue(torch.isfinite(result[0]).all())
            self.assertTrue(torch.all(result[1] == 0))
            self.assertTrue(torch.all(result[2] == 0))

    def test_command_guard_controls_all_arm_tracking_faults_after_reset(self):
        config = load_config(DIRECTORY / "ha12.json")
        limits = torch.tensor([*config.arms[0].tracking_error, *config.arms[1].tracking_error])
        rows = torch.arange(14)
        axes = torch.arange(8, 22)
        q = self.seed.repeat(14, 1)
        offsets = limits + 0.12
        for row, axis in enumerate(axes.tolist()):
            lower = self.model.links[axis].lower
            upper = self.model.links[axis].upper
            direction = 1 if upper - q[row, axis] >= q[row, axis] - lower else -1
            offsets[row] *= direction
            self.assertTrue(lower < q[row, axis] + offsets[row] < upper)
        for device in ("cpu", "cuda:0"):
            for optimized in (False, True):
                for enabled in (False, True):
                    with self.subTest(device=device, optimized=optimized, enabled=enabled):
                        p = self.processor(14, device, dt=1 / 30, command_guard=enabled, optimized=optimized)
                        for _ in range(2):
                            p.reset(
                                rows.to(device=p.device, dtype=torch.int32),
                                q.to(p.device),
                                torch.zeros_like(q).to(p.device),
                            )
                            for frame in range(150):
                                target = q.clone()
                                # Gradual arrivals avoid catch-up/Hold, while frozen feedback
                                # simulates an obstructed joint in each independent environment.
                                target[rows, axes] += offsets * min(frame / 90, 1)
                                position, _, _, status = self.tick(p, q, target, frame / 30)
                                if not enabled:
                                    self.assertTrue(torch.all(status == 0), status)
                            if enabled:
                                self.assertEqual([s & 0xFFFFFFFF for s in status.tolist()], [0x80000009] * 14)
                            else:
                                errors = (position[rows, axes] - q[rows, axes]).abs()
                                self.assertTrue(torch.all(errors > limits), errors)
                                torch.testing.assert_close(position[rows, axes], target[rows, axes], atol=2e-4, rtol=0)

    def test_blocked_arms_latch_platform_tracking_fault_and_reset(self):
        for device in ("cpu", "cuda:0"):
            p = self.processor(2, device, dt=1 / 60)
            q = self.seed.repeat(2, 1)
            target = q.clone()
            for frame in range(150):
                offset = 0.6 * min(frame / 90, 1)
                target[0, 8] = self.seed[0, 8] + offset
                target[1, 15] = self.seed[0, 15] + offset
                _, _, _, status = self.tick(p, q, target, frame / 60)
            self.assertEqual([value & 0xFFFFFFFF for value in status.tolist()], [0x80000009] * 2)
            p.reset(
                torch.tensor([0], dtype=torch.int32, device=p.device), q.to(p.device), torch.zeros_like(q).to(p.device)
            )
            _, _, _, status = self.tick(p, q, q, 150 / 60)
            self.assertEqual(status[0], 0)
            self.assertLess(status[1], 0)

    def test_moving_interpolated_reference_can_enter_catch_up(self):
        # A short sequence of sub-threshold updates builds speed before a larger
        # update requires CommandTransition to inherit the moving reference.
        count = 128
        generator = torch.Generator().manual_seed(271828)
        updates = torch.rand((60, count), generator=generator) * math.radians(9.5)
        jump_steps = torch.randint(2, 18, (count,), generator=generator)
        for device in ("cpu", "cuda:0"):
            for optimized in (False, True):
                with self.subTest(device=device, optimized=optimized):
                    p = Processor(
                        DIRECTORY,
                        self.model,
                        count,
                        1 / 60,
                        device,
                        control_period=0.001,
                        command_period=1 / 60,
                        optimized=optimized,
                        command_guard=True,
                    )
                    self.addCleanup(p.close)
                    q = self.seed.expand(count, -1).clone()
                    target = q.clone()
                    faulted = torch.zeros(count, dtype=torch.bool)
                    entered_catch_up = torch.zeros_like(faulted)
                    for step in range(60):
                        target[:, 8] = (target[:, 8] + updates[step]).clamp(max=math.radians(70))
                        target[jump_steps == step, 8] += math.radians(15)
                        if step == 30:
                            target[:, 8] = 0
                        q, _, _, status = self.tick(p, q, target, step / 60)
                        faulted |= status < 0
                        entered_catch_up |= (status >= 0) & ((status & 0x200) != 0)
                        if optimized and step < 30:
                            self.assertFalse(faulted.any(), (step, status.tolist()))
                    if optimized:
                        self.assertTrue(entered_catch_up.any())
                        # Correct admission lets more motion through before the abrupt reversal.
                        # Its braking trajectory may reach a physical limit; that protection
                        # must remain active, while transition failures are still regressions.
                        for code in status[faulted].tolist():
                            self.assertEqual(code & 0xFFFFFFFF, 0x80000008)
                    else:
                        self.assertTrue(faulted.any())

    def test_target_margin_reserves_neck_travel_inside_native_limit(self):
        limits = torch.tensor([[[link.lower, link.upper] for link in self.model.links]])
        guard = JointTargetMargin(
            MOTION_JOINTS,
            native_target_limits(limits, load_config(DIRECTORY / "ha12.json")),
            {"neck_joint_3": 5.0},
        )
        for device in ("cpu", "cuda:0"):
            for use_margin in (False, True):
                with self.subTest(device=device, use_margin=use_margin):
                    p = self.processor(device=device, dt=1 / 60)
                    q = self.seed.clone()
                    self.tick(p, q)
                    target = q.clone()
                    # USD permits 60 degrees but the native neck limit is 50.
                    for step in range(1, 181):
                        target[0, 7] = math.radians(min(step, 60))
                        if use_margin:
                            target = guard.apply(target)
                        q, _, _, status = self.tick(p, q, target, step / 60)
                        if status.item() < 0:
                            break
                    if use_margin:
                        self.assertEqual(status.item(), 0)
                        self.assertAlmostEqual(math.degrees(q[0, 7]), math.degrees(target[0, 7]), delta=0.01)
                    else:
                        self.assertEqual(status.item(), 0)
                        self.assertAlmostEqual(math.degrees(q[0, 7]), 50, delta=0.01)

    def test_invalid_torso_and_hand_frames_are_rejected_atomically(self):
        for device in ("cpu", "cuda:0"):
            p = self.processor(device=device)
            target = self.seed.clone()
            target[0, 0] = float("inf")
            target[0, 22] = 0.2
            target[0, 30] = float("nan")
            result = self.tick(p, self.seed, target)
            self.assertEqual(result[3].item(), (1 << 17) | (1 << 18))
            torch.testing.assert_close(result[0][:, 22:], self.seed[:, 22:])
            self.assertEqual(self.tick(p, self.seed, time=0.01)[3].item(), 0)

    def test_fault_latch_and_selected_reset(self):
        p = self.processor(2)
        q = self.seed.repeat(2, 1)
        target = q.clone()
        target[0, 8] = float("inf")
        result = self.tick(p, q, target)
        self.assertLess(result[3][0], 0)
        result = self.tick(p, q, q, 0.01)
        self.assertLess(result[3][0], 0)
        p.reset(torch.tensor([0], dtype=torch.int32), q, torch.zeros_like(q))
        result = self.tick(p, q, q, 0.02)
        self.assertTrue(torch.all(result[3] >= 0))
        self.assertTrue(torch.all(p.velocity[0] == 0))

    def test_accepts_thirty_and_sixty_hz_control_periods(self):
        for hz in (30, 60):
            for device in ("cpu", "cuda:0"):
                with self.subTest(hz=hz, device=device):
                    processor = self.processor(dt=1 / hz, device=device)
                    q = self.seed.clone()
                    for step in range(6):
                        q, velocity, feedforward, status = self.tick(processor, q, time=step / hz)
                        self.assertTrue(torch.all(status >= 0))
                        for value in (q, velocity, feedforward):
                            self.assertTrue(torch.isfinite(value).all())

    def test_rejects_unsupported_period_and_resource_tampering(self):
        with self.assertRaisesRegex(RuntimeError, "unsupported step period"):
            Processor(DIRECTORY, self.model, 1, 1 / 20, "cpu")
        with TemporaryDirectory() as folder:
            for f in DIRECTORY.iterdir():
                if f.is_file():
                    shutil.copy2(f, folder)
            path = Path(folder) / "ha12.json"
            path.write_text("{}")
            with self.assertRaisesRegex(RuntimeError, "resource hash mismatch"):
                Processor(folder, self.model, 1, 0.01, "cpu")

    def test_binary_delivery_loads_from_independent_directory(self):
        with TemporaryDirectory() as folder:
            for f in DIRECTORY.iterdir():
                if f.suffix in (".so", ".json", ".py"):
                    shutil.copy2(f, folder)
            p = Processor(folder, self.model, 1, 0.01, "cpu")
            try:
                self.assertEqual(self.tick(p, self.seed)[3].item(), 0)
            finally:
                p.close()

    def test_feedforward_matches_independent_lagrangian_reference(self):
        from scipy.spatial.transform import Rotation

        config = load_config(DIRECTORY / "ha12.json")
        for rotation, mass_scale in (((0.0, 0.0, 0.0), 1), ((0.3, -0.2, 0.4), 1), ((0.3, -0.2, 0.4), 500)):
            model = type(self.model).from_buffer_copy(bytes(self.model))
            for i in range(8, 22):
                model.links[i].mass *= mass_scale
                model.links[i].inertia_C[:] = np.array(model.links[i].inertia_C) * mass_scale
            p = self.processor(model=model)
            q = self.seed.clone()
            q[:, 8:22] += 0.05
            velocity = torch.zeros_like(q)
            velocity[:, 8:22] = torch.linspace(-0.2, 0.2, 14)
            R_W_B = Rotation.from_euler("xyz", rotation)
            quat = torch.tensor(R_W_B.as_quat(), dtype=torch.float32)[None]
            mask = torch.ones(1, 5, dtype=torch.uint8)
            output = p.step(q, mask, mask, q, velocity, quat, 0.0)
            self.assertEqual(output[3].item(), 0)
            for side in (0, 1):
                torque = feedforward(model, config, q[0].numpy(), velocity[0].numpy(), side, R_W_B.as_matrix())
                # Quantizing each motor at 0.01 Nm bounds the inverse mapped joint error.
                arm = config.arms[side]
                A = np.zeros((7, 7))
                for i in range(7):
                    j, k = arm.motor_joint_a[i], arm.motor_joint_b[i]
                    A[i, j] = arm.ratio[j] * arm.transmission[i]
                    if arm.drive_type[i]:
                        A[i, k] = (1 if arm.drive_type[i] == 1 else -1) * arm.ratio[k] * arm.transmission[i]
                expected_motor = np.linalg.solve(A.T, torque)
                expected_motor = np.clip(expected_motor, -np.array(arm.motor_torque), np.array(arm.motor_torque))
                expected_motor = np.copysign(np.floor(np.abs(expected_motor) * 100 + 0.5), expected_motor) / 100
                np.testing.assert_allclose(
                    output[2][0, 8 + 7 * side : 15 + 7 * side], A.T @ expected_motor, atol=2e-6, rtol=1e-6
                )


if __name__ == "__main__":
    unittest.main()
