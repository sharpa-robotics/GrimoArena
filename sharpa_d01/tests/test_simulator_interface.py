# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""D01 simulator-interface contracts without launching the simulator."""

import math
import torch
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sharpa_d01.interface.simulator_interface import (
    PART_JOINTS,
    D01SimulatorInterface,
    HostFaultError,
    InterfaceClosedError,
    InvalidSelectionError,
    ThreadAccessError,
)
from sharpa_d01.robot.joints import ALL_JOINTS, MOTION_JOINTS, POSITION_JOINTS, WHEEL_JOINTS


class FakeRobot:
    def __init__(self):
        # Deliberately use a different articulation order from the public/action layouts.
        self.names = list(reversed(ALL_JOINTS))
        q = torch.tensor([[ALL_JOINTS.index(name) / 1000 for name in self.names]])
        self.data = SimpleNamespace(
            joint_pos=SimpleNamespace(torch=q),
            joint_vel=SimpleNamespace(torch=q + 0.25),
            joint_pos_limits=SimpleNamespace(torch=torch.tensor([[[-1.0, 1.0]] * len(ALL_JOINTS)])),
        )

    def find_joints(self, names, preserve_order):
        assert preserve_order
        return [self.names.index(name) for name in names], list(names)


class FakeEnv:
    def __init__(self):
        self.unwrapped = self
        self.num_envs = 1
        self.device = "cpu"
        self.step_dt = 0.01
        self.common_step_counter = 0
        self.episode = 0
        self.active_episode_mask = torch.tensor([True])
        self.scene = {"robot": FakeRobot()}
        self.sim = SimpleNamespace(is_running=lambda: True)
        self._is_closed = False
        self.reset_on_step = False
        terms = {}
        for term_name, names in (
            ("joint_positions", POSITION_JOINTS),
            ("wheel_velocities", WHEEL_JOINTS),
        ):
            terms[term_name] = SimpleNamespace(
                action_dim=len(names),
                cfg=SimpleNamespace(
                    asset_name="robot",
                    joint_names=names,
                    preserve_order=True,
                    scale=1.0,
                    offset=0.0,
                    use_default_offset=False,
                    clip=None,
                ),
            )
        self.action_manager = SimpleNamespace(active_terms=list(terms), get_term=terms.__getitem__)

    def get_episode_index(self, env_id):
        assert env_id == 0
        return self.episode

    def reset(self):
        self.episode += 1
        self.scene["robot"].data.joint_pos.torch.fill_(0.125)

    def step(self, action):
        robot = self.scene["robot"]
        indices, _ = robot.find_joints(POSITION_JOINTS, preserve_order=True)
        robot.data.joint_pos.torch[0, indices] = action[0, : len(POSITION_JOINTS)]
        self.common_step_counter += 1
        if self.reset_on_step:
            self.reset()


class SimulatorInterfaceTests(unittest.TestCase):
    def setUp(self):
        self.env = FakeEnv()
        self.interface = D01SimulatorInterface(self.env)

    def tactile_manager(self):
        names = ("right_thumb", "left_pinky")
        manager = SimpleNamespace(
            names=names,
            tactile_cfg=SimpleNamespace(sites={name: {"frame_id": name + "_S"} for name in names}),
            last_step=7,
            data={
                "image": torch.full((1, 2, 60, 60), 123, dtype=torch.uint8),
                "force6d": torch.arange(12, dtype=torch.float32).reshape(1, 2, 6),
                "geometry_time_s": torch.tensor([[0.05]], dtype=torch.float64),
                "force_time_s": torch.tensor([[0.07]], dtype=torch.float64),
            },
        )
        self.env.d01_tactile_manager = manager
        self.env.common_step_counter = 7
        return manager

    def test_tactile_frame_names_capture_times_ownership_and_reset(self):
        manager = self.tactile_manager()
        manager.data["deform3"] = torch.zeros((1, 2, 60, 60, 3), dtype=torch.uint8)
        manager.data["deform3"][0, 1] = torch.tensor([135, 118, 82])
        interface = D01SimulatorInterface(self.env)
        self.assertEqual(
            tuple(sensor.sensor_id for sensor in interface.descriptor.tactile),
            ("right_thumb", "left_little"),
        )
        self.assertFalse(interface.descriptor.tactile[0].torque_modeled)
        frame = interface.get_tactile(sensor_ids=["left_little"])[0]["left_little"]
        self.assertEqual((frame.episode_id, frame.sim_step, frame.geometry_step, frame.force_step), (1, 7, 5, 7))
        self.assertEqual(tuple(frame.deform.shape), (60, 60))
        self.assertEqual(tuple(frame.deform3.shape), (60, 60, 3))
        torch.testing.assert_close(frame.force6d, torch.arange(6, 12, dtype=torch.float32))
        manager.data = {name: value.clone().zero_() for name, value in manager.data.items()}
        self.assertEqual(frame.deform[0, 0].item(), 123)
        self.assertEqual(frame.deform3[0, 0].tolist(), [135, 118, 82])
        self.env.reset()
        manager.last_step = None
        self.assertIsNone(interface.get_tactile()[0]["right_thumb"])
        self.assertEqual(frame.episode_id, 1)

    def test_tactile_selection_unavailable_and_owner_thread(self):
        self.assertEqual(self.interface.get_tactile(), {0: {}})
        self.tactile_manager()
        interface = D01SimulatorInterface(self.env)
        self.assertEqual(interface.get_tactile([]), {})
        self.assertEqual(interface.get_tactile(sensor_ids=[]), {0: {}})
        for selected in (["right_pinky"], ["right_thumb", "right_thumb"], "right_thumb"):
            with self.assertRaises(InvalidSelectionError):
                interface.get_tactile(sensor_ids=selected)
        with ThreadPoolExecutor(1) as pool:
            with self.assertRaises(ThreadAccessError):
                pool.submit(interface.get_tactile).result()
        self.env.d01_tactile_manager.data["force_time_s"].fill_(0.08)
        with self.assertRaises(HostFaultError):
            interface.get_tactile()

    def test_state_parts_units_and_timebase(self):
        frame = self.interface.get_states()[0]
        self.assertEqual((frame.episode_id, frame.sim_step), (1, 0))
        self.assertEqual(self.interface.descriptor.step_dt_ns, 10_000_000)
        for part, names in PART_JOINTS.items():
            joint = getattr(frame.robot, part)
            joint = joint if part == "torso" else joint.joint
            for name, position, velocity in zip(names, joint.position, joint.velocity):
                self.assertAlmostEqual(position, ALL_JOINTS.index(name) / 1000)
                self.assertAlmostEqual(velocity, ALL_JOINTS.index(name) / 1000 + 0.25)
        self.env.step_dt = 1.0 / 60.0
        self.assertEqual(D01SimulatorInterface(self.env).descriptor.step_dt_ns, 16_666_667)

    def test_snapshot_cache_and_no_step(self):
        frame = self.interface.get_states()[0]
        self.assertIs(self.interface.get_states()[0], frame)
        self.interface.send_targets({"left_arm": [0.25] * 7})
        actions, _ = self.interface.build_step_actions()
        self.assertEqual(self.env.common_step_counter, 0)
        self.assertIs(self.interface.get_states()[0], frame)
        self.env.step(actions)
        updated = self.interface.get_states()[0]
        self.assertEqual(updated.sim_step, 1)
        self.assertAlmostEqual(updated.robot.left_arm.joint.position[0], 0.25)

    def test_joint_targets_match_between_agent_and_arena_managed_preview(self):
        env = FakeEnv()
        term = env.action_manager.get_term("joint_positions")
        term.terminate_on_fault = True
        preview = D01SimulatorInterface(env, arena_managed=True)
        self.assertTrue(term.terminate_on_fault)
        targets = [(index - 33) / 100 for index in range(len(MOTION_JOINTS))]
        preview.send_joint_positions(targets)
        self.interface.send_joint_positions(targets)
        preview_actions, _ = preview.build_step_actions()
        agent_actions, _ = self.interface.build_step_actions()
        torch.testing.assert_close(preview_actions, agent_actions)
        torch.testing.assert_close(agent_actions[0, :66], torch.tensor(targets))
        env.step(preview_actions)
        sent = self.interface.step()
        self.assertEqual((preview.sim_step, self.interface.sim_step), (1, 1))
        self.assertEqual(preview.get_joint_positions(), self.interface.get_joint_positions())
        self.assertEqual(list(sent["torso"]), agent_actions[0, :8].tolist())
        self.assertEqual(list(sent["right_hand"]), agent_actions[0, 44:66].tolist())
        self.assertIsNone(preview.get_task_progress())

    def test_invalid_targets_keep_previous_command_and_reset_discards_it(self):
        self.interface.send_joint_positions([0.3] * 66)
        initial, _ = self.interface.build_step_actions()
        invalid_joint_positions = ([0.0] * 65, [0.0] * 67, [0.0] * 65 + [float("nan")], [float("inf")] * 66)
        for targets in invalid_joint_positions:
            with self.assertRaises(ValueError):
                self.interface.send_joint_positions(targets)
        invalid_targets = (
            {},
            {"left_arm": [0.0] * 6},
            {"left_arm": [0.0] * 7, "right_arm": [math.nan] * 7},
            {"left_arm": [0.0] * 7, "chassis": [0.1, 0.0, 0.0]},
            {"arm_left": [0.0] * 7},
        )
        for targets in invalid_targets:
            with self.subTest(targets=targets), self.assertRaises(ValueError):
                self.interface.send_targets(targets)
            torch.testing.assert_close(self.interface.build_step_actions()[0], initial)
        self.interface.send_targets({"left_arm": [0.0] * 7, "chassis": [0.0, 0.0, 0.0]})
        self.interface.step()
        self.assertAlmostEqual(self.interface.get_joint_positions()[0], 0.3)
        self.interface.reset()
        self.interface.step()
        self.assertEqual(self.interface.get_joint_positions(), (0.125,) * 66)

    def test_agent_progress_observes_step_once_and_retains_deadline_until_reset(self):
        env = FakeEnv()
        task = {
            "id": "test",
            "episode_length_s": 0.02,
            "success": {
                "hold_s": 0.01,
                "all_of": [
                    {"predicate": "velocity_below_threshold", "subject_name": "cup", "linear_velocity_threshold": 1}
                ],
            },
        }
        velocity = torch.full((1, 3), 2.0)
        env.cfg = SimpleNamespace(d01_scene_metadata={"scene": {"task": task}})
        env.arena_world = SimpleNamespace(get_root_linear_velocity_w=lambda _: velocity)
        sim = D01SimulatorInterface(env, track_task=True)
        sim.step()
        for _ in range(4):
            self.assertFalse(sim.get_task_progress()["timed_out"])
        sim.step()
        self.assertTrue(sim.get_task_progress()["timed_out"])
        velocity.zero_()
        sim.step()
        self.assertFalse(sim.get_task_progress()["success"])
        sim.reset()
        sim.step()
        self.assertTrue(sim.get_task_progress()["success"])

    def test_automatic_reset_reports_native_fault_code(self):
        self.env.reset_on_step = True
        self.interface._position_action.last_step_status = torch.tensor([-2147483640], dtype=torch.int32)
        with self.assertRaisesRegex(HostFaultError, "Native control fault 0x80000008 at step 1"):
            self.interface.step()

    def test_control_hold_logs_only_when_held_parts_change(self):
        self.interface._position_action.status = torch.tensor([7], dtype=torch.int32)
        with patch("sharpa_d01.interface.simulator_interface._LOGGER.warning") as warning:
            self.interface.step()
            self.interface.step()
            self.assertEqual(warning.call_count, 1)
            self.assertEqual(warning.call_args.args[2], "torso,left_arm,right_arm")
            self.interface._position_action.status.zero_()
            self.interface.step()
            self.assertEqual(warning.call_count, 2)
            self.assertEqual(warning.call_args.args[2], "none (released)")

    def test_nonfinite_or_unavailable_measurements_are_missing(self):
        robot = self.env.scene["robot"]
        robot.data.joint_vel.torch[0, robot.names.index("left_arm_joint_1")] = math.nan
        frame = self.interface.get_states()[0]
        self.assertIsNone(frame.robot.left_arm.joint.velocity[0])
        self.env.common_step_counter += 1
        del robot.data.joint_vel
        self.assertEqual(self.interface.get_states()[0].robot.torso.velocity, (None,) * 8)

    def test_selection_and_no_camera_contract(self):
        self.assertEqual(self.interface.get_states([]), {})
        self.assertEqual(self.interface.get_images(), {0: {}})
        self.assertEqual(self.interface.get_images([], camera_ids=[]), {})
        for ids in ([1], [-1], [True], [0, 0], "0", ["0"]):
            with self.subTest(ids=ids), self.assertRaises(InvalidSelectionError):
                self.interface.get_states(ids)
        with self.assertRaises(InvalidSelectionError):
            self.interface.get_images(camera_ids=["head_left"])

    def test_stereo_images_reuse_owned_capture_and_keep_actual_step(self):
        from sharpa_d01.camera.cameras import HeadCamera

        names = ("head_camera_left", "head_camera_right")
        buffers = {name: torch.full((1, 360, 480, 3), value, dtype=torch.uint8) for name, value in zip(names, (17, 88))}
        config = HeadCamera().config
        width, height = config["image_size"]
        calibration_width, calibration_height = config["calibration_image_size"]
        for side, name in zip(("left", "right"), names):
            mount = config[side]
            matrix = mount["camera_matrix"]
            k1, k2, p1, p2, k3 = mount["distortion_coefficients"]
            distortion = SimpleNamespace(
                model="opencvPinhole",
                apply_lens_distortion=True,
                fx=matrix[0][0] * width / calibration_width,
                fy=matrix[1][1] * height / calibration_height,
                cx=matrix[0][2] * width / calibration_width,
                cy=matrix[1][2] * height / calibration_height,
                k1=k1,
                k2=k2,
                p1=p1,
                p2=p2,
                k3=k3,
            )
            self.env.scene[name] = SimpleNamespace(
                cfg=SimpleNamespace(
                    width=width,
                    height=height,
                    prim_path=f"{mount['parent_prim_path']}/{name}",
                    offset=SimpleNamespace(convention="ros", pos=mount["translation_m"], rot=mount["quaternion_xyzw"]),
                    spawn=SimpleNamespace(projection_type="pinhole", distortion=distortion),
                )
            )
        stream = SimpleNamespace(frames=buffers, capture_step=0, capture_count=1, capture_ready_event=None)
        self.env.d01_camera_stream = stream
        interface = D01SimulatorInterface(self.env)
        descriptors = interface.descriptor.cameras
        self.assertEqual([camera.camera_id for camera in descriptors], ["head_left", "head_right"])
        self.assertEqual((descriptors[0].width, descriptors[0].height), (480, 360))
        self.assertAlmostEqual(descriptors[0].intrinsics[0], 1057.3134146317684 / 4)
        first = interface.get_images()[0]
        self.assertEqual(first["head_left"].data.shape, (360, 480, 3))
        self.assertEqual(int(first["head_left"].data[0, 0, 0]), 17)
        self.assertEqual(int(first["head_right"].data[0, 0, 0]), 88)
        self.assertIs(interface.get_images()[0]["head_left"], first["head_left"])
        self.env.common_step_counter = 5
        stream.capture_step, stream.capture_count = 4, 2
        stream.frames = {name: torch.zeros_like(rgb) for name, rgb in buffers.items()}
        second = interface.get_images()[0]
        self.assertEqual(second["head_left"].sim_step, 4)
        self.assertEqual(int(first["head_left"].data[0, 0, 0]), 17)
        for cameras in (("head_left", "head_left"), ("unknown",), "head_left"):
            with self.assertRaises(InvalidSelectionError):
                interface.get_images(camera_ids=cameras)
        self.assertEqual(interface.get_images(camera_ids=[]), {0: {}})
        self.env.reset()
        stream.frames, stream.capture_step = {}, None
        self.assertEqual(interface.get_images()[0], {"head_left": None, "head_right": None})

    def test_partial_targets_hold_and_input_mutation(self):
        initial, _ = self.interface.build_step_actions()
        values = [0.25] * 7
        self.interface.send_targets({"left_arm": values})
        values[0] = 0.9
        self.interface.send_targets({"torso": [0.1] * 8})
        actions, targets = self.interface.build_step_actions()
        self.assertEqual(actions.shape, (1, 79))
        for index, name in enumerate(POSITION_JOINTS):
            if name in PART_JOINTS["left_arm"]:
                expected = 0.25
            elif name in PART_JOINTS["torso"]:
                expected = 0.1
            else:
                expected = initial[0, index].item()
            self.assertAlmostEqual(actions[0, index].item(), expected)
        self.assertEqual(actions[0, -4:].tolist(), [0.0] * 4)
        self.env.step(actions)
        self.env.scene["robot"].data.joint_pos.torch.add_(0.01)
        retained, repeated = self.interface.build_step_actions()
        torch.testing.assert_close(retained, actions)
        self.assertEqual(repeated, targets)

    def test_consumed_or_reset_parts_only_reappear_on_a_new_command(self):
        self.interface._native_processing = True
        set_masks = self.interface._position_action.set_command_masks = Mock()
        self.interface.send_targets({"right_arm": [0.25] * 7})
        self.interface.build_step_actions()
        first = set_masks.call_args.args[0]
        self.assertEqual(first.tolist(), [[0, 0, 1, 0, 0]])
        set_masks.call_args.kwargs["on_consumed"]()
        self.interface.build_step_actions()
        self.assertEqual(set_masks.call_args.args[0].tolist(), [[0, 0, 0, 0, 0]])
        self.interface.send_targets({"left_arm": [0.25] * 7})
        self.interface.reset()
        self.interface.send_targets({"right_arm": [0.5] * 7})
        self.interface.build_step_actions()
        self.assertEqual(set_masks.call_args.args[0].tolist(), [[0, 0, 1, 0, 0]])

    def test_returned_targets_carry_float32_rounding_and_limits(self):
        values = [0.01 * index for index in range(7)]
        self.interface.send_targets({"left_arm": values})
        actions, targets = self.interface.build_step_actions()
        for name, value in zip(PART_JOINTS["left_arm"], targets["left_arm"]):
            self.assertEqual(value, actions[0, POSITION_JOINTS.index(name)].item())
        before = self.interface.get_states()[0]
        self.interface.send_targets({"left_arm": [2.0] * 7})
        _, targets = self.interface.build_step_actions()
        self.assertEqual(targets["left_arm"], (1.0,) * 7)
        self.assertEqual(self.interface.get_states()[0], before)
        self.interface.send_targets({"left_arm": [-2.0] * 7})
        self.assertEqual(self.interface.step()["left_arm"], (-1.0,) * 7)

    def test_reset_invalidates_snapshot_and_old_targets_without_resetting_clock(self):
        self.interface.send_targets({"left_arm": [0.25] * 7})
        self.env.step(self.interface.build_step_actions()[0])
        old = self.interface.get_states()[0]
        self.env.reset()
        new = self.interface.get_states()[0]
        self.assertEqual((new.episode_id, new.sim_step), (2, 1))
        self.assertEqual(old.episode_id, 1)
        actions, _ = self.interface.build_step_actions()
        torch.testing.assert_close(actions[0, :75], torch.full((75,), 0.125))

    def test_wrong_thread_and_closed_environment(self):
        with ThreadPoolExecutor(1) as worker:
            with self.assertRaises(ThreadAccessError):
                worker.submit(self.interface.get_states).result()
            with self.assertRaises(ThreadAccessError):
                worker.submit(self.interface.send_targets, {"left_arm": [0.0] * 7}).result()
        self.env._is_closed = True
        with self.assertRaises(InterfaceClosedError):
            self.interface.get_states()

    def test_rejects_unsupported_environment_configuration(self):
        for field, value in (("num_envs", 2), ("active_episode_mask", torch.tensor([False]))):
            env = FakeEnv()
            setattr(env, field, value)
            with self.assertRaises(ValueError):
                D01SimulatorInterface(env)
        env = FakeEnv()
        env.action_manager.get_term("joint_positions").cfg.scale = 2.0
        with self.assertRaises(ValueError):
            D01SimulatorInterface(env)
        with self.assertRaises(ValueError):
            D01SimulatorInterface(FakeEnv(), arena_managed=True, track_task=True)
