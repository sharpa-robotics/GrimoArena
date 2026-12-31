# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""CPU tests for direct USD parameters, configuration and reset ownership."""

import json
import os
import torch
import unittest
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sharpa_d01.config import (
    ControlCfg,
    RenderCfg,
    asset_path,
    load_robot_config,
    read_joint_parameters,
    robot_config_path,
)
from sharpa_d01.robot.events import reset_robot_state
from sharpa_d01.robot.joints import ACTION_NAMES, ACTION_UNITS, ALL_JOINTS, OBSERVATION_NAMES


class ContractTests(unittest.TestCase):
    def test_control_contract(self):
        self.assertEqual(len(set(ACTION_NAMES)), 79)
        self.assertEqual(ACTION_UNITS.count("m"), 4)
        self.assertEqual(ACTION_UNITS[-4:], ("rad/s",) * 4)
        self.assertEqual(len(OBSERVATION_NAMES), 158)
        source = {"stiffness": 1000.0, "damping": 1000.0, "max_force": 12.0, "armature": 0.01}
        cfg = load_robot_config().control
        cfg.kp["left_arm_joint_1"] = 500.0
        cfg.kp["left_thumb_IP"] = 1.0
        cfg.kd["left_thumb_IP"] = 0.0
        self.assertEqual(cfg.joint_parameters("left_arm_joint_1", source), (500.0, 30, 12.0, 0.01))
        self.assertEqual(cfg.joint_parameters("right_arm_joint_1", source)[0], 400.0)
        self.assertEqual(cfg.joint_parameters("left_thumb_IP", source)[:2], (1.0, 0.0))
        # Reading a new configuration never reuses mutable settings from an earlier load.
        self.assertEqual(load_robot_config().control.kp["left_arm_joint_1"], 400.0)

    def test_usd_limits_take_priority_including_zero_and_infinity(self):
        cfg = load_robot_config().control
        source = {"max_force": None, "armature": 0.01}
        self.assertEqual(cfg.joint_parameters("JT16_steer_joint", source)[2], 10.0)
        with self.assertRaisesRegex(ValueError, "no USD maxForce"):
            cfg.joint_parameters("left_thumb_IP", source)
        for effort in (0.0, 5.0, float("inf")):
            self.assertEqual(cfg.joint_parameters("JT16_steer_joint", {**source, "max_force": effort})[2], effort)

    def test_invalid_configuration(self):
        config = load_robot_config()
        for field_name in ("kp", "kd"):
            for value in (-1, float("nan"), float("inf"), True, "3"):
                invalid = asdict(config.control)
                invalid[field_name]["neck_joint_1"] = value
                with self.subTest(field=field_name, value=value), self.assertRaises(ValueError):
                    ControlCfg(**invalid)
            invalid = asdict(config.control)
            del invalid[field_name]["neck_joint_1"]
            with self.assertRaisesRegex(ValueError, "missing joints.*neck_joint_1"):
                ControlCfg(**invalid)
        with self.assertRaisesRegex(ValueError, "unknown joints.*typo"):
            replace(config.control, kp={**config.control.kp, "typo": 1.0})
        for kwargs in ({"dt": 0}, {"dt": float("inf")}, {"decimation": 0}, {"iterations": True}):
            with self.assertRaises(ValueError):
                replace(config.physics, **kwargs)
        with self.assertRaisesRegex(ValueError, "unit quaternion"):
            replace(config.initial_state, q_E_B=[0, 0, 0, 0])
        with self.assertRaisesRegex(ValueError, "missing joints"):
            replace(config.initial_state, joint_pos={})
        with self.assertRaises(ValueError):
            RenderCfg(backend="kit")
        for margin in (-0.1, float("nan"), True):
            with self.assertRaises(ValueError):
                replace(config.control, target_limit_margin_deg={"lower_body_joint_2": margin})
        with self.assertRaisesRegex(ValueError, "motion joints"):
            replace(config.control, target_limit_margin_deg={"chassis_slider_joint_1": 0.1})

    def test_passive_friction_preserves_armature_and_rejects_invalid_values(self):
        cfg = load_robot_config().control
        source = {"max_force": 12.0, "armature": 0.37}
        for field_name in ("friction", "viscous_friction"):
            tuned = replace(cfg, **{field_name: {"left_pinky_CMC": 0.017}})
            self.assertEqual(tuned.joint_parameters("left_pinky_CMC", source)[3], 0.37)
            for value in (-1, float("nan"), float("inf"), True, "0.1"):
                with self.subTest(field=field_name, value=value), self.assertRaises(ValueError):
                    replace(cfg, **{field_name: {"left_pinky_CMC": value}})
            with self.assertRaisesRegex(ValueError, "unknown joints"):
                replace(cfg, **{field_name: {"typo": 0.01}})

    def test_json_path_and_schema(self):
        config = load_robot_config()
        with TemporaryDirectory() as directory:
            path = Path(directory) / "robot.json"
            data = asdict(config)
            data["control"]["kp"]["neck_joint_1"] = 123.0
            data["physics"]["dt"] = 0.004
            data["initial_state"]["t_E_B"] = [1.0, 2.0, 3.0]
            path.write_text(json.dumps(data))
            custom = load_robot_config(path)
            self.assertEqual(custom.control.kp["neck_joint_1"], 123.0)
            self.assertEqual(custom.physics.dt, 0.004)
            self.assertEqual(custom.initial_state.t_E_B, [1.0, 2.0, 3.0])
            self.assertTrue(robot_config_path().is_file())
            for invalid in (
                {**data, "typo": {}},
                {"control": data["control"]},
                {**data, "control": {**data["control"], "typo": 1}},
            ):
                path.write_text(json.dumps(invalid))
                with self.assertRaisesRegex(ValueError, "Invalid D01 configuration"):
                    load_robot_config(path)
            path.write_text('{"control": {}, "control": {}}')
            with self.assertRaisesRegex(ValueError, "Duplicate JSON key"):
                load_robot_config(path)

    def test_asset_path_configuration_and_overrides(self):
        with TemporaryDirectory() as directory, patch.dict(os.environ, {}, clear=True):
            root = Path(directory)
            config_path = root / "robot.json"
            data = json.loads(robot_config_path().read_text())
            data["robot_usd"] = "assets/custom.usdc"
            config_path.write_text(json.dumps(data))
            configured = root / data["robot_usd"]
            configured.parent.mkdir()
            configured.touch()
            config = load_robot_config(config_path)
            self.assertEqual(asset_path(robot_config=config), configured)
            override = root / "override.usdc"
            override.touch()
            with patch.dict(os.environ, {"SHARPA_D01_USD": str(override)}):
                self.assertEqual(asset_path(robot_config=config), override)
                self.assertEqual(asset_path(configured, config), configured)
            configured.unlink()
            with self.assertRaisesRegex(FileNotFoundError, "D01 USD missing"):
                asset_path(robot_config=config)
            for invalid in ("", None, 123):
                data["robot_usd"] = invalid
                config_path.write_text(json.dumps(data))
                with self.assertRaisesRegex(ValueError, "robot_usd must be"):
                    load_robot_config(config_path)

    def test_demo_uses_default_configured_asset(self):
        from sharpa_d01.examples.demo import main

        arguments = ["demo", "--viz", "ovrtx", "--num_envs", "4", "--enable_cameras", "--steps", "10000"]
        with (
            patch.dict(os.environ, {}, clear=True),
            patch("sys.argv", arguments),
            patch("sharpa_d01.config.Path.is_file", return_value=True),
            patch("sharpa_d01.experiment_runner.main", return_value=0) as runner,
        ):
            self.assertEqual(main(), 0)
        command = runner.call_args.args[0]
        expected = robot_config_path().parents[1] / "assets/d01_robot.usdc"
        self.assertIn(  # codespell:ignore assertin
            f"runs.motion.environment.robot_usd={json.dumps(str(expected))}", command
        )
        self.assertIn("runs.motion.environment_builder.num_envs=4", command)  # codespell:ignore assertin
        self.assertIn("runs.motion.environment.enable_cameras=true", command)  # codespell:ignore assertin

        from pxr import Sdf, Usd, UsdPhysics

        with TemporaryDirectory() as directory:
            usd = Path(directory) / "robot.usda"
            stage = Usd.Stage.CreateNew(str(usd))
            for name in ALL_JOINTS:
                linear = "slider_joint" in name
                joint_type = UsdPhysics.PrismaticJoint if linear else UsdPhysics.RevoluteJoint
                joint = joint_type.Define(stage, f"/Robot/{name}")
                drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "linear" if linear else "angular")
                # The robot works even when the asset no longer authors kp/kd.
                drive.CreateMaxForceAttr(12.0)
                joint.GetPrim().CreateAttribute("physxJoint:armature", Sdf.ValueTypeNames.Float).Set(0.5)
            stage.GetRootLayer().Save()
            original = usd.read_bytes()
            parameters = read_joint_parameters(usd)
            self.assertEqual(set(parameters), set(ALL_JOINTS))
            self.assertEqual(parameters["left_thumb_IP"], {"max_force": 12.0, "armature": 0.5})
            control = load_robot_config().control
            control.kp["left_thumb_IP"] = 1.0
            control.kd["left_thumb_IP"] = 0.2
            self.assertEqual(
                control.joint_parameters("left_thumb_IP", parameters["left_thumb_IP"]), (1.0, 0.2, 12.0, 0.5)
            )
            self.assertEqual(usd.read_bytes(), original)
            self.assertFalse(usd.with_suffix(".json").exists())
            # An old or invalid sidecar must have no effect on the current USD.
            usd.with_suffix(".json").write_text("obsolete, not JSON")
            drive = UsdPhysics.DriveAPI(stage.GetPrimAtPath("/Robot/left_thumb_IP"), "angular")
            drive.GetMaxForceAttr().Set(25.0)
            drive.CreateStiffnessAttr(999.0)
            drive.CreateDampingAttr(999.0)
            stage.GetRootLayer().Save()
            parameters = read_joint_parameters(usd)
            self.assertEqual(
                control.joint_parameters("left_thumb_IP", parameters["left_thumb_IP"]), (1.0, 0.2, 25.0, 0.5)
            )
            drive.GetMaxForceAttr().Clear()
            stage.GetRootLayer().Save()
            self.assertIsNone(read_joint_parameters(usd)["left_thumb_IP"]["max_force"])

    def test_reset_touches_only_selected_robot_instances(self):
        defaults = torch.zeros(3, 13)
        defaults[:, 6] = 1
        robot = Mock()
        robot.data = SimpleNamespace(
            default_root_state=SimpleNamespace(torch=defaults),
            default_joint_pos=SimpleNamespace(torch=torch.arange(6).reshape(3, 2).float()),
            default_joint_vel=SimpleNamespace(torch=torch.zeros(3, 2)),
        )
        other = Mock()
        origins = torch.tensor([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0], [10.0, 0.0, 0.0]])

        class Scene(dict):
            env_origins = origins

        env = SimpleNamespace(scene=Scene(robot=robot, other=other))
        selected = torch.tensor([1])
        reset_robot_state(env, selected)
        pose = robot.write_root_pose_to_sim.call_args.args[0]
        torch.testing.assert_close(pose[:, :3], origins[1:2])
        torch.testing.assert_close(robot.write_joint_state_to_sim.call_args.args[0], torch.tensor([[2.0, 3.0]]))
        for method in (robot.write_root_pose_to_sim, robot.write_root_velocity_to_sim, robot.write_joint_state_to_sim):
            self.assertIs(method.call_args.kwargs["env_ids"], selected)
        self.assertEqual(other.mock_calls, [])
        torch.testing.assert_close(defaults[:, :3], torch.zeros(3, 3))


if __name__ == "__main__":
    unittest.main()
