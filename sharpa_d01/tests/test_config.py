# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Check that simulation settings remain usable by Hydra experiment schemas."""

from omegaconf import OmegaConf

from sharpa_d01.config import CameraCaptureCfg


def test_camera_capture_schema_accepts_default_renderer():
    config = OmegaConf.structured(CameraCaptureCfg)
    config.head_image_size = [960, 720]
    settings = OmegaConf.to_object(config)
    assert settings.head_image_size == (960, 720)
    assert settings.renderer_cfg is None
    assert settings.wrist_enabled
    assert not settings.export_render


def test_camera_capture_schema_accepts_export_render():
    config = OmegaConf.structured(CameraCaptureCfg)
    config.export_render = True
    settings = OmegaConf.to_object(config)
    assert settings.export_render
    assert settings.renderer_cfg is None


def test_export_renderer_matches_export_profile():
    import json

    from sharpa_d01.recording.renderer_cfg import EXPORT_CONFIG, export_renderer_cfg

    render = json.loads(EXPORT_CONFIG.read_text())["render"]
    renderer_cfg = export_renderer_cfg()
    assert renderer_cfg.class_type == "sharpa_d01.recording.renderer:ReplayOVRTXRenderer"
    assert (renderer_cfg.max_bounces, renderer_cfg.dlss_mode) == (render["max_bounces"], render["dlss_mode"])
    assert not renderer_cfg.async_rendering


def test_physics_override_selects_cpu_sdk_without_mutating_defaults():
    from dataclasses import replace

    import pytest

    from sharpa_d01.config import load_robot_config
    from sharpa_d01.environment import D01EnvironmentCfg

    physics = load_robot_config().physics
    cfg = D01EnvironmentCfg()
    assert physics.solver == "mujoco_warp"
    native = replace(cfg, physics_solver="mujoco_cpu").with_physics_solver(physics)
    assert (native.physics_solver, native.control_backend) == ("mujoco_cpu", "cpu")
    assert cfg.with_physics_solver(replace(physics, solver="mujoco_cpu")).control_backend == "cpu"
    assert cfg.physics_solver is None and cfg.control_backend == "cuda"
    assert cfg.with_physics_solver(physics).physics_solver == "mujoco_warp"
    with pytest.raises(ValueError, match="Unknown D01 physics solver"):
        replace(cfg, physics_solver="fast")
    with pytest.raises(ValueError, match="Unknown D01 physics solver"):
        replace(physics, solver="unknown")


def test_physics_cli_aliases():
    import argparse

    from sharpa_d01.config import add_physics_argument

    parser = argparse.ArgumentParser()
    add_physics_argument(parser)
    assert parser.parse_args([]).physics_solver is None
    for option in ("--physics", "--physics_solver", "--physics-solver"):
        for value, expected in (("cpu", "mujoco_cpu"), ("GPU", "mujoco_warp"), ("mujoco_cpu", "mujoco_cpu")):
            assert parser.parse_args([option, value]).physics_solver == expected


def test_interactive_defaults_do_not_replace_policy_defaults():
    from sharpa_d01.config import interactive_physics_solver, load_robot_config
    from sharpa_d01.environment import D01EnvironmentCfg

    assert interactive_physics_solver(1) == "mujoco_cpu"
    assert interactive_physics_solver(2) == "mujoco_warp"
    physics = load_robot_config().physics
    policy = D01EnvironmentCfg().with_physics_solver(physics)
    assert physics.solver == policy.physics_solver == "mujoco_warp"
    assert policy.control_processing
    assert policy.control_backend == "cuda"
    assert physics.dt == 1 / 240 and physics.decimation == 8


def test_local_agent_selects_cpu_and_honors_explicit_solver_and_profiles():
    from unittest.mock import patch

    from sharpa_d01.interface import local

    for options, expected in [
        ({}, "mujoco_cpu"),
        ({"physics_solver": "mujoco_warp"}, "mujoco_warp"),
        ({"robot_config": "recorded.json"}, None),
        ({"robot_config": "recorded.json", "physics_solver": "mujoco_cpu"}, "mujoco_cpu"),
    ]:
        with patch.object(local, "launch_d01") as launch, patch.object(local, "D01SimulatorInterface"):
            with local.open_agent(**options):
                args = launch.call_args.args[0]
                assert args.physics_solver == expected and args.num_envs == 1
                assert args.device == "cuda:0"
