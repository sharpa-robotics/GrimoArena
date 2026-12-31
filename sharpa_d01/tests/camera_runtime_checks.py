# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Bounded native checks for camera cadence, preview independence and reset freshness."""

import argparse
import math


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--viz", choices=("none", "ovrtx"), default="none")
    parser.add_argument("--camera_output_device", choices=("gpu", "cpu"), default="gpu")
    parser.add_argument("--robot_usd")
    parser.add_argument("--robot_config")
    parser.add_argument("--scene_config")
    args = parser.parse_args()
    args.num_envs = 2
    args.env_spacing = 10.0
    args.device = "cuda:0"
    args.seed = 42
    args.window_width = 1280
    args.window_height = 720
    args.enable_cameras = True
    args.camera_fps = 60.0

    from sharpa_d01.runtime import launch_d01

    with launch_d01(args) as env:
        import torch

        from sharpa_d01.camera.camera_stream import CAMERA_NAMES
        from sharpa_d01.examples.policy import StateCameraPolicy, WholeBodyPolicyCfg

        if args.viz == "ovrtx":
            from imgui_bundle import imgui

            if imgui.get_current_context() is not None:
                imgui.get_io().set_ini_filename(None)
        base = env.unwrapped
        observation, _ = env.reset()
        stream = base.d01_camera_stream
        start = stream.capture_count
        before = {name: base.scene[name].frame.torch.clone() for name in CAMERA_NAMES}
        policy = StateCameraPolicy(WholeBodyPolicyCfg())
        try:
            with torch.inference_mode():
                steps = round(1.0 / base.step_dt)
                assert math.isclose(steps * base.step_dt, 1.0)
                for _ in range(steps):
                    observation, *_ = env.step(policy.get_action(env, observation))
                assert stream.capture_count - start == 60
                for name in CAMERA_NAMES:
                    assert bool((base.scene[name].frame.torch - before[name] == 60).all()), name
                old = observation["cameras"]["frame_id"].clone()
                base._reset_idx(torch.tensor([0], device=base.device))
                assert not stream.frames, "Reset left pre-reset images in the cache"
                observation = base.observation_manager.compute()
                assert bool((observation["cameras"]["frame_id"] == old + 1).all())
                published = stream.capture_count
                base.observation_manager.compute()
                assert stream.capture_count == published, "Repeated reads caused another render"
                if args.viz == "none":
                    assert not base.sim.visualizers
                else:
                    assert len(base.sim.visualizers) == 1
                    viewer = base.sim.visualizers[0]
                    assert not viewer.is_closed
                    viewer._render_frame()
                    assert set(CAMERA_NAMES) <= viewer._viewer._image_logger._images.keys()
                    assert stream.capture_count == published, "Preview triggered another capture"
                    # Hiding all preview panels must not stop observation sampling.
                    viewer._camera_windows_visible = dict.fromkeys(CAMERA_NAMES, False)
                    for _ in range(10):
                        observation, *_ = env.step(policy.get_action(env, observation))
                    assert stream.capture_count == published + 2
            print(f"D01_CAMERA_CHECKS_OK viz={args.viz} delivery={args.camera_output_device}", flush=True)
        finally:
            policy.close()


if __name__ == "__main__":
    main()
