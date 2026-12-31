# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Check seeded scene resets, local isolation, snapshots and appearance restoration in Newton."""

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cameras", action="store_true")
    parser.add_argument("--resets", type=int, default=12)
    parser.add_argument("--scene_config", help="A Grimo task with a randomized robot and rigid object; defaults to T01")
    args = parser.parse_args()
    from sharpa_d01.camera.config import camera_config
    from sharpa_d01.runtime import launch_d01

    launch = SimpleNamespace(
        viz="none",
        window_width=800,
        window_height=600,
        robot_usd=None,
        robot_config=None,
        device="cuda:0",
        num_envs=2,
        env_spacing=10.0,
        seed=42,
        scene_config=args.scene_config,
        control_processing=False,
        enable_cameras=args.cameras,
        camera_groups=("head",),
        head_camera=camera_config("head", [128, 96]),
        camera_fps=30.0,
    )
    with launch_d01(launch) as env:
        import torch

        from scene_builder.snapshot import capture_scene_snapshot, restore_material_snapshot

        base = env.unwrapped
        env.reset()
        ids = torch.tensor([0], device=base.device)
        scene = base.cfg.d01_scene_metadata["scene"]
        rules = scene["randomization"]["placement"]
        prop_name = next(
            asset["name"]
            for asset in scene["assets"]
            if asset["type"] == "rigid"
            and asset["enabled"]
            and rules.get(asset["name"], {}).get("enabled")
            and not rules[asset["name"]].get("follow")
        )
        robot, prop = base.scene["robot"], base.scene[prop_name]
        samples, seconds = [], []
        for _ in range(args.resets):
            other_robot = robot.data.root_pose_w.torch[1].clone()
            other_prop = prop.data.root_pose_w.torch[1].clone()
            other_material = capture_scene_snapshot(env, [1])[0]
            started = time.perf_counter()
            base.reset(env_ids=ids)
            seconds.append(time.perf_counter() - started)
            assert torch.equal(robot.data.root_pose_w.torch[1], other_robot)
            assert torch.equal(prop.data.root_pose_w.torch[1], other_prop)
            assert capture_scene_snapshot(env, [1])[0] == other_material
            snapshot = capture_scene_snapshot(env, [0])[0]
            reset_draw = snapshot["randomization_sample"]["placement"]
            for name in ("robot", prop_name):
                pose = snapshot["samples"]["sharpa_d01.direct_placement"][name]
                actual = base.scene[name].data.root_pose_w.torch[0].clone()
                actual[:3] -= base.scene.env_origins[0]
                torch.testing.assert_close(actual, torch.tensor(pose, device=base.device, dtype=actual.dtype))
                for key in ("offset_x_m", "offset_y_m", "yaw_offset_deg"):
                    lo, hi = rules[name][key]
                    assert lo - 1e-5 <= reset_draw[name][key] <= hi + 1e-5
            samples.append({
                "robot": robot.data.root_pose_w.torch[0].tolist(),
                prop_name: prop.data.root_pose_w.torch[0].tolist(),
                "snapshot": snapshot,
            })
        assert len({tuple(sample["robot"]) for sample in samples}) > 1
        restore_material_snapshot(env, samples[0]["snapshot"], 0)
        assert capture_scene_snapshot(env, [0])[0]["materials"] == samples[0]["snapshot"]["materials"]
        report = {"samples": samples, "reset_seconds": seconds, "cameras": args.cameras}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2))
        print(
            "D01_SCENE_CHECK_OK",
            json.dumps({"max_reset_seconds": max(seconds), "samples": len(samples)}),
            flush=True,
        )


if __name__ == "__main__":
    main()
