# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Check task pruning and direct reset writes in a native two-environment run."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene_config", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resets", type=int, default=12)
    parser.add_argument("--cameras", action="store_true")
    parser.add_argument("--viewer", action="store_true")
    args = parser.parse_args()
    from scene_builder.uniform_placement import DROP_M
    from sharpa_d01.camera.config import camera_config
    from sharpa_d01.runtime import launch_d01

    launch = SimpleNamespace(
        viz="ovrtx" if args.viewer else "none",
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
        control_backend="cuda",
    )
    with launch_d01(launch) as env:
        import torch
        from scipy.spatial.transform import Rotation

        from newton import ShapeFlags

        from scene_builder.snapshot import capture_scene_snapshot

        base = env.unwrapped
        env.reset()
        ids = torch.tensor([0], device=base.device)
        declarations = base.cfg.d01_scene_metadata["scene"]
        assets = {a["name"]: a for a in declarations["assets"]}
        dynamics = dict(base.scene.rigid_objects, **base.scene.articulations)
        model = base.sim.backend_manager.backend.model
        model_paths = [str(path) for path in (*model.body_label, *model.shape_label)]
        shape_flags = model.shape_flags.numpy()
        assert set(dynamics) == {"robot"} | {
            name for name, a in assets.items() if a["enabled"] and a["type"] in ("rigid", "kinematic", "articulation")
        }
        for name, a in assets.items():
            relative = "/" + (a["parent_id"] + "/" + a["prim_path"] if a["parent_id"] else name)
            if not a["enabled"]:
                assert name not in base.scene.keys(), name
                assert not any(relative + "/" in path or path.endswith(relative) for path in model_paths), name
            elif not a["visible"] or not a["collision_enabled"]:
                for index, path in enumerate(model.shape_label):
                    if relative + "/" not in path and not path.endswith(relative):
                        continue
                    if not a["visible"]:
                        assert not shape_flags[index] & ShapeFlags.VISIBLE, (name, path)
                    if not a["collision_enabled"]:
                        assert not shape_flags[index] & ShapeFlags.COLLIDE_SHAPES, (name, path)
        samples = []
        q_E_B = Rotation.from_quat(base.scene["robot"].data.default_root_state.torch[0, 3:7].cpu().numpy())
        q_E_H = Rotation.from_euler("z", q_E_B.as_euler("ZYX")[0])
        placement_rules = declarations["randomization"]["placement"]
        pose_groups = declarations["randomization"]["pose_groups"]
        for _ in range(args.resets):
            before = {name: obj.data.root_state_w.torch[1].clone() for name, obj in dynamics.items()}
            joints = {name: obj.data.joint_pos.torch[1].clone() for name, obj in base.scene.articulations.items()}
            base.reset(env_ids=ids)
            for name, obj in dynamics.items():
                torch.testing.assert_close(obj.data.root_state_w.torch[1], before[name], rtol=0, atol=0)
                torch.testing.assert_close(obj.data.root_state_w.torch[0, 7:], obj.data.default_root_state.torch[0, 7:])
            for name, obj in base.scene.articulations.items():
                torch.testing.assert_close(obj.data.joint_pos.torch[1], joints[name], rtol=0, atol=0)
                torch.testing.assert_close(obj.data.joint_pos.torch[0], obj.data.default_joint_pos.torch[0])
            snapshot = capture_scene_snapshot(env, [0])[0]
            sample = snapshot["randomization_sample"]
            group_offsets = {}
            for group, record in sample["pose_groups"].items():
                choice = record["choice"]
                if choice is not None:
                    assert record["offsets"] == pose_groups[group][choice], (group, choice)
                group_offsets.update(record["offsets"])
            poses = snapshot["samples"]["sharpa_d01.direct_placement"]
            for name, pose in poses.items():
                actual = dynamics[name].data.root_pose_w.torch[0].clone()
                actual[:3] -= base.scene.env_origins[0]
                torch.testing.assert_close(actual, torch.tensor(pose, device=base.device), rtol=1e-5, atol=1e-5)
                if name not in placement_rules:
                    assert any(
                        name in offsets for variants in pose_groups.values() for offsets in variants.values()
                    ), name
                offsets = sample["placement"].get(name, {})
                if "follow" in offsets:
                    continue
                nominal = dynamics[name].data.default_root_state.torch[0, :7].cpu().numpy()
                group = group_offsets.get(name, {})
                t_E_O = nominal[:3] + q_E_H.apply(group.get("offset_xyz_m", [0, 0, 0]))
                q_group_H = Rotation.from_euler("xyz", group.get("rotation_xyz_deg", [0, 0, 0]), degrees=True)
                q_E_O = q_E_H * q_group_H * q_E_H.inv() * Rotation.from_quat(nominal[3:])
                if offsets:
                    for key in ("offset_x_m", "offset_y_m", "yaw_offset_deg"):
                        low, high = placement_rules[name][key]
                        assert low - 1e-5 <= offsets[key] <= high + 1e-5, (name, key, offsets[key])
                    can_drop = name != "robot" and assets[name]["type"] != "kinematic"
                    drop_m = DROP_M if can_drop and not sample.get("nominal_fallback") else 0.0
                    t_E_O += q_E_H.apply([offsets["offset_x_m"], offsets["offset_y_m"], drop_m])
                    q_E_O = Rotation.from_euler("z", offsets["yaw_offset_deg"], degrees=True) * q_E_O
                torch.testing.assert_close(
                    actual[:3], torch.tensor(t_E_O, device=base.device, dtype=actual.dtype), rtol=0, atol=1e-5
                )
                assert (Rotation.from_quat(pose[3:]) * q_E_O.inv()).magnitude() < 2e-5, name
            samples.append(snapshot)
        for name, rule in declarations["randomization"]["placement"].items():
            if name not in dynamics or not rule["enabled"] or rule["follow"]:
                continue
            varies = any(rule[key][0] < rule[key][1] for key in ("offset_x_m", "offset_y_m", "yaw_offset_deg"))
            if varies and len(samples) > 1:
                assert len({tuple(s["samples"]["sharpa_d01.direct_placement"][name]) for s in samples}) > 1, name
        # Exercise rendering without advancing contact dynamics; layout feasibility is intentionally unchecked.
        base.sim.forward()
        if args.cameras or args.viewer:
            base.sim.render()
        if args.viewer and not args.cameras:
            from pxr import UsdGeom

            from sharpa_d01.runtime import read_ovrtx_frame

            frame = read_ovrtx_frame(base.sim)
            assert frame.shape == (launch.window_height, launch.window_width, 3)
            stage = base.scene.stage
            for asset in assets.values():
                if not asset["parent_id"]:
                    continue
                path = f"{base.scene.env_prim_paths[0]}/{asset['parent_id']}/{asset['prim_path']}"
                prim = stage.GetPrimAtPath(path)
                assert bool(prim and prim.IsActive()) == asset["enabled"], asset["name"]
                if asset["enabled"] and not asset["visible"]:
                    assert UsdGeom.Imageable(prim).ComputeVisibility() == "invisible"
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps({"scene": args.scene_config, "samples": samples, "dynamic_names": list(dynamics)}, indent=2)
        )
        print("GRIMO_RUNTIME_OK", args.scene_config, len(samples), flush=True)


if __name__ == "__main__":
    main()
