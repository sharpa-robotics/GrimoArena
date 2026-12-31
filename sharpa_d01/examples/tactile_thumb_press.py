# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Press a dynamic cube against D01's right thumb, then release it, using the actual tactile pipeline."""

import argparse
import csv
import json
import math
import numpy as np
import os
from dataclasses import asdict
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2

CUBE_HALF_M = 0.006


class ThumbPressVideo:
    """Encode simulation-time scene frames alongside every published fingertip feedback field."""

    width, height = 1600, 900

    def __init__(self, path, fps, seconds, tactile_manager):
        import imageio.v2 as imageio

        self.path, self.fps, self.seconds = path, fps, seconds
        self.tactile_manager = tactile_manager
        self.frames = 0
        self.history = []
        self.valid = tactile_manager.get_surface("right_thumb")["valid_mask"].cpu().numpy()
        self.writer = imageio.get_writer(
            str(path),
            fps=fps,
            codec="libx264",
            quality=8,
            pixelformat="yuv420p",
            macro_block_size=1,
            ffmpeg_params=["-movflags", "+faststart"],
        )
        self.colors = ((80, 150, 255), (120, 220, 100), (240, 160, 90), (230, 230, 230))

    def due(self, time_s):
        """Whether simulation time has reached the next video deadline."""
        return time_s + 1e-9 >= (self.frames + 1) / self.fps

    @staticmethod
    def text(canvas, text, x, y, scale=0.55, color=(215, 222, 231)):
        """Draw one readable label into the BGR video canvas."""
        cv2.putText(canvas, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)

    def write(self, scene_rgb, thumb, time_s, commanded_mm):
        """Encode one scene image and current cached image, depth, mask, force and timestamps."""
        assert scene_rgb is not None, "RTX did not produce a scene frame for video"
        canvas = np.full((self.height, self.width, 3), (24, 28, 35), dtype=np.uint8)
        # Keep the renderer aspect ratio and leave room for the scene labels.
        scene = cv2.cvtColor(scene_rgb, cv2.COLOR_RGB2BGR)
        h, w = scene.shape[:2]
        scale = min(900 / w, 740 / h)
        resized = cv2.resize(scene, (round(w * scale), round(h * scale)))
        x, y = (920 - resized.shape[1]) // 2, 85 + (740 - resized.shape[0]) // 2
        canvas[y : y + resized.shape[0], x : x + resized.shape[1]] = resized
        self.text(canvas, "D01 | DYNAMIC CUBE PRESS", 24, 35, 0.8)
        self.text(canvas, f"Simulation {time_s:.3f} s  |  target depth {commanded_mm:+.2f} mm", 24, 65)
        self.text(canvas, "12 mm cube / 0.1 kg / spring-damper drive / zero gravity", 24, 855)
        self.text(canvas, "Approach 0-2 s  |  Hold 2-3 s  |  Release 3-5 s  |  Rest 5-6 s (repeat)", 24, 880, 0.48)
        cv2.line(canvas, (925, 0), (925, self.height), (65, 73, 85), 1)

        image = thumb["image"][0].cpu().numpy()
        distance_mm = thumb["normal_distance_m"][0].cpu().numpy() * 1000
        mask = thumb["surface_contact_mask"][0].cpu().numpy()
        force = thumb["force6d"][0].cpu().numpy()
        geometry_time = thumb["geometry_time_s"][0, 0].item()
        force_time = thumb["force_time_s"][0, 0].item()
        distance_limit = min(4.0, self.tactile_manager.tactile_cfg.max_distance_m * 1000)
        gray = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        heat = cv2.applyColorMap(
            np.clip(distance_mm / distance_limit * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO
        )
        heat[~self.valid] = 0
        contact = np.zeros_like(gray)
        contact[mask] = (100, 220, 110)
        self.text(canvas, "RIGHT THUMB | SENSOR FEEDBACK", 945, 35, 0.7)
        self.text(canvas, self.tactile_manager.tactile_cfg.sites["right_thumb"]["frame_id"], 945, 65)
        self.text(canvas, f"Geometry {geometry_time:.3f} s  |  force {force_time:.3f} s", 945, 90)
        mode = "enabled" if self.tactile_manager.metadata["target_force_space"] else "preserved target mode"
        self.text(canvas, f"Target force-space: {mode}", 945, 115, 0.48)
        for column, (title, tile) in enumerate(
            (("Image [uint8]", gray), ("Exit depth [mm]", heat), ("Contact mask", contact))
        ):
            tx = 945 + column * 215
            self.text(canvas, title, tx, 155, 0.5)
            canvas[170:370, tx : tx + 200] = cv2.resize(tile, (200, 200), interpolation=cv2.INTER_NEAREST)
        self.text(canvas, "0                    255", 945, 396, 0.42)
        self.text(canvas, f"0                 {distance_limit:.1f} mm", 1160, 396, 0.42)
        self.text(canvas, f"True: {int(mask.sum())} pixels", 1375, 396, 0.44)
        self.text(canvas, f"Peak depth {distance_mm.max():.3f} mm  |  Image peak {int(image.max())}", 945, 430)
        self.text(canvas, f"Force in sensor S  |  norm {np.linalg.norm(force[:3]):.4f} N", 945, 465, 0.6)
        bar_limit = max(0.5, float(np.max(np.abs(force[:3]))) * 1.2)
        for axis, value in enumerate(force[:3]):
            by = 495 + 32 * axis
            self.text(canvas, f"F{'xyz'[axis]} {value:+.4f} N", 945, by, color=self.colors[axis])
            cv2.line(canvas, (1260, by - 7), (1555, by - 7), (65, 73, 85), 8)
            endpoint = round(1407 + 145 * value / bar_limit)
            cv2.line(canvas, (1407, by - 7), (endpoint, by - 7), self.colors[axis], 8)
            cv2.line(canvas, (1407, by - 16), (1407, by + 2), (235, 235, 235), 1)
        self.text(canvas, f"Bars: +/-{bar_limit:.2f} N", 1260, 595, 0.44)
        self.text(canvas, f"Mx/My/Mz: {force[3]:.1f} / {force[4]:.1f} / {force[5]:.1f} (unmodeled)", 945, 610, 0.48)
        self.history.append((time_s, *force[:3], float(np.linalg.norm(force[:3]))))
        self.draw_history(canvas)
        self.text(canvas, "Virtual skin exit depth; image is not force-calibrated", 945, 880, 0.46)
        self.writer.append_data(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
        self.frames += 1
        return canvas

    def draw_history(self, canvas):
        """Draw signed force components and their norm on a simulation-time axis."""
        left, top, width, height = 995, 670, 565, 155
        history = np.asarray(self.history)
        limit = max(0.5, float(np.max(np.abs(history[:, 1:]))) * 1.1)
        for tick in (-1, 0, 1):
            y = round(top + height * (1 - tick) / 2)
            cv2.line(canvas, (left, y), (left + width, y), (65, 73, 85), 1)
            self.text(canvas, f"{tick * limit:+.1f}", 945, y + 5, 0.4)
        for field, name in enumerate(("Fx", "Fy", "Fz", "norm")):
            self.text(canvas, name, 945 + field * 110, 650, 0.5, self.colors[field])
            x = left + np.clip(history[:, 0] / self.seconds, 0, 1) * width
            y = top + (1 - history[:, field + 1] / limit) * height / 2
            points = np.stack((x, y), axis=1).round().astype(np.int32)
            cv2.polylines(canvas, [points], False, self.colors[field], 1, cv2.LINE_AA)
        self.text(canvas, "0 s", left, top + height + 22, 0.42)
        self.text(canvas, f"{self.seconds:.1f} s", left + width - 45, top + height + 22, 0.42)

    def close(self):
        """Flush the H.264 MP4 encoder."""
        self.writer.close()


def commanded_depth(time_s):
    """Return a six-second smooth approach, hold, release and separated rest cycle in metres."""
    phase = time_s % 6.0
    if phase < 2.0:
        fraction = 0.5 - 0.5 * math.cos(math.pi * phase / 2.0)
    elif phase < 3.0:
        fraction = 1.0
    elif phase < 5.0:
        fraction = 0.5 + 0.5 * math.cos(math.pi * (phase - 3.0) / 2.0)
    else:
        fraction = 0.0
    return -0.003 + 0.011 * fraction


def configure_fixture(env_cfg, *, robot_config, render, tactile_cfg, headless):
    """Keep the robot base fixed and use zero gravity for a controlled force-driven probe."""
    from sharpa_d01.environment import configure_simulation

    configure_simulation(
        env_cfg, physics=robot_config.physics, render=render, tactile_cfg=tactile_cfg, viewer_focal_length=30.0
    )
    env_cfg.scene.robot.spawn.articulation_props.fix_root_link = True
    # Isaac Lab moves the articulation root to its parent when adding the world weld.
    env_cfg.scene.robot.articulation_root_prim_path = "/Geometry"
    env_cfg.sim.gravity = (0.0, 0.0, 0.0)
    env_cfg.sim.physics.load_visual_shapes = bool(env_cfg.sim.visualizer_cfgs)
    for visualizer in env_cfg.sim.visualizer_cfgs:
        visualizer.headless = headless
    return env_cfg


def build_fixture(args, cube_path, tactile_cfg):
    """Build the standard D01 embodiment and a single dynamic cube in Arena."""
    from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder
    from isaaclab_arena.environments.arena_env_builder_cfg import ArenaEnvBuilderCfg
    from isaaclab_arena.environments.isaaclab_arena_environment import IsaacLabArenaEnvironment
    from isaaclab_arena.tasks.no_task import NoTask
    from isaaclab_arena.utils.physics_backend import PhysicsBackend
    from scene_builder.builder import build_scene
    from scene_builder.config import SceneAssetCfg, SceneCfg, SceneLightCfg
    from sharpa_d01.config import RenderCfg, load_robot_config
    from sharpa_d01.robot.embodiment import D01Embodiment

    robot_config = load_robot_config(args.robot_config)
    scene = build_scene(
        SceneCfg(
            assets=[
                SceneAssetCfg(
                    name="press_cube",
                    usd_path=str(cube_path),
                    type="rigid",
                    t_E_O=[2.0, 0.0, 2.0],
                    q_E_O=[1.0, 0.0, 0.0, 0.0],
                    mass_kg=0.1,
                )
            ],
            light=SceneLightCfg(),
        )
    )
    definition = IsaacLabArenaEnvironment(
        name="d01_tactile_thumb_press",
        scene=scene,
        embodiment=D01Embodiment(robot_config=robot_config, tactile_cfg=tactile_cfg),
        task=NoTask(),
        default_physics_backend=PhysicsBackend.NEWTON,
        env_cfg_callback=partial(
            configure_fixture,
            robot_config=robot_config,
            render=RenderCfg(backend=args.viz if args.no_video else "ovrtx", width=1280, height=800),
            tactile_cfg=tactile_cfg,
            headless=args.viz == "none",
        ),
    )
    return ArenaEnvBuilder(
        definition,
        ArenaEnvBuilderCfg(
            num_envs=1,
            env_spacing=10.0,
            solve_relations=False,
            presets="newton",
            device=args.device,
            seed=42,
        ),
    ).make_registered()


def write_cube(path):
    """Create a temporary cube asset; robot USD and installed assets are read-only inputs."""
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    root = UsdGeom.Xform.Define(stage, "/Cube")
    stage.SetDefaultPrim(root.GetPrim())
    cube = UsdGeom.Cube.Define(stage, "/Cube/Collision")
    cube.CreateSizeAttr(2 * CUBE_HALF_M)
    cube.CreateDisplayColorAttr([Gf.Vec3f(0.15, 0.7, 0.25)])
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    stage.GetRootLayer().Save()


def run_press(env, args):
    """Drive the cube with a Cartesian spring/damper and record real observations at tactile deadlines."""
    import torch
    from scipy.spatial.transform import Rotation

    import warp as wp
    from isaaclab.utils.math import compute_pose_error

    from sharpa_d01.robot.joints import POSITION_JOINTS

    base = env.unwrapped
    obs, _ = env.reset()
    robot, cube, tactile_manager = base.scene["robot"], base.scene["press_cube"], base.d01_tactile_manager
    ids, _ = robot.find_joints(POSITION_JOINTS, preserve_order=True)
    action = torch.cat((robot.data.default_joint_pos.torch[:, ids], torch.zeros((1, 4), device=base.device)), dim=1)
    surface = tactile_manager.get_surface("right_thumb")
    valid = surface["valid_mask"].cpu().numpy()
    height, width = valid.shape
    indices = np.flatnonzero(valid)
    rows, cols = np.unravel_index(indices, (height, width))
    pixel = indices[np.argmin((rows - height / 2) ** 2 + (cols - width / 2) ** 2)]
    T_W_DP_raw = surface["T_W_DP"][0].cpu().numpy()
    T_W_DP = wp.transform(T_W_DP_raw[:3], T_W_DP_raw[3:])
    p_W = torch.tensor(
        np.asarray(wp.transform_point(T_W_DP, wp.vec3(*surface["points_DP"].reshape(-1, 3)[pixel].cpu().numpy()))),
        device=base.device,
    ).reshape(1, 3)
    inward_W = torch.tensor(
        np.asarray(wp.transform_vector(T_W_DP, wp.vec3(*surface["normals_DP"].reshape(-1, 3)[pixel].cpu().numpy()))),
        device=base.device,
    ).reshape(1, 3)
    R_W_C, _ = Rotation.align_vectors([inward_W[0].cpu().numpy()], [[0.0, 0.0, 1.0]])
    q_W_C = torch.tensor(R_W_C.as_quat(), dtype=torch.float32, device=base.device).reshape(1, 4)
    t_W_C = p_W + inward_W * (commanded_depth(0.0) - CUBE_HALF_M)
    cube.write_root_pose_to_sim(torch.cat((t_W_C, q_W_C), dim=1))
    cube.write_root_velocity_to_sim(torch.zeros((1, 6), device=base.device))
    tactile_manager.reset(time_s=base.common_step_counter * base.step_dt)
    if base.sim.visualizers:
        tangent_W = torch.tensor(R_W_C.apply([1.0, 0.0, 0.0]), device=base.device).reshape(1, 3)
        eye_W = p_W - 0.09 * inward_W + 0.06 * tangent_W
        for visualizer in base.sim.visualizers:
            # Keep this diagnostic session from overwriting the shared viewer layout.
            if args.viz != "none":
                visualizer._viewer.register_ui_callback(
                    lambda imgui: imgui.get_io().set_ini_filename(None), position="side"
                )
            visualizer.set_camera_view(tuple(eye_W[0].tolist()), tuple(p_W[0].tolist()))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    scene_saved = False
    trace, peak_image = [], None
    last_time, peak_distance = -1.0, -1.0
    video = None
    if not args.no_video:
        assert 0 < args.video_fps <= 1 / base.step_dt
        video = ThumbPressVideo(args.output_dir / "thumb_press.mp4", args.video_fps, args.seconds, tactile_manager)
    steps = math.ceil(args.seconds / base.step_dt)
    try:
        for step in range(steps):
            time_s = step * base.step_dt
            target_W = p_W + inward_W * (commanded_depth(time_s) - CUBE_HALF_M)
            t_error_W, axis_angle_W = compute_pose_error(
                cube.data.root_pos_w.torch,
                cube.data.root_quat_w.torch,
                target_W,
                q_W_C,
            )
            force_W = 100.0 * t_error_W - 3.0 * cube.data.root_lin_vel_w.torch
            torque_W = 0.003 * axis_angle_W - 0.0001 * cube.data.root_ang_vel_w.torch
            cube.permanent_wrench_composer.set_forces_and_torques_index(
                forces=force_W[:, None],
                torques=torque_W[:, None],
                is_global=True,
            )
            obs, *_ = env.step(action)
            thumb = tactile_manager.get_fingertip(obs, "right_thumb")
            sample_time = thumb["geometry_time_s"][0, 0].item()
            if sample_time != last_time:
                last_time = sample_time
                distance = thumb["normal_distance_m"][0].max().item()
                force_S = thumb["force6d"][0, :3]
                record = {
                    "time_s": sample_time,
                    "force_time_s": thumb["force_time_s"][0, 0].item(),
                    "commanded_depth_mm": commanded_depth(time_s) * 1000,
                    "max_distance_mm": distance * 1000,
                    "contact_pixels": int(thumb["surface_contact_mask"][0].sum().item()),
                    "force_x_n": force_S[0].item(),
                    "force_y_n": force_S[1].item(),
                    "force_z_n": force_S[2].item(),
                    "force_norm_n": force_S.norm().item(),
                }
                trace.append(record)
                if distance > peak_distance:
                    peak_distance = distance
                    peak_image = thumb["image"][0].cpu().numpy().copy()
                if len(trace) % 10 == 1:
                    print(json.dumps(record), flush=True)
            if video is not None and video.due((step + 1) * base.step_dt):
                scene_rgb = base.sim.visualizers[0].render_rgb_array()
                canvas = video.write(scene_rgb, thumb, (step + 1) * base.step_dt, commanded_depth(time_s) * 1000)
                if 2.5 <= time_s < 2.5 + base.step_dt * 4:
                    cv2.imwrite(str(args.output_dir / "video_preview.png"), canvas)
            if base.sim.visualizers and time_s >= 2.5 and not scene_saved:
                frame = base.sim.visualizers[0].render_rgb_array()
                assert frame is not None, "Viewer did not produce a framebuffer"
                cv2.imwrite(str(args.output_dir / "press_scene.png"), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
                scene_saved = True
            if args.viz != "none" and any(not v.is_running() for v in base.sim.visualizers):
                break
    finally:
        if video is not None:
            video.close()
    with (args.output_dir / "trace.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=trace[0].keys())
        writer.writeheader()
        writer.writerows(trace)
    cv2.imwrite(str(args.output_dir / "peak_tactile.png"), cv2.applyColorMap(peak_image, cv2.COLORMAP_INFERNO))
    summary = {
        "samples": len(trace),
        "max_distance_mm": max(r["max_distance_mm"] for r in trace),
        "max_force_n": max(r["force_norm_n"] for r in trace),
        "target_force_space": tactile_manager.metadata["target_force_space"],
        "robot_base_fixed": robot.is_fixed_base,
        "drive": "dynamic 0.1 kg cube, Cartesian spring/damper, zero gravity",
        "tactile_config": asdict(tactile_manager.tactile_cfg),
        "video": (
            {"path": str(video.path), "fps": video.fps, "frames": video.frames, "size": [video.width, video.height]}
            if video is not None
            else None
        ),
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if args.check:
        assert robot.is_fixed_base
        assert all(math.isfinite(r["force_norm_n"]) for r in trace)
        assert summary["max_force_n"] > 0.001, summary
        assert summary["max_distance_mm"] > 0.1, summary
        assert any(
            r["time_s"] < 0.3 and r["contact_pixels"] == 0 and r["force_norm_n"] < 1e-4 for r in trace
        ), "Initial separation failed"
        assert any(
            r["time_s"] > 5.5 and r["contact_pixels"] == 0 and r["force_norm_n"] < 1e-4 for r in trace
        ), "Release failed"
    print(json.dumps({"thumb_press": "passed" if args.check else "completed", **summary}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--viz", choices=("ovrtx", "none"), default="ovrtx")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seconds", type=float, default=6.0)
    parser.add_argument("--robot_config", default="")
    parser.add_argument(
        "--tactile_config", default="", help="Tactile JSON; defaults to sharpa_d01/tactile/tactile_config.json"
    )
    parser.add_argument("--output_dir", type=Path, default=Path("outputs/sharpa_d01/thumb_press"))
    parser.add_argument("--no_video", action="store_true", help="Disable MP4 recording")
    parser.add_argument("--video_fps", type=int, default=30, help="Video frames per simulation second")
    parser.add_argument("--check", action="store_true", help="Check initial separation, contact, and final release")
    args = parser.parse_args()
    assert args.seconds > 0
    assert not args.check or args.seconds >= 6.0, "--check requires a complete six-second cycle"
    from sharpa_d01.runtime import launch_runtime
    from sharpa_d01.tactile.config import load_tactile_config

    if args.viz == "none" and not args.no_video:
        os.environ["PYGLET_HEADLESS"] = "1"
    tactile_cfg = load_tactile_config(args.tactile_config)
    tactile_cfg.sites = {"right_thumb": tactile_cfg.sites["right_thumb"]}
    tactile_cfg.compliance["sites"] = [s for s in tactile_cfg.compliance["sites"] if s == "right_thumb"]
    with launch_runtime(args.device), TemporaryDirectory(prefix="d01-thumb-press-") as directory:
        from isaaclab_arena.evaluation.resource_cleanup import close_environment

        cube_path = Path(directory) / "cube.usda"
        write_cube(cube_path)
        env = build_fixture(args, cube_path, tactile_cfg)
        try:
            run_press(env, args)
        finally:
            close_environment(env)


if __name__ == "__main__":
    main()
