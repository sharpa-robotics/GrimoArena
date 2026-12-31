# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Preview a custom D01 scene or switch between Grimo tasks in a third-person OVRTX window.

The robot starts at the teleoperation Home pose; the page adjusts its joints through the preview's joint panel.
"""

import argparse
import asyncio
import json
import os
import signal
import sys
import tempfile
from contextlib import suppress
from dataclasses import asdict
from pathlib import Path

from aiohttp import ClientError, ClientSession, ClientTimeout, web
from yarl import URL

from scene_builder.config import load_scene_config
from sharpa_d01.config import (
    PHYSICS_SOLVERS,
    PREVIEW_QUALITIES,
    add_physics_argument,
    asset_path,
    interactive_physics_solver,
)
from sharpa_d01.preview.preview_robot import robot_mesh_bytes
from sharpa_d01.preview.task_overlay import PREVIEW_REVISION_ENV, WEB_PANEL_URL_ENV

REPO = Path(__file__).resolve().parents[2]
TASKS = REPO / "projects" / "grimo" / "scenes"
FULL_ROOM = "full_room.json"
"""Room scene without a task that holds every dynamic object of the Grimo tasks."""
DEFAULT_EYE = (-1.4, -1.9, 1.85)
DEFAULT_LOOKAT = (0.45, 0.0, 0.9)
"""Third-person camera points in the robot base frame for scenes without a viewer."""
READY_MARK = b"D01 joint panel:"
"""Printed by the joint panel policy once the environment is built and the first control step runs."""

PAGE_PATH = Path(__file__).with_name("task_preview.html")
DYNAMIC_TYPES = ("rigid", "articulation")


async def stop_child(child):
    """Wait for the old preview to release its GPU and socket before starting another."""
    if child is None:
        return
    loop = asyncio.get_running_loop()
    for sig, timeout in ((signal.SIGINT, 20), (signal.SIGTERM, 5)):
        try:
            os.killpg(child.pid, sig)
            deadline = loop.time() + timeout
            while loop.time() < deadline:
                os.killpg(child.pid, 0)
                await asyncio.sleep(0.05)
        except ProcessLookupError:
            break
    else:
        with suppress(ProcessLookupError):
            os.killpg(child.pid, signal.SIGKILL)
    await child.wait()


def catalog_entry(path, scene_id="LOCAL", name_zh=None, name_en=None):
    """Return one scene's id, names and its loaded, visible objects, split into dynamic and static."""
    dynamic, static = [], []
    config = json.loads(path.read_text(encoding="utf-8"))
    task = config.get("task") or {}
    translations = {}
    if task:
        scene_id = task["id"]
        name_zh = name_en = task["name"]
        # Keep display translations out of the task definition sent to the policy and evaluator.
        language_file = path.parent / "i18n" / path.name
        if language_file.is_file():
            translations = json.loads(language_file.read_text(encoding="utf-8"))
    for asset in config["assets"]:
        shown = asset.get("enabled", True) and asset.get("visible", True)
        kind = asset.get("type", "static")
        if not shown or kind == "background":
            continue
        if kind in DYNAMIC_TYPES:
            dynamic.append({"name": asset["name"], "jointed": kind == "articulation"})
        else:
            static.append(asset["name"])
    return {
        "path": path.name,
        "id": scene_id,
        "name_zh": name_zh or path.stem,
        "name_en": name_en or path.stem,
        "dynamic": dynamic,
        "static": static,
        "task": task,
        "translations": translations,
        "randomization": config.get("randomization", {}),
    }  # fmt: skip


def preview_randomization(source, directory, changes):
    """Validate a session-only layout edit and keep all source asset references absolute."""
    if not isinstance(changes, dict) or changes.keys() - {"enabled", "seed", "placement"}:
        raise ValueError("Only enabled, seed and placement may be edited")
    scene = asdict(load_scene_config(source))
    rules = scene["randomization"]
    for key in ("enabled", "seed"):
        if key in changes:
            rules[key] = changes[key]
    placement = changes.get("placement", {})
    if not isinstance(placement, dict) or placement.keys() - rules["placement"].keys():
        raise ValueError("Choose a configured placement target")
    for name, fields in placement.items():
        if not isinstance(fields, dict) or fields.keys() - {"enabled", "offset_x_m", "offset_y_m", "yaw_offset_deg"}:
            raise ValueError(f"Invalid placement fields for {name}")
        rules["placement"][name].update(fields)
    if scene["robot"] is None:
        del scene["robot"]
    if "viewer" not in json.loads(source.read_text(encoding="utf-8")):
        del scene["viewer"]
    target = Path(tempfile.mkdtemp(dir=directory, prefix="layout_")) / source.name
    target.write_text(json.dumps(scene, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    load_scene_config(target)
    return target, rules


def task_catalog():
    """Return the full room followed by each Grimo task scene."""
    entries = [catalog_entry(TASKS / FULL_ROOM, "ALL", "全量资产（带动力学）", "All assets with dynamics")]
    for path in sorted(TASKS.glob("T*.json")):
        entries.append(catalog_entry(path))
    return entries


class PreviewSupervisor:
    """Run one third-person preview process and replace it when another task is selected."""

    def __init__(self, args):
        self.args = args
        if args.scene_config is None:
            self.scene_dir = TASKS
            self.initial_scene = args.scene
            self.scenes = task_catalog()
        else:
            scene = args.scene_config.expanduser().resolve(strict=True)
            self.scene_dir = scene.parent
            self.initial_scene = scene.name
            self.scenes = [catalog_entry(scene)]
        self.paths = {scene["path"] for scene in self.scenes}
        self.web_url = ""
        self.child = None
        self.current = None
        self.switching = False
        self.layout = None
        self._layout_path = None
        self.physics_solver = getattr(args, "physics_solver", None) or interactive_physics_solver(1)
        self.render_quality = args.render_quality
        self.revision = 0
        self.ready = False
        self.lock = asyncio.Lock()
        self.log_dir = Path(tempfile.mkdtemp(prefix="d01_task_preview_"))

    def preview_command(self, path, override=None, *, physics_solver=None, render_quality=None):
        """Return the demo command that previews one task scene in the third-person window."""
        scene = override or self.scene_dir / path
        command = [
            sys.executable, "-m", "sharpa_d01.examples.demo",
            "--scene_config", str(scene),
            "--num_envs", "1",
            "--viz", "ovrtx",
            "--preview", "third_person",
            "--preview_fps", str(self.args.preview_fps),
            "--render-quality", render_quality or self.render_quality,
            "--physics-solver", physics_solver or self.physics_solver,
            "--window_width", str(self.args.window_width),
            "--window_height", str(self.args.window_height),
            "--steps", str(self.args.steps),
            "--joint_panel_port", str(self.args.joint_panel_port),
        ]  # fmt: skip
        if not self.args.realtime:
            command.append("--no-realtime")
        config = json.loads(scene.read_text(encoding="utf-8"))
        if "viewer" not in config:
            eye_E, lookat_E = DEFAULT_EYE, DEFAULT_LOOKAT
            if config.get("robot"):
                from scipy.spatial.transform import Rotation

                robot = config["robot"]
                w, x, y, z = robot["q_E_B"]
                q_E_B = Rotation.from_quat([x, y, z, w])
                eye_E, lookat_E = q_E_B.apply([DEFAULT_EYE, DEFAULT_LOOKAT]) + robot["t_E_B"]
            command += ["--preview_eye", *map(str, eye_E), "--preview_lookat", *map(str, lookat_E)]
        return command

    def log_path(self, path):
        return self.log_dir / (Path(path).stem + ".log")

    async def switch(self, path, changes=None, *, revision=None, physics_solver=None, render_quality=None):
        """Stop the running preview, wait for it to release the GPU, then start the selected task."""
        assert path in self.paths, f"Unknown task scene: {path}"
        async with self.lock:
            if revision is not None and revision != self.revision:
                raise web.HTTPConflict(text="Refresh the active preview")
            override = layout = None
            if physics_solver is not None:
                if physics_solver not in PHYSICS_SOLVERS or path != self.current or changes is not None:
                    raise ValueError("Expected a CPU or GPU solver for the current scene")
                if physics_solver == self.physics_solver and self.status()["code"] != "exited":
                    return
                override, layout = self._layout_path, self.layout
            elif changes is not None:
                if path != self.current:
                    raise ValueError("The active scene has changed")
                override, layout = preview_randomization(self.scene_dir / path, self.log_dir, changes)
            if render_quality is not None and render_quality not in PREVIEW_QUALITIES:
                raise ValueError("Invalid preview rendering quality")
            command = self.preview_command(path, override, physics_solver=physics_solver, render_quality=render_quality)
            self.switching = True
            try:
                await stop_child(self.child)
                self.child = None
                self.ready = False
                with open(self.log_path(path), "wb") as log:
                    self.child = await asyncio.create_subprocess_exec(
                        *command,
                        cwd=REPO,
                        stdout=log,
                        stderr=log,
                        start_new_session=True,
                        env={
                            **os.environ,
                            WEB_PANEL_URL_ENV: self.web_url,
                            PREVIEW_REVISION_ENV: str(self.revision + 1),
                        },
                    )
                self.current = path
                self.layout = layout
                self._layout_path = override
                self.physics_solver = physics_solver or self.physics_solver
                self.render_quality = render_quality or self.render_quality
                self.revision += 1
            finally:
                self.switching = False

    def status(self):
        """Return the preview state as a code the page translates, with the exit code and log once it exited."""
        if self.switching:
            return {"code": "switching"}
        if self.child is None:
            return {"code": "idle"}
        log = self.log_path(self.current)
        if self.child.returncode is not None:
            return {"code": "exited", "returncode": self.child.returncode, "log": str(log)}
        if not self.ready:
            self.ready = log.exists() and READY_MARK in log.read_bytes()
        return {"code": "running" if self.ready else "starting"}

    def state(self):
        return {
            "scenes": self.scenes,
            "current": self.current,
            "status": self.status(),
            "layout": self.layout,
            "physics_solver": self.physics_solver,
            "revision": self.revision,
        }


def _browser_url(address):
    """Return a browser destination for the bound HTTP socket, including an OS-assigned port."""
    host, port = address[:2]
    host = {"0.0.0.0": "127.0.0.1", "::": "::1"}.get(host, host)
    return str(URL.build(scheme="http", host=host, port=port))


async def main_async(args):
    supervisor = PreviewSupervisor(args)
    panel_url = f"http://127.0.0.1:{args.joint_panel_port}"
    session = ClientSession(timeout=ClientTimeout(total=3))
    mesh_lock = asyncio.Lock()
    mesh = None

    async def robot_geometry(_):
        """Build the visual mesh once per preview server, outside the simulation and request loops."""
        nonlocal mesh
        async with mesh_lock:
            if mesh is None:
                mesh = await asyncio.to_thread(robot_mesh_bytes, asset_path())
        return web.Response(body=mesh, content_type="application/octet-stream")

    async def robot_viewer(_):
        return web.FileResponse(PAGE_PATH.with_name("task_preview_3d.js"))

    async def forward(method, path, body=None):
        """Relay one request to the running preview's joint panel."""
        if supervisor.status()["code"] != "running":
            return web.json_response({"error": "preview is not running"}, status=503)
        try:
            async with session.request(method, panel_url + path, json=body) as response:
                return web.Response(body=await response.read(), content_type="application/json", status=response.status)
        except (ClientError, asyncio.TimeoutError) as exc:
            return web.json_response({"error": f"joint panel unavailable: {exc}"}, status=503)

    async def joints(_):
        return await forward("GET", "/state")

    async def joint_targets(request):
        return await forward("POST", "/targets", await request.json())

    async def joints_home(_):
        return await forward("POST", "/home")

    async def preview_input(request):
        data = await request.json()
        if not isinstance(data, dict) or data.get("revision") != supervisor.revision:
            return web.json_response({"error": "Refresh the active preview"}, status=409)
        return await forward("POST", "/preview", data)

    async def change_physics(request):
        data = await request.json()
        if not isinstance(data, dict) or data.get("physics_solver") not in PHYSICS_SOLVERS:
            return web.json_response({"error": "Expected mujoco_cpu or mujoco_warp"}, status=400)
        path = supervisor.current
        revision = data.get("revision")
        status = supervisor.status()["code"]
        if not path or revision != supervisor.revision or status not in ("running", "exited"):
            return web.json_response({"error": "Refresh the active preview"}, status=409)
        quality = None
        if status == "running":
            current = await forward("GET", "/state")
            if current.status != 200:
                return current
            panel = json.loads(current.body)
            if panel.get("pending_quality"):
                return web.json_response({"error": "Rendering is still switching"}, status=409)
            quality = panel["render_quality"]
        await supervisor.switch(path, revision=revision, physics_solver=data["physics_solver"], render_quality=quality)
        return web.json_response(supervisor.state())

    async def apply_layout(request):
        try:
            data = await request.json()
            if not isinstance(data, dict) or not isinstance(data.get("randomization"), dict):
                raise ValueError("Expected randomization settings")
            if data.get("revision") != supervisor.revision or supervisor.switching or not supervisor.current:
                return web.json_response({"error": "Refresh the active preview"}, status=409)
            await supervisor.switch(supervisor.current, data["randomization"], revision=data["revision"])
        except (ValueError, TypeError, OverflowError) as exc:
            return web.json_response({"error": str(exc)}, status=400)
        return web.json_response(supervisor.state())

    async def page(_):
        return web.Response(text=PAGE_PATH.read_text(encoding="utf-8"), content_type="text/html")

    async def state(_):
        return web.json_response(supervisor.state())

    async def select(request):
        path = (await request.json()).get("path")
        if path not in supervisor.paths:
            return web.json_response({"error": f"unknown task scene: {path}"}, status=400)
        await supervisor.switch(path)
        return web.json_response(supervisor.state())

    app = web.Application()
    app.add_routes([
        web.get("/", page),
        web.get("/task_preview_3d.js", robot_viewer),
        web.get("/api/robot/mesh", robot_geometry),
        web.get("/api/state", state),
        web.post("/api/scene", select),
        web.post("/api/preview", preview_input),
        web.post("/api/physics", change_physics),
        web.post("/api/randomization", apply_layout),
        web.get("/api/joints", joints),
        web.post("/api/joints/targets", joint_targets),
        web.post("/api/joints/home", joints_home),
    ])
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, args.host, args.port).start()
    supervisor.web_url = _browser_url(runner.addresses[0])
    print(f"Task picker: {supervisor.web_url}  (preview logs: {supervisor.log_dir})", flush=True)
    try:
        if supervisor.initial_scene:
            await supervisor.switch(supervisor.initial_scene)
        await asyncio.Event().wait()
    finally:
        await stop_child(supervisor.child)
        await session.close()
        await runner.cleanup()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--scene", default="T16_tongs_food_to_pot.json", help="Initial task JSON under projects/grimo/scenes"
    )
    source.add_argument("--scene_config", type=Path, help="Preview only this D01 scene JSON, with or without a task")
    add_physics_argument(parser, default_help="Defaults to CPU. Switching restarts the trial.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8790)
    parser.add_argument("--joint_panel_port", type=int, default=8791, help="Port of the preview's joint panel server")
    parser.add_argument("--window_width", type=int, default=1600)
    parser.add_argument("--window_height", type=int, default=900)
    parser.add_argument("--preview_fps", type=float, default=30.0)
    parser.add_argument("--render-quality", choices=PREVIEW_QUALITIES, default="full", help="Initial OVRTX quality")
    parser.add_argument(
        "--realtime",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Pace the preview to simulation time independently of physics and render quality.",
    )
    parser.add_argument("--steps", type=int, default=1_000_000_000)
    args = parser.parse_args()
    with suppress(KeyboardInterrupt):
        asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
