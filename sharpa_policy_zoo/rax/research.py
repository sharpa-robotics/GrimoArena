# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""RAX native research conversation, bundle registration and rehearsal admission."""

import copy
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
from pathlib import Path

from sharpa_bench.agents.artifact import STEREO_TRACKS, curobo_environment
from sharpa_bench.agents.campaign import model, trial
from sharpa_bench.agents.motion import GUIDE, TOOLS

TACTILE_TOOLS = {
    "d01_get_robot_state": (
        "Current joint state, base velocity, control step and tactile[finger][:3] contact force "
        "in the fingertip sensor frame (N)."
    ),
    "d01_get_observation": (
        "Head stereo RGB and calibration. Third image: lossless PNG of ten XYZ fingertip deformation maps "
        "(60x60x3 each). tactile_deform3_tiles lists the two rows, left then right."
    ),
}


def tactile_interface(track):
    """Describe the public sensor format for RAX exploration and frozen programs."""
    if track != "mobile_stereo_tactile":
        return ""
    return (
        "\nFingertip sensor interface (interactive and controller): "
        "d01_get_robot_state returns tactile[finger] = [Fx,Fy,Fz,0,0,0] in the local sensor frame "
        "(newtons, force magnitude capped at 48 N with the default D01 configuration). "
        "Interactive d01_get_observation returns two head RGB images followed by a 300x120 PNG "
        "containing the XYZ deformation maps. tactile_deform3_tiles gives the finger keys by row "
        "(left then right) and column (thumb, index, middle, ring, little). "
        "In rehearsal and evaluation, the decoded observation frame contains "
        "frame['tactile_deform3'][finger] (e.g. 'right_thumb'), a 60x60x3 uint8 XYZ map per finger. "
        "The zero displacement code is [128,128,64]. Decode each pixel in millimetres with "
        "q = pixel.astype(float) - [128,128,64], displacement_mm = q * abs(q) * 0.00022.\n"
    )


def tool_definitions():
    def vector(n):
        return {"type": "array", "items": {"type": "number"}, "minItems": n, "maxItems": n}

    arm = {"type": "string", "enum": ["left", "right"]}

    def tool(name, description, properties=None, required=()):
        return {
            "name": name,
            "description": description,
            "inputSchema": {
                "type": "object",
                "properties": properties or {},
                "required": list(required),
                "additionalProperties": False,
            },
        }

    return [
        tool(
            "d01_check_collision",
            "Check one arm configuration against visible surfaces and self.",
            {"arm": arm, "joints": vector(7)},
            ["arm"],
        ),
        tool(
            "d01_plan_motion",
            "Plan hand mount motion in north; returns 30 Hz arm targets.",
            {"arm": arm, "position": vector(3), "quaternion_wxyz": vector(4)},
            ["arm", "position", "quaternion_wxyz"],
        ),
        tool(
            "d01_forward_kinematics",
            "Base-relative hand mount pose, current torso, optional arm radians.",
            {"arm": arm, "joints": vector(7)},
            ["arm"],
        ),
        tool(
            "d01_solve_ik",
            "Solve arm joints for a base-relative mount pose in metres and unit wxyz.",
            {"arm": arm, "position": vector(3), "quaternion_wxyz": vector(4), "seed_joints": vector(7)},
            ["arm", "position", "quaternion_wxyz"],
        ),
        tool("d01_get_robot_state", "Current joint state, base velocity, and control step."),
        tool("d01_get_observation", "Current head RGB (both eyes and fixed calibration on mobile_stereo)."),
        tool(
            "d01_faststereo",
            "Estimate optical depth in metres for head-left RGB pixels. Returns depth_m.",
            {"pixels_xy": {"type": "array", "items": {"type": "array", "items": {"type": "integer"}}}},
            ["pixels_xy"],
        ),
        tool(
            "d01_step",
            "Execute full Arena targets and pause at the next observation. Optional bounded hold in control steps.",
            {"targets": {"type": "object"}, "steps": {"type": "integer", "minimum": 1, "maximum": 120}},
            ["targets"],
        ),
    ]


class ArenaRunner:
    def __init__(self, limits):
        self.limits = limits

    def preflight(self):
        if not shutil.which("bwrap"):
            raise RuntimeError("The frozen controller needs bubblewrap")


def validate_config(config):
    from projects.grimo.evaluation.grimo_eval import scene_paths

    if config.task not in scene_paths():
        raise ValueError(f"Unknown Arena task {config.task}")


def supervisor(spec):
    os.environ["RAX_ARTIFACT_ROOT"] = spec["root"]
    sys.path.insert(0, spec["upstream"])
    from services import benchmarks
    from services.benchmarks import BENCHMARKS, Benchmark

    from sharpa_policy_zoo.rax.development import DevelopmentEpisode

    stereo_tools = {"d01_faststereo"} if spec["track"] in STEREO_TRACKS else set()
    if spec["track"] in STEREO_TRACKS and os.environ.get("ARENA_CUROBO_HOME"):
        stereo_tools.update("d01_" + name for name in TOOLS)
    BENCHMARKS["sharpa_arena"] = Benchmark(
        name="sharpa_arena",
        label="Sharpa Arena",
        adapter="sharpa_policy_zoo.rax.research",
        robot_tools=frozenset({"d01_get_robot_state", "d01_get_observation", "d01_step"} | stereo_tools),
        geometry_tools=frozenset(stereo_tools),
        unscoped_tools=frozenset(),
        mutating=frozenset({"d01_step"}),
        previewable=frozenset(),
        status_tool="d01_get_robot_state",
        observe_tool="d01_get_observation",
        tool_prefixes=("d01_",),
        episode_tool_prefixes=("d01_",),
        simulator_modules=("sharpa_d01.experiment_runner",),
        startup_seconds=900,
        graded_score=False,
    )
    # The pinned gateway imports these platform-wide tool inventories at module load.
    bench = BENCHMARKS["sharpa_arena"]
    benchmarks.ALL_ROBOT_TOOLS |= bench.robot_tools
    benchmarks.ALL_MUTATING |= bench.mutating
    benchmarks.OBSERVE_TOOLS |= {bench.observe_tool}
    benchmarks.STATUS_TOOLS |= {bench.status_tool}
    from services.controller.config import Configuration, Limits
    from services.controller.supervisor import Supervisor

    from projects.grimo.evaluation.eval_setting import load_setting
    from projects.grimo.evaluation.grimo_eval import scene_paths

    dev_seed = json.loads(scene_paths()[spec["task"]].read_text())["randomization"]["seed"]
    setting = load_setting("grimo24_v1")
    formal_seed = setting["seed_base"]
    if set(range(dev_seed, dev_seed + spec["budget"])).intersection(
        range(formal_seed, formal_seed + setting["layouts"])
    ):
        raise ValueError("Development seed schedule overlaps the held-out layouts")
    limits = Limits(None, 4096, 1.0, 128, 256, 1024 * 1024)
    config = Configuration(
        root=Path(spec["root"]) / "research",
        task=spec["task"],
        benchmark="sharpa_arena",
        agent_provider="custom",
        exploration_seeds=tuple(range(dev_seed, dev_seed + spec["budget"])),
        formal_seed=formal_seed,
        formal_episodes=3 * setting["layouts"] if spec.get("version") else 1,
        eval_seed=dev_seed,
        sim_gpu=subprocess.check_output(
            ["nvidia-smi", "-i", "0", "--query-gpu=uuid", "--format=csv,noheader"], text=True
        ).strip(),
        development=limits,
        formal=limits,
        training=limits,
        external_perception=False,
    )
    return Supervisor(config, backend_factory=lambda: DevelopmentEpisode(spec), runner_factory=ArenaRunner)


def rehearse(service, spec, bundle):
    root = Path(spec["root"])
    index = len(list(root.glob("rehearsal-*")))
    consumed = service.state["exploration_started"]
    if consumed >= len(service.config.exploration_seeds):
        raise ValueError("Rehearsal budget exhausted")
    service.preflight(bundle, formal=False, live_episode_ok=True)
    if service.state.get("active"):
        service.finish_interactive()
    service.state["exploration_started"] += 1
    service._save()
    manifest = service.state["bundles"][bundle]
    source = service.config.root / "bundles" / manifest["directory"] / "controller.py"
    result = trial(
        spec,
        root / f"rehearsal-{index:02d}",
        source=source.read_text(),
        seed=service.config.exploration_seeds[consumed],
    )
    if "program_error" in result:
        return result
    if result["sha256"] != manifest["files"]["controller.py"]:
        raise ValueError("Rehearsal did not use the registered controller")
    service.state["results"].append(
        dict(
            mode="rehearsal",
            bundle=bundle,
            sha256=manifest["sha256"],
            task_complete=result["success"],
            reason="episode_ended",
            returncode=result["arena_returncode"],
            trial=result["directory"],
        )
    )
    service._save()
    return {"task_complete": result["success"], "steps": result["steps"], "poster": result.get("poster")}


def serve(root):
    spec = json.loads((root / "campaign.json").read_text())
    with curobo_environment(spec["track"], spec.get("curobo", False)):
        _serve(root, spec)


def _serve(root, spec):
    if spec.get("deadline"):
        import time

        def stop_at_deadline(*_):
            raise SystemExit("RAX exploration budget expired")

        signal.signal(signal.SIGALRM, stop_at_deadline)
        signal.setitimer(signal.ITIMER_REAL, max(0.001, spec["deadline"] - time.time()))
    if spec.get("budget_mode"):
        os.environ["ARENA_EXPLORATION_CLOCK"] = str(root)
    service = supervisor(spec)
    from services.controller.frontend import ResearchFrontend

    class ArenaResearchFrontend(ResearchFrontend):
        def tools(self):
            items = [dict(item) for item in super().tools()]
            for item in items:
                if spec["track"] == "mobile_stereo_tactile" and item["name"] in TACTILE_TOOLS:
                    item["description"] = TACTILE_TOOLS[item["name"]]
                if item["name"] == "register":
                    item["description"] = "Register full controller.py source as an immutable RAX bundle."
                    item["inputSchema"] = copy.deepcopy(item["inputSchema"])
                    item["inputSchema"]["properties"]["source"][
                        "description"
                    ] = "Full Python source text of controller.py including main(ctx), not a directory path."
            return items

        def call(self, name, args):
            if name == "register":
                # A remote model sends source text in place of a shared filesystem path.
                source = args["source"]
                compile(source, "controller.py", "exec")
                project = self.workspace / "code/controller"
                project.mkdir(parents=True, exist_ok=True)
                (project / "controller.py").write_text(source)
                return super().call(name, {"source": "code/controller"})
            if name == "rehearse":
                value = rehearse(self.s, spec, args["bundle"])
                poster = value.pop("poster", None)
                result = self.reply(value)
                if poster:
                    result["content"].append({"type": "image", "mimeType": "image/jpeg", "data": poster})
                return result
            return super().call(name, args)

    frontend = ArenaResearchFrontend(service, root / "research/workspace")

    def shutdown(*_):
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, shutdown)
    try:
        for line in sys.stdin:
            request = json.loads(line)
            if "id" in request:
                reply = frontend.handle(request)
                if reply is not None:
                    print(json.dumps(reply), flush=True)
    finally:
        frontend.close()


def explore(spec):
    sys.path.insert(0, spec["upstream"])
    from harness.codex_cli.auto_research import run_agent

    root = Path(spec["root"])
    state = root / "research/state.json"
    guide = (Path(spec["upstream"]) / "agent_skills/method/engineer-the-controller/SKILL.md").read_text()
    deployed = {}
    lifecycle = {}

    def start(prompt):
        result = model(
            rax_tools=True,
            prompt=prompt,
            resume=deployed.get("resume_session"),
        )
        deployed["thread"] = result["thread"]
        return result["returncode"]

    def latest():
        if not deployed.get("thread"):
            raise RuntimeError("Missing Codex research thread")
        return deployed["thread"]

    def save():
        (root / "lifecycle.json").write_text(json.dumps(lifecycle))

    budget_text = (
        f" The exploration budget is {spec['budget_hours']} cumulative hours of model-active and simulated time."
        if spec.get("budget_mode")
        else f" Exploration wall deadline (Unix UTC): {spec.get('deadline')}."
    )
    prompt = (
        f"RAX research on {spec['task']}. Start an interactive development episode with start_episode. Inspect the live"
        " camera and robot state, try bounded robot actions, observe their effects, and evaluate. Use fresh episodes"
        " to experiment. Compile what works into a controller, rehearse it, revise and submit."
        + budget_text
        + " Work toward actual task success, revising unsuccessful"
        " rehearsals while time remains. Reserve time to submit your strongest qualifying bundle. Shared development"
        f" episode budget {spec['budget']}. Use the provided native register, rehearse, submit tools. Choose your own"
        " controller and final bundle. register accepts full controller.py as source. main(ctx) calls"
        " ctx.call('d01_get_robot_state'), 'd01_get_observation', 'd01_step'"
        " (targets). Parse json.loads(reply['content'][0]['text']). State has state, instruction, step. Submit full"
        " absolute target dict matching state keys, with base_velocity [vx,vy,wz]. Keep stepping at 30Hz until Arena"
        " ends the episode. Observation is base64 msgpack under frame with ext 1"
        " [dtype,shape] then raw bytes. Only the listed tools and public information are available. Submit after a"
        " clean rehearsal.\n"
        + (
            "For stereo, call d01_faststereo(pixels_xy=[[u,v],...]) for estimated head-left depth_m. "
            if spec["track"] in STEREO_TRACKS
            else ""
        )
        + tactile_interface(spec["track"])
        + (
            GUIDE
            + "Prefix these names with d01_ (d01_forward_kinematics, d01_solve_ik, d01_plan_motion,"
            " d01_check_collision) in both interactive tools and ctx.call. Parse the JSON text as for"
            " get_robot_state.\n"
            if spec["track"] in STEREO_TRACKS and os.environ.get("ARENA_CUROBO_HOME")
            else ""
        )
        + guide
    )
    code = run_agent(
        start,
        deployed=deployed,
        prompt=prompt,
        interactive=False,
        open_exploration=lambda: not state.exists() or not json.loads(state.read_text()).get("submission"),
        latest=latest,
        lifecycle=lifecycle,
        save=save,
    )
    save()
    if code or not state.is_file():
        raise RuntimeError(f"RAX research exited {code} without a verified submission")
    data = json.loads(state.read_text())
    if not data.get("submission"):
        raise RuntimeError("RAX ended without submitting a rehearsed bundle")
    return submitted_selection(spec, data)


def submitted_selection(spec, data):
    submitted = data["submission"]
    if spec.get("deadline") and submitted["at"] > spec["deadline"]:
        raise ValueError("RAX submission arrived after the exploration deadline")
    root = Path(spec["root"]).resolve()
    manifest = data["bundles"][submitted["bundle"]]
    payload = {k: v for k, v in manifest.items() if k not in {"directory", "sha256"}}
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    if digest != manifest["sha256"] or digest != submitted["sha256"]:
        raise ValueError("RAX submission differs from its registered manifest")
    sys.path.insert(0, spec["upstream"])
    from services.controller.storage import verify

    bundle = (root / "research/bundles" / manifest["directory"]).resolve(strict=True)
    bundle.relative_to(root / "research/bundles")
    verify(bundle, manifest)
    record = next(
        r
        for r in reversed(data["results"])
        if r.get("mode") == "rehearsal" and r["bundle"] == submitted["bundle"] and r["sha256"] == digest
    )
    folder = Path(record["trial"]).resolve(strict=True)
    folder.relative_to(root)
    selected = json.loads((folder / "trial.json").read_text())
    artifact = Path(selected["artifact"]).resolve(strict=True)
    artifact.relative_to(folder)
    source_digest = hashlib.sha256((artifact / "controller.py").read_bytes()).hexdigest()
    if manifest["files"] != {"controller.py": source_digest} or selected["sha256"] != source_digest:
        raise ValueError("RAX frozen controller differs from its registered rehearsal")
    return dict(artifact=str(artifact), sha256=source_digest, native_submission=submitted)


if __name__ == "__main__":
    serve(Path(sys.argv[1]))
