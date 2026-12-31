# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Generate robot-only D01 trajectories or replay their commands in an independent CPU simulation."""

import argparse
import hashlib
import json
import numpy as np
from pathlib import Path

from sharpa_d01.interface.kinematics import PART_JOINTS
from sharpa_d01.interface.local import open_agent
from sharpa_d01.interface.trajectory import Rollout, count_presses, split_targets
from sharpa_d01.robot.joints import MOTION_JOINTS


def _read_plan(path):
    waypoints = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(waypoints, list) or not waypoints:
        raise ValueError("A joint/EEF plan requires a nonempty array of waypoints")
    for item in waypoints:
        if not isinstance(item, dict) or item.keys() - {"seconds", "positions", "eef_B"}:
            raise ValueError("Waypoints accept only seconds, positions and eef_B")
        positions = item.get("positions", {})
        if not isinstance(positions, dict) or positions.keys() - PART_JOINTS.keys():
            raise ValueError("Only D01 motion groups can be commanded")
        if not isinstance(item.get("seconds"), (int, float)) or not 0 < item["seconds"] <= 120:
            raise ValueError("Each waypoint needs a positive duration up to 120 seconds")
    return waypoints


def _load_commands(path, scene_id):
    with np.load(path, allow_pickle=False) as data:
        metadata = json.loads(data["metadata"].item())
        if metadata["scene_sha256"] != scene_id or data["joint_names"].tolist() != MOTION_JOINTS:
            raise ValueError("Replay scene or motion joint order differs from the recording")
        commands, stages = data["targets_rad"], data["stage"]
    if commands.shape != (len(stages), len(MOTION_JOINTS)) or stages.ndim != 1 or len(stages) == 0:
        raise ValueError("Expected one named stage per command")
    if not np.isfinite(commands).all() or np.max(abs(commands)) > 2 * np.pi:
        raise ValueError("Invalid replay joint targets")
    return metadata, commands, stages


def _measure(rollout, goal):
    if "press" in goal:
        audit = rollout.audit
        limits = audit.m.jnt_range[audit.joint]
        cycles = count_presses(rollout.travel, rollout.contacts, limits, rollout.dt)
        released = rollout.travel[-1] <= limits[0] + 0.15 * (limits[1] - limits[0]) and not rollout.contacts[-1]
        return {
            "passed": cycles == goal["repeats"] and bool(released),
            "completed_cycles": cycles,
            "peak_slide_m": max(rollout.travel),
            "final_slide_m": rollout.travel[-1],
            "index_contact_steps": sum(rollout.contacts),
        }
    if "reach" in goal:
        end_B = rollout.kin.measured(rollout.actual)[rollout.hand].position_xyz
        error = float(np.linalg.norm(end_B - goal["target_B"]))
        return {"passed": error <= 0.02, "error_m": error}
    # A free-form plan has no implicit object success predicate.
    return {"passed": None}


def _trial(agent, goal, seed, replay):
    agent.reset(seed)
    rollout = Rollout(agent, goal["side"], goal.get("press"))
    if replay:
        original, commands, stages = replay
        if not np.isclose(rollout.dt, original["step_dt_s"], rtol=0, atol=1e-10):
            raise ValueError("Cannot replay at a different control interval")
        for row, stage in zip(commands, stages, strict=True):
            rollout.step(split_targets(row), str(stage))
    else:
        rng = np.random.default_rng(seed)
        rollout.move("settle", 0.6)
        if "press" in goal:
            rollout.press(goal["repeats"], rng)
        elif "reach" in goal:
            goal["target_B"] = rollout.reach(goal["reach"], rng.uniform(0.9, 1.2)).tolist()
        else:
            rollout.follow(goal["waypoints"])
    return rollout


def _write_trial(directory, rollout, metadata):
    outcome = _measure(rollout, metadata["goal"])
    metadata.update(
        action=outcome,
        task=rollout.agent.get_task_progress(),
        steps=len(rollout.commands),
        step_dt_s=rollout.dt,
        duration_s=len(rollout.commands) * rollout.dt,
        force_audit={"non_robot_qfrc_and_xfrc_zero": True, "control_samples": len(rollout.commands)},
    )
    label = {True: "passed", False: "failed", None: "unscored"}[outcome["passed"]]
    metadata["action_status"] = label
    stem = directory / f"trial_{metadata['seed']}_{label}"
    summary = json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False)
    np.savez_compressed(
        stem.with_suffix(".npz"),
        metadata=summary,
        joint_names=MOTION_JOINTS,
        time_s=(np.arange(len(rollout.commands)) + 1) * rollout.dt,
        targets_rad=rollout.commands,
        measured_rad=rollout.measured,
        stage=rollout.stages,
        index_tip_W_m=rollout.tips_W,
        index_contact=rollout.contacts,
        slide_m=rollout.travel,
    )
    stem.with_suffix(".json").write_text(summary + "\n", encoding="utf-8")
    print(f"D01_TRAJECTORY {stem}.npz {outcome} task={metadata['task'] and metadata['task']['success']}", flush=True)
    return label


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--scene", "--scene-config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New or empty output directory")
    parser.add_argument("--seed", type=int, help="First scene and motion seed (default 42)")
    parser.add_argument("--count", type=int, default=1, help="Serial trials with consecutive seeds")
    parser.add_argument("--side", choices=("left", "right"))
    parser.add_argument("--repeats", type=int, help="Number of presses, default 1")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--press", nargs=2, metavar=("ASSET", "SLIDE"), help="Vertical spring-loaded plunger")
    mode.add_argument(
        "--reach", type=float, nargs=3, metavar=("DX", "DY", "DZ"), help="Hand displacement in chassis metres"
    )
    mode.add_argument("--plan", type=Path, help="JSON array of partial joint or W01 pose waypoints")
    mode.add_argument("--replay", type=Path, help="Replay commands from a generated NPZ in a new simulation")
    args = parser.parse_args(argv)
    if args.repeats is not None and (not args.press or not 1 <= args.repeats <= 50):
        parser.error("Use --repeats 1..50 only with --press")
    if args.reach and (not np.isfinite(args.reach).all() or np.linalg.norm(args.reach) <= 0.02):
        parser.error("Specify a finite displacement larger than the 2 cm tolerance")
    if args.replay and (args.count != 1 or args.seed is not None or args.side is not None):
        parser.error("Replay uses the original single trial, seed and hand")
    scene_id = hashlib.sha256(args.scene.read_bytes()).hexdigest()
    replay = _load_commands(args.replay, scene_id) if args.replay else None
    seed = args.seed if args.seed is not None else 42
    goal = {"side": args.side or "right"}
    if replay:
        goal, seed = replay[0]["goal"], replay[0]["seed"]
    elif args.press:
        goal.update(press=args.press, repeats=args.repeats or 1)
    elif args.reach:
        goal.update(reach=args.reach)
    else:
        goal.update(waypoints=_read_plan(args.plan))
    if args.count < 1 or not 0 <= seed <= 2**63 - args.count:
        parser.error("Expected a positive count and nonnegative 63-bit seeds")
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        parser.error("Choose an empty output directory to keep earlier trials")
    failed = 0
    with open_agent(args.scene, seed=seed, physics_solver="mujoco_cpu") as agent:
        for trial_seed in range(seed, seed + args.count):
            metadata = dict(
                scene=str(args.scene), scene_sha256=scene_id, seed=trial_seed, goal=goal.copy(), physics="mujoco_cpu"
            )
            if replay:
                metadata["replayed_from"] = str(args.replay)
            try:
                rollout = _trial(agent, metadata["goal"], trial_seed, replay)
            except ValueError as exc:
                metadata.update(action_status="rejected", reason=str(exc))
                (args.output / f"trial_{trial_seed}_rejected.json").write_text(json.dumps(metadata, indent=2) + "\n")
                print(f"D01_REJECTED seed={trial_seed} {exc}", flush=True)
                failed += 1
                continue
            failed += _write_trial(args.output, rollout, metadata) == "failed"
            del rollout
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
