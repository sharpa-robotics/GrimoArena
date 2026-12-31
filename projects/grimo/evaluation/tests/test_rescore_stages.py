# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""CPU test of judging recorded state traces again with Arena's progress tracker."""

import json
import numpy as np
from pathlib import Path

from projects.grimo.evaluation.rescore_stages import judge, rescore, trace_path

IDENTITY = [0.0, 0.0, 0.0, 1.0]


def _trace(cup_z, drawer_pos):
    """A trace with a rigid cup over a static table and a one-joint drawer, one row per step at 1 s."""
    steps = len(cup_z)
    poses = np.zeros((steps, 2, 7), np.float32)
    poses[:, :, 3:] = IDENTITY
    poses[:, 0, 2] = cup_z
    return {
        "step_index": np.arange(1, steps + 1),
        "objects": np.array(["cup", "drawer"]),
        "poses": poses,
        "lin_vel": np.zeros((steps, 2, 3), np.float32),
        "ang_vel": np.zeros((steps, 2, 3), np.float32),
        "static_names": np.array(["table"]),
        "static_poses": np.array([[0, 0, 0, *IDENTITY]], np.float32),
        "step_dt": np.float64(1.0),
        "joint_names__drawer": np.array(["slide"]),
        "joint_limits__drawer": np.array([[0.0, 1.0]], np.float32),
        "joint_pos__drawer": np.array(drawer_pos, np.float32).reshape(steps, 1),
        "body_names__drawer": np.array(["base"]),
        "body_poses__drawer": np.tile(np.array([0, 0, 0, *IDENTITY], np.float32), (steps, 1, 1)),
    }


def _lifted(height):
    return {"predicate": "depth_in_range", "subject_name": "cup", "receiver_name": "table",
            "target_offset_xyz": [0, 0, 0], "depth_min": height, "depth_max": None}  # fmt: skip


TASK = {
    "id": "test",
    "success": {
        "milestones": [
            {"name": "cup_lifted", "hold_s": 2, "all_of": [_lifted(0.1)]},
            {
                "name": "drawer_opened",
                "hold_s": 1,
                "required": True,
                "all_of": [{
                    "predicate": "is_away_from_rest_openness",
                    "asset_cfg": {"name": "drawer", "joint_names": ["slide"]},
                    "rest_openness": 0.0,
                    "min_openness_change": 0.3,
                }],
            },
        ],
        "hold_s": 2,
        "settled": ["cup"],
        "all_of": [_lifted(0.1)],
    },
}


def test_judge_replays_stages_and_ignores_steps_after_each_episode():
    # The first episode lifts at steps 2-3, opens the drawer at step 4 and holds success at steps 5-6; success waits
    # for the required drawer only. The second ends at step 3 before its lift has held for two steps; its repeated
    # last row must not complete the stage.
    full = _trace([0, 0.2, 0.2, 0.2, 0.2, 0.2], [0, 0, 0, 0.5, 0.5, 0.5])
    short = _trace([0, 0, 0.2], [0, 0, 0])
    done, cut = judge([full, short], TASK)

    def steps(sequence):
        return [
            (event["step"], event["predicate_index"]) for event in done["events"] if event["sequence_name"] == sequence
        ]

    assert steps("stages") == [(3, 0), (4, 1), (6, 2)] and steps("success") == [(4, 0), (6, 1)]
    assert "cup_lifted" in done["events"][0]["predicate_name"]
    assert done["overall_score"] == 1.0 and done["success_step"] == 6
    assert cut == {"events": [], "overall_score": 0.0, "success_step": None}


def test_trace_path_follows_the_video_name():
    run = {"task": "T07", "condition": "A", "layouts": [20, 21]}
    media = Path("media")
    assert trace_path(media, run, {"env_id": 1}) == media / "T07/A/021.states.npz"
    assert trace_path(media, run, {"env_id": 0, "episode_in_env": 2}) == media / "T07/A/020_episode002.states.npz"


def test_rescore_judges_only_the_episode_that_a_rerun_left(tmp_path):
    raw = tmp_path / "eval/raw"
    scenes = tmp_path / "scenes"
    for directory in (raw, scenes):
        directory.mkdir(parents=True)
    (scenes / "T01_test.json").write_text(json.dumps({"task": TASK}))
    run = {"task": "T01", "condition": "A", "layouts": [0], "scene_config": str(scenes / "T01_test.json")}
    (raw / "exp_runs.json").write_text(json.dumps({"runs": {"T01_A_l00": run}}))
    # The first attempt ended after two steps; the rerun repeated the Run and overwrote its state trace.
    for results, length in (("results_gpu0", 2), ("results_rerun20260101T000000_gpu0", 6)):
        (raw / results / "T01_A_l00").mkdir(parents=True)
        episode = {"env_id": 0, "episode_length": length, "success": length == 6, "timestamp": "t", "progress": None}
        (raw / results / "T01_A_l00/episode_results_rebuild0.jsonl").write_text(json.dumps(episode) + "\n")
    trace = trace_path(tmp_path / "eval/media", run, {"env_id": 0})
    trace.parent.mkdir(parents=True)
    np.savez(trace, **_trace([0, 0.2, 0.2, 0.2, 0.2, 0.2], [0, 0, 0, 0.5, 0.5, 0.5]))

    counts = rescore(tmp_path / "eval", tmp_path / "out", scenes)

    assert counts == {"judged": 1, "missing": 0, "success_changed": []}
    progress = [
        json.loads(path.read_text())["progress"] for path in sorted((tmp_path / "out").glob("results_*/T01_A_l00/*"))
    ]
    assert progress[0] is None and progress[1]["overall_score"] == 1.0
