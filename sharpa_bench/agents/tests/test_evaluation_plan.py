# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Exercise the frozen-agent CLI, real Grimo planning and scoring with synthetic Arena receipts."""

import json
import yaml
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import Mock

import pytest

from projects.grimo.evaluation.eval_setting import load_setting
from projects.grimo.evaluation.tests.test_eval_setting import _write_floors, _write_hdrs
from sharpa_bench import launch
from sharpa_bench.agents import full_eval
from sharpa_bench.agents.artifact import freeze
from sharpa_bench.agents.evaluation_plan import SETTING, evaluation_scope


@pytest.mark.parametrize("method", ["rax", "aspire"])
def test_evaluate_agent_partial_variants_and_resume(tmp_path, monkeypatch, method):
    source = tmp_path / "source.py"
    source.write_text("pass")
    artifact = tmp_path / "artifact"
    manifest = freeze(source, artifact, method, "mobile", "T21")
    setting = load_setting(SETTING)
    hdr = _write_hdrs(tmp_path / "hdrs", setting)
    floors = _write_floors(tmp_path / "floors", setting)
    robot = tmp_path / "robot.json"
    robot.write_text("{}")
    out = tmp_path / "out"
    args = [
        "evaluate-agent",
        "--artifact",
        str(artifact),
        "--env-dir",
        str(tmp_path),
        "--out",
        str(out),
        "--hdr-dir",
        str(hdr),
        "--floor-dir",
        str(floors),
        "--robot-config",
        str(robot),
        "--conditions",
        "A,B,C",
        "--layouts",
        "7",
        "--num_envs",
        "2",
    ]
    batches = []

    def arena(command, stdout, **kwargs):
        path = Path(command[command.index("--experiment_config") + 1])
        ((name, run),) = yaml.safe_load(path.read_text())["runs"].items()
        size = run["environment_builder"]["num_envs"]
        assert 1 <= size <= 2 and size == run["rollout_limit"]["num_episodes"]
        assert run["environment"]["robot_config"] == str(robot)
        scene = json.loads(Path(run["environment"]["scene_config"]).read_text())
        assert scene["task"]["episode_length_s"] == setting["time_limits"]["T21"]["limit_s"]
        if "env_materials" in scene:
            assert len(scene["env_materials"]) == size
        for i, stem in enumerate(run["policy"]["episode_stems"]):
            assert scene["randomization"]["seed"] + i == setting["seed_base"] + int(stem.split("/")[-1])
        batches.append(name)
        results = path.parent / "results"
        (results / name).mkdir(parents=True)
        (results / "arena_experiment_result.json").write_text(json.dumps({"runs": {name: {"status": "completed"}}}))
        (results / name / "episode_results_rebuild0.jsonl").write_text(
            "".join(json.dumps(dict(env_id=i, success=True, episode_length=10)) + "\n" for i in range(size))
        )
        print(f"Connected to {method} {manifest['sha256']}", file=stdout)

    monkeypatch.setattr(full_eval, "connect", lambda *a, **kw: nullcontext())
    monkeypatch.setattr(full_eval.subprocess, "Popen", Mock(return_value=Mock(poll=Mock(return_value=None))))
    monkeypatch.setattr(full_eval.subprocess, "run", arena)
    launch.main(args)
    outcome = json.loads((out / "outcome.json").read_text())
    assert outcome["episodes"] == outcome["successes"] == 21 and outcome["diagnostic"]
    assert len(batches) == 12
    launch.main([*args, "--resume"])
    assert len(batches) == 12
    with pytest.raises(ValueError, match="Resume requires"):
        launch.main([*args[:-1], "3", "--resume"])


def test_selection_defaults_and_validation():
    assert evaluation_scope(None, None, 5) == (list("ABC"), 50)
    assert evaluation_scope("a,c", 1, 1) == (["A", "C"], 1)
    for params in [("A,A", 2, 1), ("X", 1, 5), ("D", 1, 5), ("B", 0, 2), ("C", 51, 2), (None, 3, 0)]:
        with pytest.raises(ValueError):
            evaluation_scope(*params)


def test_legacy_resume_keeps_the_scope(tmp_path, monkeypatch):
    source = tmp_path / "source.py"
    source.write_text("pass")
    artifact = tmp_path / "artifact"
    freeze(source, artifact, "rax", "mobile", "T21")
    out = tmp_path / "out"
    args = [
        "evaluate-agent",
        "--artifact",
        str(artifact),
        "--env-dir",
        str(tmp_path),
        "--out",
        str(out),
        "--hdr-dir",
        str(tmp_path),
        "--floor-dir",
        str(tmp_path),
    ]
    evaluate = Mock(return_value={})
    monkeypatch.setattr(full_eval, "evaluate", evaluate)
    launch.main(args)
    spec = evaluate.call_args.args[0]
    assert (spec["conditions"], spec["layouts"], spec["num_envs"], spec["robot_config"]) == ("A,B,C", 50, 5, "")
    identity = out / "evaluation_input.json"
    old = json.loads(identity.read_text())
    for key in ("conditions", "layouts", "num_envs"):
        del old["spec"][key]
    identity.write_text(json.dumps(old))
    launch.main([*args, "--resume"])
    assert evaluate.call_args.args[0]["conditions"] == "A,B,C"
    with pytest.raises(ValueError, match="Resume requires"):
        launch.main([*args, "--resume", "--conditions", "A,B"])
