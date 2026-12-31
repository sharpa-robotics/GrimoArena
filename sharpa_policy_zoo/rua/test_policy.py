# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Tests with synthetic public observations only."""

import json
import numpy as np

import pytest

from projects.grimo.evaluation.eval_setting import load_setting
from sharpa_bench.agents.evaluation_plan import SETTING
from sharpa_policy_protocol.spec import BASE, D01, MOBILE_STEREO, SCHEMA_VERSION
from sharpa_policy_zoo.rua.policy_model import RuaPolicy
from sharpa_policy_zoo.rua.transport import SCHEMA, parse_action, validate_chunk


def frame(idx):
    return dict(
        env_idx=idx,
        instruction="move",
        state={k: np.ones(D01.part(k).dim) for k in MOBILE_STEREO.part_keys},
        stereo_calibration={},
        vision={"cam_head": {"color": np.zeros((4, 6, 3), np.uint8)}},
    )


def native_action(value=0):
    return {k: [value] * D01.part(k).dim for k in MOBILE_STEREO.part_keys}


def test_reset_and_exact_playback():
    seen = []

    def ask(msg):
        seen.append((msg["session"], msg["step"]))
        return {"actions": [native_action(0.25), native_action(-0.75), native_action(0.5)]}

    p = RuaPolicy(ask)
    p.hello(
        dict(
            schema_version=SCHEMA_VERSION,
            embodiment=D01.name,
            track="mobile_stereo",
            control_hz=30,
            num_envs=2,
        )
    )
    p.update_obs([frame(0), frame(1)])
    first = p.get_action([0, 1])
    for key in MOBILE_STEREO.part_keys:
        np.testing.assert_array_equal(first[0][0][key], native_action(0.25)[key])
    p.reset([0])
    for expected in (-0.75, 0.5, 0.25):
        p.update_obs([frame(0), frame(1)])
        second = p.get_action([1, 0])
        for key in MOBILE_STEREO.part_keys:
            np.testing.assert_array_equal(second[0][0][key], native_action(expected)[key])
        if expected == -0.75:
            np.testing.assert_array_equal(second[1][0][BASE], native_action(0.25)[BASE])
    assert [step for _, step in seen] == [0, 0, 0, 3]
    assert len({session for session, _ in seen}) == 3
    with pytest.raises(ValueError):
        p.update_obs([{**frame(0), "world_pose": []}])


@pytest.mark.parametrize(
    "invalid",
    [
        {},
        {**native_action(), "extra": [0]},
        {k: v for k, v in native_action().items() if k != BASE},
        *[
            {**native_action(), BASE: values}
            for values in (
                None,
                [1, 2],
                [1, 2, 3, 4],
                [0, None, 1],
                [0, True, 1],
                ["0", 1, 2],
                [0, np.nan, 0],
                [0, np.inf, 0],
                [0, 1e100, 0],
                [[1], [2], [3]],
            )
        ],
    ],
)
def test_reject_whole_chunk_before_first_tick(invalid):
    from sharpa_policy_zoo.rua.policy_model import Episode

    reply = {"actions": [native_action(), invalid]}
    with pytest.raises(ValueError):
        parse_action(json.dumps(reply))
    policy = RuaPolicy(lambda msg: reply)
    policy.hello(
        dict(schema_version=SCHEMA_VERSION, embodiment=D01.name, track="mobile_stereo", control_hz=30, num_envs=1)
    )
    episode = Episode()
    with pytest.raises(ValueError):
        episode.decide(frame(0), policy)
    assert not episode.queue and episode.step == 0


@pytest.mark.parametrize("tool", ["get_robot_state", "get_observation", "segment_text", "faststereo", "move_joints"])
def test_legacy_tools_are_rejected_without_dispatch(tool):
    from sharpa_policy_zoo.rua.policy_model import Episode

    messages = []

    def ask(message):
        messages.append(message)
        return {"tool": tool, "args": {}}

    policy = RuaPolicy(ask)
    policy.hello(
        dict(schema_version=SCHEMA_VERSION, embodiment=D01.name, track="mobile_stereo", control_hz=30, num_envs=1)
    )
    episode = Episode()
    with pytest.raises(ValueError, match="Expected only actions"):
        episode.decide(frame(0), policy)
    assert len(messages) == 1 and not episode.queue and episode.step == 0


@pytest.mark.parametrize("kind", ["commandExecution", "mcpToolCall", "webSearch", "dynamicToolCall"])
def test_model_tool_activity_aborts_turn(kind):
    import queue

    from sharpa_policy_zoo.rua.transport import ModelServer

    server = ModelServer("/tmp", "model", "xhigh", "guide")
    server.events = queue.Queue()
    server.events.put({"method": "item/started", "params": {"item": {"type": kind}}})
    with pytest.raises(RuntimeError, match="action-only"):
        server.receive(0)


def test_retry_before_dispatch():
    import io

    from sharpa_policy_zoo.rua.client import Context, decide

    class Stub:
        thread = 0
        attempts = []

        def session(self, env, key):
            return self.thread, self.thread == 1

        def close(self):
            self.thread += 1

        def infer(self, thread, request_id, data, timing):
            self.attempts.append((thread, request_id, data))
            if thread == 0:
                raise TimeoutError()
            return {"actions": [native_action()]}, {}

    server = Stub()
    context = Context()
    context.observe({"step": 20, "images": {"cam_head": "a"}})
    trace = io.StringIO()
    reply = decide(server, 0, "test", context, {"step": 20, "images": {"cam_head": "a"}}, trace)
    first, second = server.attempts
    assert first[0] != second[0] and first[1] == second[1]
    assert first[2] == {"step": 20, "images": {"cam_head": "a"}}
    assert second[2]["history"] == [] and second[2]["images"] == {"cam_head": "a"}
    assert [json.loads(line)["status"] for line in trace.getvalue().splitlines()] == [
        "TimeoutError",
        "ok",
    ]
    assert reply[0]["actions"] == [native_action()]


def test_full_chunk_schema_and_limits():
    assert set(SCHEMA["properties"]) == {"actions"}
    chunk = SCHEMA["properties"]["actions"]
    assert (chunk["minItems"], chunk["maxItems"]) == (1, 20)
    assert set(chunk["items"]["required"]) == set(MOBILE_STEREO.part_keys)
    assert sum(x["minItems"] for x in chunk["items"]["properties"].values()) == 69
    for count in (1, 20):
        payload = {"actions": [native_action(i) for i in range(count)]}
        assert parse_action(json.dumps(payload)) == payload
    for count in (0, 21):
        with pytest.raises(ValueError):
            validate_chunk({"actions": [native_action()] * count})
    action = json.dumps({"actions": [native_action()]})
    for invalid in (
        action + action,
        '{"targets":{},"steps":1}',
        '{"tool":"x",' + action[1:],
        '{"steps":2,' + action[1:],
    ):
        with pytest.raises(ValueError):
            parse_action(invalid)


def test_latest_images_only():
    from sharpa_policy_zoo.rua.client import Context

    context = Context()
    context.observe({"step": 0, "images": {"cam_head": "a"}, "parts": ["base_velocity"]})
    fresh = context.observe({"step": 20, "images": {"cam_head": "c"}})
    assert fresh["images"] == {"cam_head": "c"} and fresh["parts"] == ["base_velocity"]


def test_history_uses_executed_steps_after_latency():
    from sharpa_policy_zoo.rua.client import Context

    context = Context()
    context.previous_actions = [native_action(0.25), native_action(-0.5)]
    snapshot = context.observe({"step": 32})
    assert [row["step"] for row in snapshot["history"]] == [30, 31]


def test_turn_matching_and_timing(monkeypatch):
    from sharpa_policy_zoo.rua.transport import ModelServer

    server = ModelServer("/tmp", "model", "xhigh", "guide")

    def ack(method, params, deadline):
        assert method == "turn/start" and "outputSchema" in params
        assert deadline is None
        return {"turn": {"id": "current"}}

    def event(method, turn="current", **params):
        return {"method": method, "params": {"threadId": "t", "turnId": turn, **params}}

    events = iter([
        event("turn/completed", "old"),
        event("item/reasoning/summaryTextDelta"),
        event("item/agentMessage/delta"),
        event("thread/tokenUsage/updated", tokenUsage={"last": {"inputTokens": 5}}),
        event(
            "item/completed",
            item={
                "type": "agentMessage",
                "text": json.dumps({"actions": [native_action()]}),
            },
        ),
        {
            "method": "turn/completed",
            "params": {
                "threadId": "t",
                "turn": {"id": "current", "status": "completed"},
            },
        },
    ])
    monkeypatch.setattr(server, "rpc", ack)
    monkeypatch.setattr(server, "receive", lambda deadline: next(events))
    timing = {}
    call, usage = server.infer("t", "request", {}, timing)
    assert call["actions"] == [native_action()] and usage["inputTokens"] == 5
    assert timing["ack_s"] <= timing["first_response_s"] <= timing["first_text_s"] <= timing["complete_s"]


@pytest.mark.parametrize(
    "selection, tasks, layouts",
    [
        (["--tasks", "T21"], ["T21"], None),
        (["--layouts", "3"], None, range(3)),
        (["--tasks", "T01,T21", "--layouts", "5"], ["T01", "T21"], range(5)),
        (["--tasks", "all", "--layout-index", "2"], None, [2]),
    ],
)
def test_rua_plan_selection(tmp_path, selection, tasks, layouts):
    from sharpa_policy_zoo.rua import evaluate

    out = tmp_path / "plan"
    evaluate.main([*selection, "--conditions", "A", "--dry-run", "--out", str(out)])
    plan = json.loads((out / "runs.json").read_text())
    if tasks is None:
        tasks = list(evaluate.grimo_eval.scene_paths())
    if layouts is None:
        layouts = range(load_setting(SETTING)["layouts"])
    expected = [(task, index) for task in tasks for index in layouts]
    assert [(r["task"], r["layouts"][0]) for r in plan["runs"].values()] == expected
    assert plan["rua"]["paused_budget_s"] == 3600 and not plan["dynamic_latency"]


def test_rua_matches_grimo_variants(tmp_path):
    import yaml
    from pathlib import Path

    from projects.grimo.evaluation.tests.test_eval_setting import _write_floors, _write_hdrs
    from sharpa_policy_zoo.rua import evaluate

    setting = load_setting(SETTING)
    hdr = _write_hdrs(tmp_path / "hdr", setting)
    floor = _write_floors(tmp_path / "floor", setting)
    out = tmp_path / "rua"
    args = ["--tasks", "T21", "--hdr_dir", str(hdr), "--floor_dir", str(floor), "--dry-run"]
    evaluate.main([*args, "--layouts", "10", "--out", str(out)])
    record = json.loads((out / "runs.json").read_text())
    runs = yaml.safe_load((out / "plan.yaml").read_text())["runs"]
    assert len(runs) == len(record["runs"]) == 30
    _, reference = evaluate.grimo_eval.setting_experiment(
        SETTING,
        [],
        10,
        hdr,
        tmp_path / "il",
        "mobile_stereo",
        ["T21"],
        "localhost",
        8000,
        1,
        "",
        floor_dir=floor,
    )
    for group in reference["runs"].values():
        scene = json.loads(Path(group["scene_config"]).read_text())
        condition = group["condition"]
        for i, layout in enumerate(group["layouts"]):
            name = f"T21_{condition}_l{layout:02d}"
            episode = record["runs"][name]
            run = runs[name]
            assert run["environment_builder"]["num_envs"] == run["rollout_limit"]["num_episodes"] == 1
            assert run["policy"]["episode_stems"] == [f"T21/{condition}/{layout:03d}"]
            assert run["environment"]["scene_config"] == episode["scene_config"]
            actual = json.loads(Path(episode["scene_config"]).read_text())
            assert episode["seeds"] == [group["seeds"][i]] == [actual["randomization"]["seed"]]
            assert episode["visual_variant"] == group["visual_variant"]
            assert actual["task"]["episode_length_s"] == 3600
            if condition == "B":
                assert episode["panel_rgb"] == group["panel_rgb"]
                assert episode["panel_intensity"] == group["panel_intensity"]
            if condition == "C":
                assert actual["light"] == scene["light"]
                assert episode["floor"] == group["floor"]
                assert episode["layout_surfaces"] == [group["layout_surfaces"][i]]
                assert actual["env_materials"] == [scene["env_materials"][i]]

    selected = tmp_path / "selected"
    evaluate.main([*args, "--conditions", "B,C", "--layout-index", "7", "--out", str(selected)])
    subset = json.loads((selected / "runs.json").read_text())["runs"]
    assert list(subset) == ["T21_B_l07", "T21_C_l07"]
    for name, info in subset.items():
        assert info["seeds"] == [setting["seed_base"] + 7] and info["visual_variant"] == 1
        for key in ("layout_surfaces", "panel_rgb"):
            assert info.get(key) == record["runs"][name].get(key)


@pytest.mark.parametrize("conditions", ["A,", "C", "A,A", "X"])
def test_invalid_rua_selection(tmp_path, conditions):
    from sharpa_policy_zoo.rua import evaluate

    with pytest.raises(SystemExit) as exc:
        evaluate.main(["--conditions", conditions, "--layouts", "3", "--dry-run", "--out", str(tmp_path / "out")])
    assert exc.value.code == 2 and not (tmp_path / "out").exists()


@pytest.mark.parametrize("track", ["mobile_stereo", "mobile_stereo_tactile"])
@pytest.mark.parametrize("mode", ["default", "dynamic", "paused", "paired", "parallel"])
def test_single_environment_evaluation(tmp_path, monkeypatch, track, mode):
    import base64
    import io
    import threading
    import yaml
    from pathlib import Path

    from PIL import Image

    from sharpa_policy_protocol.client import PolicyClient
    from sharpa_policy_protocol.model import DecisionBudgetExpired
    from sharpa_policy_protocol.spec import MOBILE_STEREO_TACTILE
    from sharpa_policy_zoo.rua import client, evaluate

    rendezvous = threading.Barrier(2, timeout=10) if mode == "parallel" else None
    dynamic = mode == "dynamic"
    paused = not dynamic
    sessions = []
    tactile = track == "mobile_stereo_tactile"
    fingers = MOBILE_STEREO_TACTILE.tactile_keys
    forces = {key: np.array([i, 1, 2, 0, 0, 0], dtype=np.float32) for i, key in enumerate(fingers)}
    maps = {key: np.full((60, 60, 3), [i, 128, 64], dtype=np.uint8) for i, key in enumerate(fingers)}

    def infer(self, thread, request_id, data, timing, *, remaining_s=None):
        if paused:
            assert remaining_s == 3600
            timing["model_seconds"] = 3599.92
        assert data["step"] == 0 and not data["history"]
        assert set(data["images"]) == set(MOBILE_STEREO.camera_keys) | ({"tactile_deform3"} if tactile else set())
        assert "calibration" in data and "state" in data
        if tactile:
            assert data["tactile"] == {k: v.tolist() for k, v in forces.items()}
            atlas = np.asarray(Image.open(io.BytesIO(base64.b64decode(data["images"]["tactile_deform3"]))))
            assert atlas.shape == (120, 300, 3)
            for i, key in enumerate(fingers):
                y, x = divmod(i, 5)
                assert data["tactile_deform3_tiles"][y][x] == key
                np.testing.assert_array_equal(atlas[y * 60 : (y + 1) * 60, x * 60 : (x + 1) * 60], maps[key])
        else:
            assert "tactile" not in data
        if rendezvous is not None:
            rendezvous.wait()
        sessions.append(thread)
        return {"actions": [native_action(0.25), native_action(-0.5)]}, {}

    def arena(command, **kwargs):
        path = Path(command[command.index("--experiment_config") + 1])
        ((name, run),) = yaml.safe_load(path.read_text())["runs"].items()
        assert run["environment_builder"]["num_envs"] == run["rollout_limit"]["num_episodes"] == 1
        assert run["environment"]["enable_tactile"] is tactile
        assert run["policy"]["track"] == track
        assert run["policy"].get("dynamic_latency", False) is dynamic
        assert run["policy"]["request_timeout_s"] is None
        success = name in ("T03_A_l00", "T03_B_l06")
        policy = PolicyClient(port=run["policy"]["port"], connect_timeout_s=3)
        try:
            policy.hello(D01.name, track, 1, 30)
            policy.reset([0])
            obs = frame(0)
            obs["schema_version"] = SCHEMA_VERSION
            for key in MOBILE_STEREO.camera_keys:
                camera = D01.camera(key)
                obs["vision"][key] = {"color": np.zeros((camera.height, camera.width, 3), np.uint8)}
            obs["stereo_calibration"] = dict(
                K_left=np.eye(3),
                K_right=np.eye(3),
                D_left=np.zeros(5),
                D_right=np.zeros(5),
                R_right_left=np.eye(3),
                t_right_left_m=np.zeros(3),
            )
            if tactile:
                obs.update(tactile=forces, tactile_deform3=maps)
            if dynamic:
                policy.update_obs([obs])
                chunk = policy.get_action_chunk(0, 0)
                assert len(chunk) == 2
            for i, value in enumerate((0.25, -0.5)):
                if dynamic:
                    actual = chunk[i]
                else:
                    policy.update_obs([obs])
                    actual = policy.get_action([0])[0][0]
                for key, expected in native_action(value).items():
                    np.testing.assert_array_equal(actual[key], expected)
            if paused and not success:
                policy.update_obs([obs])
                with pytest.raises(DecisionBudgetExpired):
                    policy.get_action([0])
        finally:
            policy.close()
        results = path.parent / "results"
        (results / name).mkdir(parents=True)
        (results / "arena_experiment_result.json").write_text(json.dumps({"runs": {name: {"status": "completed"}}}))
        episode = dict(env_id=0, success=success, episode_length=2 if paused else 30, terminated_by=["time_out"])
        if paused and not success:
            episode["terminated_by"].append("policy_budget")
        (results / name / "episode_results_rebuild0.jsonl").write_text(json.dumps(episode))

    monkeypatch.setattr(client, "verify_account", lambda account: None)
    monkeypatch.setattr(client.ModelServer, "session", lambda self, env, key: (key, True))
    monkeypatch.setattr(client.ModelServer, "infer", infer)
    monkeypatch.setattr(evaluate.subprocess, "run", arena)
    monkeypatch.setenv("ARENA_FASTSTEREO_ONNX", str(tmp_path / "missing"))
    monkeypatch.setenv("RUA_SAM3_PYTHON", str(tmp_path / "missing"))
    out = tmp_path / "run"
    args = ["--tasks", "T03", "--out", str(out), "--account", "test"]
    if mode == "paired":
        from projects.grimo.evaluation.tests.test_eval_setting import _write_floors, _write_hdrs

        setting = load_setting(SETTING)
        hdr = _write_hdrs(tmp_path / "hdr", setting)
        floors = _write_floors(tmp_path / "floors", setting)
        args.extend(["--conditions", "B,C", "--layout-index", "6", "--hdr_dir", str(hdr), "--floor_dir", str(floors)])
    else:
        args.extend(["--conditions", "A", "--layouts", "2"])
    if tactile:
        args.extend(["--track", track])
    if mode == "parallel":
        args.extend(["--num_envs", "2"])
    if mode == "paused":
        args.append("--paused-budget")
    if dynamic:
        args.append("--dynamic-latency")
    evaluate.main(args)
    assert ("measured latency" in (out / "report.md").read_text()) is dynamic
    record = json.loads((out / "runs.json").read_text())
    assert record["num_envs"] == (2 if mode == "parallel" else 1)
    assert record["track"] == track and record["rua"]["policy_mode"] == "full_action_chunk"
    summary = json.loads((out / "summary.json").read_text())
    assert record["rua"]["simulation_limit_s"] == summary["simulation_limit_s"] == 3600
    assert record["dynamic_latency"] is summary["dynamic_latency"] is dynamic
    for metadata in (record["rua"], summary):
        if paused:
            assert metadata["paused_budget_s"] == 3600
        else:
            assert "paused_budget_s" not in metadata
    assert summary["success_by_budget"]["1h"] == dict(successes=1, episodes=2, rate=0.5)
    assert ("Unpaused Task Limit" in summary["success_by_budget"]) is dynamic
    for name, info in record["runs"].items():
        scene = json.loads(Path(info["scene_config"]).read_text())
        assert scene["task"]["episode_length_s"] == info["episode_length_s"] == 3600
        assert info["task_limit_s"] == record["setting"]["time_limits"]["T03"]["limit_s"] < 3600
        (action,) = (out / name / "turns.jsonl").read_text().splitlines()
        row = json.loads(action)
        assert row["actions"] == [native_action(0.25), native_action(-0.5)] and "call" not in row
    rows = json.loads((out / "episodes.json").read_text())
    seed_base = record["setting"]["seed_base"]
    if mode == "paired":
        assert summary["layout_index"] == 6 and summary["layouts"] == 1
        assert [(r["condition"], r["layout"], r["seed"] - seed_base) for r in rows] == [("B", 6, 6), ("C", 6, 6)]
        assert all(summary["conditions"][c]["invalid"] == 0 for c in ("B", "C"))
    else:
        assert [r["seed"] - seed_base for r in rows] == [0, 1]
    assert [(r["outcome"], r["requests"]) for r in rows] == [("success", 1), ("timeout", 1)]
    if paused:
        assert summary["budget_exhaustions"] == 1
        assert [r["budget_exhausted"] for r in rows] == [False, True]
        assert all(r["budget_seconds"] == pytest.approx(3599.92 + 2 / 30) for r in rows)
    assert len(set(sessions)) == 2
    assert (out / "report.md").is_file()


@pytest.mark.parametrize("seconds", [60, 60 + 1 / 30, 3600, None])
def test_rua_deadlines(seconds):
    from sharpa_policy_zoo.rua.evaluate import score_budgets

    row = dict(outcome="timeout" if seconds is None else "success", time_s=seconds)
    score_budgets(row, 60)
    assert row["within_budget"]["Task Limit"] == (seconds == 60)
    assert row["within_budget"]["1h"] == (seconds is not None)
    score_budgets(row, 60, 120)
    assert row["within_budget"]["Unpaused Task Limit"] == (seconds is not None and seconds <= 120)


def test_registered_rua_tracks_and_launch_command():
    import shlex

    from sharpa_bench.launch import load_registry

    entry = load_registry()["rua"]
    assert tuple(entry["tracks"]) == RuaPolicy.supported_tracks
    assert entry["env"] == "agent_program"
    command = shlex.split(entry["serve"].format(python="python", run_dir="run", port=8123))
    assert command[:3] == ["python", "-m", "sharpa_policy_zoo.rua.client"]
    assert command[-4:] == ["-m", "sharpa_policy_zoo.rua.policy_model", "--port", "8123"]


def test_paused_budget_stops_in_chunk_and_never_pads():
    from sharpa_policy_protocol.model import DecisionBudgetExpired
    from sharpa_policy_zoo.rua.policy_model import PausedBudget

    calls = []

    def ask(msg):
        calls.append((msg["step"], msg["remaining_budget_s"]))
        return {"chunk": {"actions": [native_action(0.5)] * 4}, "model_seconds": 0.9}

    budget = PausedBudget(1, 30)
    policy = RuaPolicy(ask, budget=budget)
    policy.hello(
        dict(schema_version=SCHEMA_VERSION, embodiment=D01.name, track="mobile_stereo", control_hz=30, num_envs=1)
    )
    for _ in range(2):
        policy.update_obs([frame(0)])
        assert len(policy.get_action([0])[0]) == 1
    policy.update_obs([frame(0)])
    with pytest.raises(DecisionBudgetExpired):
        policy.get_action([0])
    assert calls == [(0, 1)]
    assert budget.expired and policy.episodes[0].step == 2


def test_paused_retry_charges_both_turns_without_changing_prompt():
    import io

    from sharpa_policy_zoo.rua.client import Context, decide

    class Stub:
        def session(self, env, key):
            return key, True

        def close(self):
            pass

        def infer(self, thread, request_id, data, timing, *, remaining_s):
            assert "remaining_budget_s" not in data
            if timing["attempt"] == 1:
                assert remaining_s == 10
                timing["model_seconds"] = 3
                raise ConnectionError
            assert remaining_s == 7
            timing["model_seconds"] = 2
            return {"actions": [native_action()]}, {}

    _, _, timing = decide(Stub(), 0, "test", Context(), {"step": 0}, io.StringIO(), 10)
    assert timing["decision_model_seconds"] == 5


def test_model_budget_expires_while_waiting(monkeypatch):
    import queue

    from sharpa_policy_protocol.model import DecisionBudgetExpired
    from sharpa_policy_zoo.rua.transport import ModelServer

    server = ModelServer("/tmp", "model", "xhigh", "guide")
    server.events = queue.Queue()
    monkeypatch.setattr(server, "write", lambda msg: None)
    timing = {}
    with pytest.raises(DecisionBudgetExpired):
        server.infer("thread", "id", {}, timing, remaining_s=0.005)
    assert timing["model_seconds"] == 0.005


def test_paused_first_call_exhausts_budget(tmp_path, monkeypatch):
    from sharpa_policy_protocol.model import DecisionBudgetExpired
    from sharpa_policy_zoo.rua import client
    from sharpa_policy_zoo.rua.policy_model import PausedBudget

    class Args:
        log = tmp_path / "turns.jsonl"
        model = effort = account = "test"

    def infer(self, thread, request_id, data, timing, *, remaining_s):
        assert remaining_s == 3600 and "remaining_budget_s" not in data
        timing["model_seconds"] = remaining_s
        raise DecisionBudgetExpired

    monkeypatch.setattr(client, "verify_account", lambda account: None)
    monkeypatch.setattr(client.ModelServer, "session", lambda self, env, key: (key, True))
    monkeypatch.setattr(client.ModelServer, "infer", infer)
    with client.model_client(Args()) as respond:
        budget = PausedBudget(3600, 30)
        policy = RuaPolicy(respond, budget=budget)
        policy.hello(
            dict(schema_version=SCHEMA_VERSION, embodiment=D01.name, track="mobile_stereo", control_hz=30, num_envs=1)
        )
        policy.update_obs([frame(0)])
        with pytest.raises(DecisionBudgetExpired):
            policy.get_action([0])
        assert budget.expired and budget.model_s == 3600 and policy.episodes[0].step == 0
    assert not Args.log.read_text()
    assert json.loads((tmp_path / "turns.jsonl.requests.jsonl").read_text())["status"] == "budget_exhausted"


def test_parallel_rua_isolates_environment_budgets(tmp_path, monkeypatch):
    import threading
    import yaml
    from pathlib import Path

    from sharpa_policy_zoo.rua import evaluate

    robot = tmp_path / "pose.json"
    robot.write_text("{}")
    barrier = threading.Barrier(2, timeout=5)
    sessions = {}
    out = tmp_path / "out"

    def arena(command, **kwargs):
        path = Path(command[command.index("--experiment_config") + 1])
        ((name, run),) = yaml.safe_load(path.read_text())["runs"].items()
        assert run["environment"]["robot_config"] == str(robot)
        assert run["environment_builder"]["num_envs"] == 1
        assert run["policy"]["request_timeout_s"] is None
        sessions[name] = run["policy"]["port"]
        barrier.wait()
        results = path.parent / "results"
        (results / name).mkdir(parents=True)
        (results / "arena_experiment_result.json").write_text(json.dumps({"runs": {name: {"status": "completed"}}}))
        episode = dict(env_id=0, success=True, episode_length=1, terminated_by=[])
        (results / name / "episode_results_rebuild0.jsonl").write_text(json.dumps(episode))

    monkeypatch.setattr(evaluate.subprocess, "run", arena)
    budgets = []
    durations = iter([60, 120])

    def server(model, *args):
        assert model.budget.model_s == 0 and model.budget.limit_s == 3600
        model.budget.model_s = next(durations)
        budgets.append(model.budget)
        return real_server(model, *args)

    real_server = evaluate.PolicyServer
    monkeypatch.setattr(evaluate, "PolicyServer", server)
    evaluate.main([
        "--tasks",
        "T21",
        "--conditions",
        "B",
        "--layouts",
        "2",
        "--num-envs",
        "2",
        "--stdio",
        "--robot-config",
        str(robot),
        "--out",
        str(out),
    ])
    assert len(set(sessions.values())) == 2
    assert len(budgets) == 2 and budgets[0] is not budgets[1]
    rows = json.loads((out / "episodes.json").read_text())
    assert [r["layout"] for r in rows] == [0, 1]
    assert sorted(r["model_seconds"] for r in rows) == [60, 120]
    assert all(r["budget_seconds"] == pytest.approx(r["model_seconds"] + 1 / 30) for r in rows)
