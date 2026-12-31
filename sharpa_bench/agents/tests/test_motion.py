# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import os
from pathlib import Path

import pytest

from sharpa_bench.agents.artifact import freeze
from sharpa_bench.agents.motion import query
from sharpa_policy_protocol.frames import make_obs_frame
from sharpa_policy_protocol.server import PolicyServer, codec
from sharpa_policy_protocol.spec import D01, MOBILE_STEREO, SCHEMA_VERSION
from sharpa_policy_zoo.aspire.policy_model import AspirePolicy
from sharpa_policy_zoo.rax.policy_model import RaxPolicy

gpu = pytest.mark.skipif(not os.environ.get("ARENA_CUROBO_HOME"), reason="Requires isolated cuRobo runtime")
native = pytest.mark.skipif(not os.environ.get("ARENA_AGENT_UPSTREAMS"), reason="Requires pinned agent sources")


def observation():
    state = {"torso_joint_state": np.zeros(8)}
    for side in ["left", "right"]:
        state[side + "_arm_joint_state"] = np.array([0.65, 0.18, 0.0, 1.1, 0.0, 0.0, 0.0])
        state[side + "_ee_joint_state"] = np.zeros(22)
    state["torso_joint_state"][4] = 0.1
    state["base_velocity"] = np.zeros(3)
    rng = np.random.default_rng(440)
    left = rng.integers(0, 256, (480, 640, 3), dtype=np.uint8)
    K = np.array([[350.0, 0, 320], [0, 350.0, 240], [0, 0, 1.0]])
    return dict(
        state=state,
        vision={
            "cam_head": {"color": left},
            "cam_head_right": {"color": np.roll(left, -30, axis=1)},
        },
        stereo_calibration=dict(
            K_left=K,
            K_right=K,
            D_left=np.zeros(5),
            D_right=np.zeros(5),
            R_right_left=np.eye(3),
            t_right_left_m=np.array([-0.12, 0.0, 0.0]),
        ),
    )


ASPIRE = """
for i in range(3):
    state = dict(get_robot_state()['state'])
    for arm in ['left','right']:
        key = arm + '_arm_joint_state'
        q = list(state[key])
        q[0] += 0.12
        pose = forward_kinematics(arm, q)
        solution = solve_ik(arm, pose['position'], pose['quaternion_wxyz'])
        assert solution['ok']
        state[key] = list(solution['joints'])
        if i == 0:
            check = check_collision(arm)
            assert check['ok'] and check['feasible']
            plan = plan_motion(arm,pose['position'],pose['quaternion_wxyz'])
            assert plan['ok'] and len(plan['trajectory']) > 1
            bad = solve_ik(arm, [6,0,0], [1,0,0,0])
            assert not bad['ok'] and 'joints' not in bad and bad['error'] == 'no_solution'
    state['base_velocity'] = [i,0,0]
    step(state)
"""
RAX = """
import json
def main(ctx):
    def call(name, **args):
        return json.loads(ctx.call('d01_' + name, **args)['content'][0]['text'])
    for i in range(3):
        state = call('get_robot_state')['state']
        for arm in ['left','right']:
            key = arm + '_arm_joint_state'
            q = list(state[key])
            q[0] += 0.12
            pose = call('forward_kinematics',arm=arm,joints=q)
            solution = call('solve_ik',arm=arm,position=pose['position'],quaternion_wxyz=pose['quaternion_wxyz'])
            assert solution['ok']
            state[key] = solution['joints']
            if i == 0:
                check = call('check_collision',arm=arm)
                assert check['ok'] and check['feasible']
                plan = call('plan_motion',arm=arm,position=pose['position'],quaternion_wxyz=pose['quaternion_wxyz'])
                assert plan['ok'] and len(plan['trajectory']) > 1
                bad = call('solve_ik',arm=arm,position=[6,0,0],quaternion_wxyz=[1,0,0,0])
                assert not bad['ok'] and 'joints' not in bad and bad['error'] == 'no_solution'
        state['base_velocity'] = [i,0,0]
        ctx.call('d01_step',targets=state)
"""


def frame(i):
    o = observation()
    state = o["state"]
    state["torso_joint_state"][4] += i * 0.04
    for arm in ("left", "right"):
        state[arm + "_arm_joint_state"][0] += i * 0.03
    images = {k: np.zeros((D01.camera(k).height, D01.camera(k).width, 3), np.uint8) for k in MOBILE_STEREO.camera_keys}
    for key, camera in o["vision"].items():
        images[key] = camera["color"]
    f = make_obs_frame(i, "test", images, state)
    f["stereo_calibration"] = o["stereo_calibration"]
    return f


@pytest.mark.parametrize("policy,program", [(RaxPolicy, RAX), (AspirePolicy, ASPIRE)])
@gpu
@native
def test_frozen(policy, program, tmp_path):
    src = tmp_path / policy.entrypoint
    src.write_text(program)
    freeze(src, tmp_path / "artifact", policy.name, "mobile_stereo", "T01")
    model = policy(
        tmp_path / "artifact",
        Path(os.environ["ARENA_AGENT_UPSTREAMS"]).resolve() / policy.name,
    )
    dispatch = PolicyServer(model).dispatch
    dispatch(
        "hello",
        dict(
            schema_version=SCHEMA_VERSION,
            embodiment=D01.name,
            track="mobile_stereo",
            num_envs=2,
            control_hz=30,
        ),
    )
    fs = [frame(i) for i in range(2)]
    try:
        for step in range(3):
            if step == 2:
                dispatch("reset", dict(env_ids=[0]))
            dispatch(
                "update_obs",
                dict(frames=[codec.obs_frame_to_wire(f, None) for f in fs]),
            )
            chunks = dispatch("get_action", dict(env_ids=[1, 0]))
            for i, (action,) in zip([1, 0], chunks):
                assert action["base_velocity"][0] == (0 if step == 2 and i == 0 else step)
                for arm in ("left", "right"):
                    state = fs[i]["state"]
                    key = arm + "_arm_joint_state"
                    q = state[key].copy()
                    q[0] += 0.12
                    p, r = (
                        query(
                            "forward_kinematics",
                            fs[i],
                            dict(arm=arm, joints=list(map(float, j))),
                        )
                        for j in (q, action[key])
                    )
                    assert np.linalg.norm(np.subtract(p["position"], r["position"])) < 0.0032
    finally:
        model.reset([0, 1])


@gpu
def test_invalid():
    for kw in [
        dict(arm="invalid"),
        dict(arm="left", joints=[0] * 6),
        dict(arm="right", joints=[np.nan] * 7),
    ]:
        assert query("forward_kinematics", frame(0), kw) == dict(ok=False, error="invalid_request")


@gpu
def test_development():
    from sharpa_policy_zoo.rax.development import DevelopmentEpisode

    episode = DevelopmentEpisode({"track": "mobile_stereo"})
    episode.update_obs([frame(0)])
    pose, _ = episode.call("d01_forward_kinematics", dict(arm="left"))
    solution, _ = episode.call(
        "d01_solve_ik",
        dict(
            arm="left",
            position=pose["position"],
            quaternion_wxyz=pose["quaternion_wxyz"],
        ),
    )
    assert solution["ok"] and solution["step_id"] == pose["step_id"] == 0
    episode.reset([0])
    with pytest.raises(ValueError):
        episode.call("d01_forward_kinematics", dict(arm="left"))


def test_development_contract(monkeypatch):
    from sharpa_policy_zoo.aspire.evosearch import runtime_contract
    from sharpa_policy_zoo.rax.research import tool_definitions

    monkeypatch.delenv("ARENA_CUROBO_HOME", raising=False)
    assert "plan_motion" not in runtime_contract({"track": "mobile_stereo"})
    monkeypatch.setenv("ARENA_CUROBO_HOME", "configured")
    schemas = {s["name"]: s["inputSchema"] for s in tool_definitions()}
    for name in ["forward_kinematics", "solve_ik", "check_collision", "plan_motion"]:
        assert name in runtime_contract({"track": "mobile_stereo"})
        assert name not in runtime_contract({"track": "mobile"})
        assert "arm" in schemas["d01_" + name]["required"]


@gpu
def test_bad_depth(monkeypatch):
    from sharpa_bench.agents import faststereo

    monkeypatch.setattr(
        faststereo,
        "estimate_depth",
        lambda *_: np.full((480, 640), np.nan, dtype=np.float32),
    )
    assert query(
        "plan_motion",
        frame(0),
        dict(arm="right", position=[0, 0, 0], quaternion_wxyz=[1, 0, 0, 0]),
    ) == dict(ok=False, error="insufficient_depth")


@pytest.mark.parametrize("policy", [RaxPolicy, AspirePolicy])
@native
def test_sandbox_cannot_see_host_inputs(policy, tmp_path, monkeypatch):
    import subprocess
    import sys

    src = tmp_path / policy.entrypoint
    src.write_text("pass\n")
    freeze(src, tmp_path / "artifact", policy.name, "mobile_stereo", "T01")
    model = policy(
        tmp_path / "artifact",
        Path(os.environ["ARENA_AGENT_UPSTREAMS"]).resolve() / policy.name,
    )
    sentinel = tmp_path / "scene.usda"
    sentinel.write_text("private")
    monkeypatch.setenv("TEST_PRIVATE_SCENE", str(sentinel))
    command = model.command()
    # Reuse every mount and namespace from the actual executor, changing only the payload.
    probe = """import os, sys
assert os.path.isfile(sys.argv[1])
assert 'TEST_PRIVATE_SCENE' not in os.environ
assert 'ARENA_CUROBO_HOME' not in os.environ
assert not any(os.path.exists(p) for p in sys.argv[2:])
"""
    hidden = [
        sentinel,
        Path(os.getenv("ARENA_CUROBO_HOME", ".")) / "robot.json",
        Path.cwd() / "d01.urdf",
        Path.cwd() / "staging",
        model.upstream,
    ]
    subprocess.run(
        command[: command.index("--") + 1]
        + [
            sys.executable,
            "-I",
            "-c",
            probe,
            "/program/" + policy.entrypoint,
            *map(str, hidden),
        ],
        check=True,
        timeout=15,
    )


@pytest.mark.parametrize(
    "field",
    [
        "world_pose",
        "ground_truth_depth",
        "objects",
        "contact_report",
        "state",
        "stereo_calibration",
        "camera",
        "instruction",
    ],
)
def test_reject_nonpublic_observation(field):
    from sharpa_bench.agents.motion import check_public_frame

    f = frame(0)
    check_public_frame(f)
    if field in ("state", "stereo_calibration"):
        f[field]["world_pose"] = np.eye(4)
    elif field == "camera":
        f["vision"]["cam_head"]["depth"] = np.ones((480, 640))
    elif field == "instruction":
        f[field] = {"objects": "private"}
    else:
        f[field] = "private"
    with pytest.raises((AssertionError, ValueError)):
        check_public_frame(f)


def test_only_public_input(monkeypatch):
    import json

    from sharpa_bench.agents import faststereo
    from sharpa_bench.agents import motion as bridge

    f = observation()
    f.update(world_pose="secret", objects="secret", depth="secret", contact_report="secret")
    f["state"]["hidden"] = "secret"

    def depth(left, right, c):
        assert left is f["vision"]["cam_head"]["color"]
        assert right is f["vision"]["cam_head_right"]["color"]
        assert c is f["stereo_calibration"]
        return np.ones((480, 640), np.float32)

    monkeypatch.setattr(faststereo, "estimate_depth", depth)

    class Fake:
        def sendall(self, value):
            body = json.loads(value)
            assert set(body) == {"method", "state", "args", "depth", "shape", "K", "D"}
            assert set(body["state"]) == set(bridge._KEYS)
            assert b"secret" not in value

        def readline(self):
            return b'{"ok":true}'

    fake = Fake()
    fake.reader = fake.sock = fake
    monkeypatch.setattr(bridge, "_worker", fake)
    assert bridge.query("plan_motion", f, dict(arm="left"))["ok"]


def test_d01_arm_clearance_at_reset(tmp_path, monkeypatch):
    """Use authored robot geometry only, without a simulator or a GPU."""
    import runpy

    pytest.importorskip("pxr")
    from scipy.spatial.distance import cdist

    from sharpa_bench.agents.motion.export import export
    from sharpa_bench.agents.motion.scene import balls

    export(tmp_path)
    monkeypatch.setenv("ARENA_CUROBO_HOME", str(tmp_path))
    # Load the freshly exported model without changing a running planner's module globals.
    model = runpy.run_path(str(Path(__file__).parents[1] / "motion" / "planning.py"))
    q = {j.get("name"): 0.0 for j in model["JOINTS"] if j.get("type") == "revolute"}

    def clearance(side, angle):
        joints = {**q, f"{side}_arm_joint_2": angle}
        centers, radii, names = balls(model["frames"](joints)[1], model["ROBOT"])
        arm = np.array([name.startswith(side + "_arm_link_") for name in names])
        body = np.array(names) == "lower_body_link_2"
        return (cdist(centers[arm], centers[body]) - radii[arm, None] - radii[body]).min()

    for side in ("left", "right"):
        assert clearance(side, 0.0) > 0
        assert clearance(side, -0.15) > 0
        assert clearance(side, 0.15) < 0


def test_flat_collider_spheres_stay_inside():
    from itertools import product

    pytest.importorskip("pxr")
    from sharpa_bench.agents.motion.export import fit_convex_spheres

    bounds = np.array([0.20, 0.08, 0.045])
    points = np.array(list(product((-1, 1), repeat=3))) * bounds
    spheres = list(fit_convex_spheres(points))
    assert spheres
    for sphere in spheres:
        assert sphere["radius"] > 0
        assert np.all(np.abs(sphere["center"]) + sphere["radius"] <= bounds + 1e-10)
