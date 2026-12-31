# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Exercise both upstream runtimes on synthetic frames without starting a simulator."""

import numpy as np
import os
from pathlib import Path

import pytest

from sharpa_bench.agents.artifact import freeze
from sharpa_policy_protocol.model import PolicyModel
from sharpa_policy_protocol.spec import D01, MOBILE, SCHEMA_VERSION
from sharpa_policy_zoo.aspire.policy_model import AspirePolicy
from sharpa_policy_zoo.rax.policy_model import RaxPolicy

RAX = """
import json

def main(ctx):
    for i in range(3):
        state = json.loads(ctx.call('d01_get_robot_state')['content'][0]['text'])['state']
        view = json.loads(ctx.call('d01_get_observation')['content'][0]['text'])
        assert view['encoding'] == 'sharpa-msgpack-base64' and view['frame']
        state['base_velocity'] = [i, 0, 0]
        ctx.call('d01_step', targets=state)
"""
ASPIRE = """
for i in range(3):
    assert 'color' in get_observation()['vision']['cam_head']
    state = dict(get_robot_state()['state'])
    state['base_velocity'] = [i, 0, 0]
    step(state)
"""


@pytest.mark.parametrize(("policy", "source"), [(RaxPolicy, RAX), (AspirePolicy, ASPIRE)])
@pytest.mark.parametrize("track", ["mobile", "mobile_stereo", "mobile_stereo_tactile"])
def test_two_steps_and_reset(policy: type[PolicyModel], source: str, tmp_path, track, monkeypatch):
    if "ARENA_AGENT_UPSTREAMS" not in os.environ:
        pytest.skip("Set ARENA_AGENT_UPSTREAMS to the root of both pinned upstream checkouts")
    stereo = track != "mobile"
    if stereo:
        from sharpa_bench.agents import faststereo

        def predict(left, right, calibration):
            assert left[0, 0, 0] == 0 and right[0, 0, 0] == 1
            return np.array([[0.5, np.nan]], dtype=np.float32)

        monkeypatch.setattr(faststereo, "estimate_depth", predict)
        if policy is RaxPolicy:
            source = source.replace(
                "        state['base_velocity']",
                """        result = ctx.call('d01_faststereo', pixels_xy=[[0,0],[1,0]])
        assert json.loads(result['content'][0]['text'])['depth_m'] == [0.5, None]
        state['base_velocity']""",
            )
        else:
            from sharpa_policy_zoo.aspire.policy_model import AspireEpisode

            def segment(self, frame, camera_name, text):
                assert camera_name == "cam_head" and text == "chair"
                return {
                    "shape": [1, 2],
                    "results": [
                        {"shape": [1, 2], "mask_base64": "AQA=", "box": [0, 0, 1, 1], "score": 0.75, "label": text}
                    ],
                }

            monkeypatch.setattr(AspireEpisode, "segment_text", segment)
            source = source.replace(
                "    step(state)",
                "    result = segment_text('cam_head', 'chair')\n    assert result.ok and"
                " result.segmentations[0].mask[0,0] and result.segmentations[0].label == 'chair'\n    step(state)",
            )
            source = source.replace(
                "    step(state)",
                "    depths = faststereo([[0,0],[1,0]])['depth_m']\n    assert depths[0] == 0.5 and depths[1] is None\n"
                "    step(state)",
            )
    if track == "mobile_stereo_tactile" and policy is RaxPolicy:
        source = source.replace(
            "        view =",
            """        force = json.loads(ctx.call('d01_get_robot_state')['content'][0]['text'])['tactile']
        assert force['right_index'][0] == i
        view =""",
        )
    if track == "mobile_stereo_tactile" and policy is AspirePolicy:
        source = source.replace(
            "    step(state)",
            """    assert get_robot_state()['tactile']['right_index'][0] == i
    frame = get_observation()
    assert frame['tactile']['right_index'][0] == i
    assert frame['tactile_deform3']['left_thumb'][59,59,2] == 200 + i
    step(state)""",
        )
    candidate = tmp_path / policy.entrypoint
    candidate.write_text(source)
    artifact = tmp_path / "artifact"
    freeze(candidate, artifact, policy.name, track, "T21")
    model = policy(artifact, Path(os.environ["ARENA_AGENT_UPSTREAMS"]) / policy.name)
    model.hello(dict(schema_version=SCHEMA_VERSION, embodiment=D01.name, track=track, num_envs=1, control_hz=30))
    state = MOBILE.split(np.zeros(69, dtype=np.float32), D01)
    vision = {key: {"color": np.zeros((1, 2, 3), dtype=np.uint8)} for key in MOBILE.camera_keys}
    frame = dict(env_idx=0, instruction="test", state=state, vision=vision)
    if stereo:
        frame["vision"]["cam_head_right"] = {"color": np.ones((1, 2, 3), dtype=np.uint8)}
        frame["stereo_calibration"] = {}
    if track == "mobile_stereo_tactile":
        from sharpa_policy_protocol.spec import MOBILE_STEREO_TACTILE

        keys = MOBILE_STEREO_TACTILE.tactile_keys
        frame["tactile"] = {k: np.zeros(6, dtype=np.float32) for k in keys}
        frame["tactile_deform3"] = {k: np.zeros((60, 60, 3), dtype=np.uint8) for k in keys}
    try:
        for expected in (0, 1, 0):
            if expected == 0:
                model.reset([0])
            if track == "mobile_stereo_tactile":
                frame["tactile"]["right_index"][0] = expected
                frame["tactile_deform3"]["left_thumb"][59, 59, 2] = 200 + expected
            model.update_obs([frame])
            assert model.get_action([0])[0][0]["base_velocity"][0] == expected
    finally:
        model.reset([0])


def test_faststereo_depth_uses_resized_disparity_and_raw_left_pixel_grid(monkeypatch):
    from types import SimpleNamespace

    from sharpa_bench.agents import faststereo

    class Session:
        def get_inputs(self):
            return [SimpleNamespace(shape=[1, 3, 32, 32])]

        def run(self, names, feed):
            assert names == ["disparity"]
            assert set(feed) == {"left_image", "right_image"}
            assert feed["left_image"].shape == (1, 3, 32, 32)
            return [np.full((1, 1, 32, 32), 2, dtype=np.float32)]

    monkeypatch.setattr(faststereo, "_session", lambda _: Session())
    K = np.array([[40.0, 0, 32], [0, 40.0, 16], [0, 0, 1]])
    cal = dict(
        K_left=K,
        K_right=K,
        D_left=np.zeros(5),
        D_right=np.zeros(5),
        R_right_left=np.eye(3),
        t_right_left_m=np.array([-0.06, 0, 0]),
    )
    rgb = np.zeros((32, 64, 3), np.uint8)
    frame = dict(vision={"cam_head": {"color": rgb}, "cam_head_right": {"color": rgb}}, stereo_calibration=cal)
    # At full resolution disparity is four pixels: 40 px * 0.06 m / 4 px.
    invisible, center = faststereo.sample_depth(frame, [[0, 16], [32, 16]])["depth_m"]
    assert invisible is None and center == pytest.approx(0.60)


def test_interactive_terminal_snapshot_can_be_archived(tmp_path):
    from sharpa_policy_zoo.rax.development import DevelopmentEpisode

    episode = DevelopmentEpisode({"track": "mobile"})
    episode.folder = tmp_path
    frame = {
        "state": {"joint": np.array([1])},
        "instruction": "test",
        "vision": {"cam_head": {"color": np.zeros((2, 2, 3), np.uint8)}},
    }
    episode.update_obs([frame])
    episode.reset([0])
    state, _ = episode.call("d01_get_robot_state", {})
    assert state["step_id"] == 0 and state["state"]["joint"] == [1]
    with pytest.raises(ValueError, match="ended"):
        episode.call("d01_step", {})
    episode.close()
    assert (tmp_path / "head.jpg").exists()
