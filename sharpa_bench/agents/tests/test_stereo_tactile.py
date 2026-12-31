# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Exercise RAX and ASPIRE on the same stereo and deformation observations."""

import base64
import io
import json
import numpy as np

import pytest
from PIL import Image

from sharpa_bench.agents.artifact import freeze
from sharpa_policy_protocol import codec
from sharpa_policy_protocol.frames import make_obs_frame, validate_obs_frame
from sharpa_policy_protocol.spec import D01, MOBILE_STEREO, MOBILE_STEREO_TACTILE
from sharpa_policy_zoo.rax.development import DevelopmentEpisode
from sharpa_policy_zoo.rax.policy_model import RaxPolicy


@pytest.fixture
def tactile_frame():
    interface = MOBILE_STEREO_TACTILE
    assert (interface.part_keys, interface.camera_keys) == (MOBILE_STEREO.part_keys, MOBILE_STEREO.camera_keys)
    vision = {}
    for i, k in enumerate(interface.camera_keys):
        cam = D01.camera(k)
        vision[k] = np.full((cam.height, cam.width, 3), i, dtype=np.uint8)
    maps = {k: np.full((60, 60, 3), i, dtype=np.uint8) for i, k in enumerate(interface.tactile_keys)}
    state = interface.split(np.zeros(interface.dim(D01), dtype=np.float32), D01)
    forces = interface.split_tactile(np.arange(60, dtype=np.float32), D01)
    frame = make_obs_frame(0, "test", vision, state, forces, maps)
    frame["stereo_calibration"] = dict(
        K_left=np.eye(3),
        K_right=np.eye(3),
        D_left=np.zeros(5),
        D_right=np.zeros(5),
        R_right_left=np.eye(3),
        t_right_left_m=np.array([-0.06, 0, 0]),
    )
    wire = codec.obs_frame_from_wire(codec.unpack(codec.pack(codec.obs_frame_to_wire(frame))))
    inputs = ("force", "deform3")
    validate_obs_frame(wire, interface, D01, inputs)
    with pytest.raises(AssertionError):
        validate_obs_frame({k: v for k, v in wire.items() if k != "tactile_deform3"}, interface, D01, inputs)
    with pytest.raises(AssertionError):
        validate_obs_frame({**wire, "tactile": {**wire["tactile"], "private": np.zeros(6)}}, interface, D01, inputs)
    with pytest.raises(AssertionError):
        validate_obs_frame(wire, MOBILE_STEREO, D01, inputs)
    return wire


def test_aspire_initial_input_and_contract(tmp_path, tactile_frame):
    from sharpa_bench.agents.observe import InitialObservation
    from sharpa_policy_protocol.spec import SCHEMA_VERSION
    from sharpa_policy_zoo.aspire.evosearch import runtime_contract

    track = MOBILE_STEREO_TACTILE.track
    model = InitialObservation(tmp_path)
    model.hello(dict(schema_version=SCHEMA_VERSION, embodiment=D01.name, track=track, num_envs=1, control_hz=30))
    model.update_obs([tactile_frame])
    info = json.loads((tmp_path / "observation.json").read_text())
    assert info["tactile"] == {k: v.tolist() for k, v in tactile_frame["tactile"].items()}
    assert set(model.get_action([0])[0][0]) == set(info["state"]) == set(MOBILE_STEREO.part_keys)
    contract = runtime_contract(dict(track=track))
    assert all(name in contract for name in ("tactile_deform3", "tactile[finger]", "segment_text", "faststereo"))
    assert "tactile" not in runtime_contract(dict(track="mobile_stereo"))


def test_rax_stereo_tactile_observations(tmp_path, tactile_frame):
    interface = MOBILE_STEREO_TACTILE
    wire = tactile_frame
    forces, maps = wire["tactile"], wire["tactile_deform3"]
    episode = DevelopmentEpisode(dict(track=interface.track))
    episode.update_obs([wire])
    meta, blocks = episode.call("d01_get_observation", {})
    assert meta["camera_order"] == ["cam_head", "cam_head_right"]
    assert [b["mimeType"] for b in blocks] == ["image/jpeg", "image/jpeg", "image/png"]
    atlas = np.asarray(Image.open(io.BytesIO(base64.b64decode(blocks[-1]["data"]))))
    for row, keys in enumerate(meta["tactile_deform3_tiles"]):
        for col, key in enumerate(keys):
            np.testing.assert_array_equal(atlas[row * 60 : (row + 1) * 60, col * 60 : (col + 1) * 60], maps[key])
    assert episode.call("d01_get_robot_state", {})[0]["tactile"]["right_index"] == forces["right_index"].tolist()
    program = tmp_path / "controller.py"
    program.write_text("def main(ctx): pass")
    freeze(program, tmp_path / "artifact", "rax", interface.track, "T01")
    model = RaxPolicy(tmp_path / "artifact", tmp_path)
    frozen = codec.unpack(base64.b64decode(object.__new__(model.episode_type).observation(wire)["frame"]))
    for key in maps:
        np.testing.assert_array_equal(frozen["tactile_deform3"][key], maps[key])
    assert frozen["stereo_calibration"].keys() == wire["stereo_calibration"].keys()


def test_tactile_interface_matches_public_format():
    from sharpa_d01.tactile.config import DEFORM3_MM_PER_CODE_SQUARED, DEFORM3_ZERO_CODE
    from sharpa_policy_zoo.rax.research import TACTILE_TOOLS, tactile_interface

    assert not tactile_interface("mobile_stereo")
    note = tactile_interface("mobile_stereo_tactile")
    assert "tactile[finger]" in note and "frame['tactile_deform3'][finger]" in note
    assert "tactile_deform3_tiles" in note and "60x60x3" in note
    assert str(list(DEFORM3_ZERO_CODE)).replace(" ", "") in note
    assert str(DEFORM3_MM_PER_CODE_SQUARED) in note
    assert "N" in TACTILE_TOOLS["d01_get_robot_state"]
    assert "Third image" in TACTILE_TOOLS["d01_get_observation"]


def test_unsupported_agent_rejected_before_authorization():
    from types import SimpleNamespace

    from sharpa_bench.agents.explore import validate_exploration

    with pytest.raises(ValueError, match="Unsupported agent track"):
        validate_exploration(SimpleNamespace(track="mobile_stereo_tactile", policy="unknown"))


def test_stereo_tactile_uses_same_held_out_scene(tmp_path):
    from pathlib import Path

    from projects.grimo.evaluation.grimo_eval import setting_experiment

    scenes = []
    for track in ("mobile_stereo", "mobile_stereo_tactile"):
        config, record = setting_experiment(
            "grimo24_v1", ["A"], 1, None, tmp_path / track, track, ["T21"], "localhost", 8000, 1, "", ""
        )
        (run,) = config["runs"].values()
        assert run["environment"]["enable_tactile"] is (track == "mobile_stereo_tactile")
        assert run["policy"]["track"] == track
        (info,) = record["runs"].values()
        scenes.append(json.loads(Path(info["scene_config"]).read_text()))
    assert scenes[0] == scenes[1]


def test_registry_matches_policy_track_support():
    import yaml
    from pathlib import Path

    from sharpa_policy_zoo.aspire.policy_model import AspirePolicy

    registry = Path(__file__).resolve().parents[3] / "sharpa_policy_zoo/registry.yaml"
    policies = yaml.safe_load(registry.read_text())["policies"]
    for policy in (RaxPolicy, AspirePolicy):
        assert tuple(policies[policy.name]["tracks"]) == policy.supported_tracks
