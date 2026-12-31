# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""CPU tests of the benchmark policy protocol: specs, codec, transport and the episode reader."""

import io
import numpy as np
import socket
import threading
from pathlib import Path

import pytest

from sharpa_policy_protocol import codec
from sharpa_policy_protocol.frames import action_frames_from_matrix, make_obs_frame, validate_obs_frame
from sharpa_policy_protocol.spec import CORE, D01, SCHEMA_VERSION

NUM_ROWS = 8
"""Rows of a synthetic session."""


def _random_obs_frame(env_idx: int, rng: np.random.Generator) -> dict:
    images = {
        camera.key: rng.integers(0, 256, (camera.height, camera.width, 3), dtype=np.uint8) for camera in D01.cameras
    }
    state = {part.key: rng.standard_normal(part.dim).astype(np.float32) for part in D01.parts}
    return make_obs_frame(env_idx, "pick", images, state)


def test_d01_spec_matches_simulator_joint_order():
    from sharpa_d01.robot.joints import ARM_JOINTS, BODY_JOINTS, HAND_JOINTS

    # The base velocity part names velocity components, not simulator joints.
    spec_names = [name for part in D01.parts if not part.velocity for name in part.joint_names]
    assert sorted(spec_names) == sorted(BODY_JOINTS + ARM_JOINTS + HAND_JOINTS)
    assert D01.part("torso_joint_state").joint_names == tuple(BODY_JOINTS)
    assert CORE.dim(D01) == 66


def test_mobile_track_appends_base_velocity():
    from sharpa_policy_protocol.spec import MOBILE, interface_for_track

    assert interface_for_track("mobile") is MOBILE
    assert MOBILE.dim(D01) == 69
    mask = MOBILE.position_mask(D01)
    assert mask[:66].all() and not mask[66:].any()
    assert CORE.position_mask(D01).all()
    parts = MOBILE.split(np.arange(69, dtype=np.float32), D01)
    assert parts["base_velocity"].tolist() == [66.0, 67.0, 68.0]


def test_mobile_tactile_track_combines_base_and_tactile():
    from sharpa_policy_protocol.spec import MOBILE, MOBILE_TACTILE, TRACKS

    assert MOBILE_TACTILE.part_keys == MOBILE.part_keys
    assert MOBILE_TACTILE.tactile_keys == tuple(sensor.key for sensor in D01.tactile)
    assert MOBILE_TACTILE.dim(D01) == 69 and MOBILE_TACTILE.tactile_dim(D01) == 60
    assert set(TRACKS) == {"core", "mobile", "mobile_tactile", "mobile_stereo", "mobile_stereo_tactile"}


def test_session_detection_accepts_platform_and_replay_layouts(tmp_path):
    import h5py
    import json

    from sharpa_policy_protocol.dataset import episode_file, is_complete_session, make_manifest, session_task

    def session(name: str, file_name: str, meta: dict) -> Path:
        directory = tmp_path / name
        directory.mkdir()
        (directory / "meta.json").write_text(json.dumps(meta))
        with h5py.File(directory / file_name, "w") as file:
            file.attrs["complete"] = 1
        return directory

    platform = session("north_a", "north_a.h5", {"finalized": True})
    replay = session(
        "2026-11-26_x",
        "recording.hdf5",
        {"status": "complete", "task": {"id": "T01"}, "native_metadata": {"finalized": True}},
    )
    interrupted = session(
        "2026-11-26_y",
        "recording.hdf5",
        {"status": "interrupted", "task": {"id": "T01"}, "native_metadata": {"finalized": True}},
    )
    assert episode_file(platform).name == "north_a.h5" and episode_file(replay).name == "recording.hdf5"
    assert is_complete_session(platform) and is_complete_session(replay) and not is_complete_session(interrupted)
    assert session_task(replay) == "T01"
    manifest = make_manifest(tmp_path, "pick", val_fraction=0.0, seed=0, tasks=("T01",))
    assert manifest.train == ["2026-11-26_x"]


def test_interface_concat_and_split_round_trip():
    vector = np.arange(CORE.dim(D01), dtype=np.float32)
    parts = CORE.split(vector, D01)
    assert parts["left_arm_joint_state"].tolist() == list(range(7))
    np.testing.assert_array_equal(CORE.concat(parts, D01), vector)


def test_codec_round_trips_arrays_and_jpeg_frames():
    rng = np.random.default_rng(0)
    message = {"id": 3, "values": [np.arange(6, dtype=np.float32).reshape(2, 3), np.int64(4)], 5: "int key"}
    decoded = codec.unpack(codec.pack(message))
    np.testing.assert_array_equal(decoded["values"][0], message["values"][0])
    assert decoded["values"][1] == 4 and decoded[5] == "int key"

    frame = _random_obs_frame(1, rng)
    frame["vision"]["cam_head"]["color"][:] = (200, 30, 10)
    wire = codec.unpack(codec.pack(codec.obs_frame_to_wire(frame)))
    restored = codec.obs_frame_from_wire(wire)
    validate_obs_frame(restored, CORE, D01)
    # A uniform red image stays red: channels are not swapped.
    assert np.abs(restored["vision"]["cam_head"]["color"].astype(int) - (200, 30, 10)).max() <= 3


def test_encode_jpeg_keeps_full_resolution_chroma():
    from PIL import Image, JpegImagePlugin

    rgb = np.zeros((32, 32, 3), np.uint8)
    rgb[:, ::2] = (255, 0, 0)
    rgb[:, 1::2] = (0, 0, 255)
    data = codec.encode_jpeg(rgb)
    # Pillow reports 4:4:4 as sampling 0, the encoding of recorded episodes.
    assert JpegImagePlugin.get_sampling(Image.open(io.BytesIO(data))) == 0
    # Alternating one-pixel red and blue columns survive, which 4:2:0 would blend into purple.
    decoded = codec.decode_jpeg(data).astype(int)
    assert np.abs(decoded - rgb.astype(int)).mean() < 10


def test_server_and_client_exchange_batched_requests():
    from sharpa_policy_protocol.client import PolicyClient
    from sharpa_policy_protocol.model import PolicyModel
    from sharpa_policy_protocol.server import PolicyServer

    class EchoModel(PolicyModel):
        name = "echo"

        @property
        def action_horizon(self):
            return 2

        def configure(self):
            self.last = {}
            self.resets = []

        def reset(self, env_ids):
            self.resets.append(env_ids)

        def update_obs(self, frames):
            for frame in frames:
                self.last[frame["env_idx"]] = CORE.concat(frame["state"], D01)

        def get_action(self, env_ids):
            return [action_frames_from_matrix(np.stack([self.last[i], self.last[i] + 1]), CORE, D01) for i in env_ids]

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    model = EchoModel()
    server = PolicyServer(model, "127.0.0.1", port)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    client = PolicyClient("127.0.0.1", port, connect_timeout_s=10)
    reply = client.hello("sharpa_d01", "core", num_envs=2, control_hz=30.0)
    assert reply["schema_version"] == SCHEMA_VERSION and reply["action_horizon"] == 2
    assert reply["obs_history"] is True
    rng = np.random.default_rng(1)
    frames = [_random_obs_frame(i, rng) for i in range(2)]
    client.reset([0, 1])
    client.update_obs(frames)
    chunks = client.get_action([1])
    assert len(chunks) == 1 and len(chunks[0]) == 2
    np.testing.assert_allclose(chunks[0][1]["torso_joint_state"], frames[1]["state"]["torso_joint_state"] + 1)
    assert model.resets == [[0, 1]]
    with pytest.raises(RuntimeError, match="Track"):
        client.hello("sharpa_d01", "mobile", num_envs=2, control_hz=30.0)
    client.close()


def test_episode_reader_reads_a_session(tmp_path):
    from sharpa_policy_protocol.dataset import EpisodeReader, is_complete_session

    session = _write_session(tmp_path / "session")
    assert is_complete_session(session)
    reader = EpisodeReader(session / "recording.hdf5")
    assert reader.states.shape == (NUM_ROWS, 66) and reader.actions.shape == (NUM_ROWS, 66)
    actions, is_pad = reader.action_chunk(reader.num_samples - 2, 5)
    assert is_pad.tolist() == [False, False, True, True, True]
    np.testing.assert_array_equal(actions[2], reader.actions[-1])
    frame = reader.obs_frame(4, "pick")
    reader.close()
    validate_obs_frame(frame, CORE, D01)
    np.testing.assert_array_equal(CORE.concat(frame["state"], D01), reader.states[4])


def test_manifest_end_rows_cut_episodes(tmp_path):
    from sharpa_policy_protocol.dataset import DatasetManifest, EpisodeReader

    session = _write_session(tmp_path / "session")
    full = EpisodeReader(session / "recording.hdf5")
    manifest = DatasetManifest(
        root=tmp_path,
        instruction="pick",
        train=[session.name],
        val=[],
        instructions={},
        end_rows={session.name: 4},
    )
    manifest.save(tmp_path / "manifest.json")
    reader = DatasetManifest.load(tmp_path / "manifest.json").reader(session.name)
    assert reader.num_rows == 4 and reader.num_samples == 3 and len(reader.states) == len(reader.actions) == 4
    np.testing.assert_array_equal(reader.actions, full.actions[:4])
    _, is_pad = reader.action_chunk(2, 3)
    assert is_pad.tolist() == [False, True, True]
    np.testing.assert_array_equal(reader._image_ends["binocular"], full._image_ends["binocular"][:4])


def test_manifest_relative_root_is_relative_to_the_manifest(tmp_path, monkeypatch):
    import json

    from sharpa_policy_protocol.dataset import DatasetManifest

    data = tmp_path / "dataset"
    data.mkdir()
    payload = dict(version=1, root=".", instruction="pick", train=["a"], val=[], instructions={})
    (data / "manifest.json").write_text(json.dumps(payload))
    monkeypatch.chdir(tmp_path)
    assert DatasetManifest.load(data / "manifest.json").root == data
    assert DatasetManifest.load("dataset/manifest.json").root == data
    assert DatasetManifest.load(data / "manifest.json", root="/elsewhere").root == Path("/elsewhere")
    payload["root"] = str(tmp_path / "absolute")
    (data / "manifest.json").write_text(json.dumps(payload))
    assert DatasetManifest.load(data / "manifest.json").root == tmp_path / "absolute"


def test_tactile_force_round_trips_frames():
    from sharpa_policy_protocol.spec import MOBILE_TACTILE

    rng = np.random.default_rng(1)
    assert MOBILE_TACTILE.tactile_keys[0] == "left_thumb" and MOBILE_TACTILE.tactile_keys[-1] == "right_little"
    vector = rng.standard_normal(60).astype(np.float32)
    sensors = MOBILE_TACTILE.split_tactile(vector, D01)
    np.testing.assert_array_equal(MOBILE_TACTILE.concat_tactile(sensors, D01), vector)
    frame = _random_obs_frame(0, rng)
    frame["tactile"] = sensors
    validate_obs_frame(frame, MOBILE_TACTILE, D01)
    wire = codec.unpack(codec.pack(codec.obs_frame_to_wire(frame)))
    restored = codec.obs_frame_from_wire(wire)["tactile"]
    np.testing.assert_array_equal(MOBILE_TACTILE.concat_tactile(restored, D01), vector)
    del frame["tactile"]
    with pytest.raises(AssertionError, match="tactile"):
        validate_obs_frame(frame, MOBILE_TACTILE, D01)


def test_tactile_deform3_round_trips_losslessly_alongside_jpeg_cameras():
    from sharpa_policy_protocol.spec import MOBILE_TACTILE

    rng = np.random.default_rng(2)
    frame = _random_obs_frame(0, rng)
    maps = {key: rng.integers(0, 256, (60, 60, 3), dtype=np.uint8) for key in MOBILE_TACTILE.tactile_keys}
    frame["tactile_deform3"] = maps
    wire = codec.unpack(codec.pack(codec.obs_frame_to_wire(frame)))
    restored = codec.obs_frame_from_wire(wire)
    validate_obs_frame(restored, MOBILE_TACTILE, D01, ("deform3",))
    for key, image in maps.items():
        np.testing.assert_array_equal(restored["tactile_deform3"][key], image)

    thumb = maps["left_thumb"]
    for invalid in (thumb[..., 0], thumb.astype(np.float32)):
        restored["tactile_deform3"]["left_thumb"] = invalid
        with pytest.raises(AssertionError, match="tactile_deform3"):
            validate_obs_frame(restored, MOBILE_TACTILE, D01, ("deform3",))
    del restored["tactile_deform3"]["left_thumb"]
    with pytest.raises(AssertionError, match="tactile_deform3"):
        validate_obs_frame(restored, MOBILE_TACTILE, D01, ("deform3",))


def test_frames_carry_the_declared_tactile_inputs():
    from sharpa_policy_protocol.spec import MOBILE, MOBILE_TACTILE

    rng = np.random.default_rng(3)
    frame = _random_obs_frame(0, rng)
    frame["tactile_image"] = {key: np.zeros((60, 60), np.uint8) for key in MOBILE_TACTILE.tactile_keys}
    validate_obs_frame(frame, MOBILE_TACTILE, D01, ("gray",))
    with pytest.raises(AssertionError, match="ObsFrame lacks tactile"):
        validate_obs_frame(frame, MOBILE_TACTILE, D01, ("force", "gray"))
    with pytest.raises(AssertionError, match="Unknown tactile inputs"):
        validate_obs_frame(frame, MOBILE_TACTILE, D01, ("depth",))
    with pytest.raises(AssertionError, match="at least one tactile input"):
        validate_obs_frame(frame, MOBILE_TACTILE, D01, ())
    # Tracks without tactile sensors ignore the declared inputs.
    del frame["tactile_image"]
    validate_obs_frame(frame, MOBILE, D01, ("gray",))


def test_handshake_reports_tactile_inputs_on_tactile_tracks():
    from sharpa_policy_protocol.model import PolicyModel
    from sharpa_policy_protocol.spec import interface_for_track

    class GrayModel(PolicyModel):
        name = "gray"
        supported_tracks = ("mobile", "mobile_tactile")
        tactile_inputs = ("gray",)
        action_horizon = 1

        def reset(self, env_ids):
            pass

        def update_obs(self, frames):
            pass

        def get_action(self, env_ids):
            return []

    request = dict(schema_version=SCHEMA_VERSION, embodiment="sharpa_d01", num_envs=1, control_hz=D01.control_hz)
    assert GrayModel().hello({**request, "track": "mobile_tactile"})["tactile_inputs"] == ["gray"]
    assert GrayModel().hello({**request, "track": "mobile"})["tactile_inputs"] == []
    GrayModel.tactile_inputs = ()
    with pytest.raises(AssertionError, match="declares no tactile input"):
        GrayModel().hello({**request, "track": "mobile_tactile"})
    with pytest.raises(AssertionError, match="not implemented"):
        interface_for_track("tactile")


def test_episode_reader_reads_tactile(tmp_path):
    import h5py

    from sharpa_policy_protocol.dataset import EpisodeReader
    from sharpa_policy_protocol.spec import MOBILE_TACTILE as TACTILE

    path = _write_session(tmp_path / "session") / "recording.hdf5"
    reader = EpisodeReader(path, interface=TACTILE)
    assert reader.tactile.shape == (NUM_ROWS, 60)
    with h5py.File(path) as file:
        expected = np.concatenate(
            [file["observation/tactile/right/index/force"][:], file["observation/tactile/right/index/torque"][:]], 1
        )
    index = TACTILE.tactile_keys.index("right_index") * 6
    np.testing.assert_array_equal(reader.tactile[:, index : index + 6], expected)
    validate_obs_frame(reader.obs_frame(4, "pick"), TACTILE, D01)
    reader.close()
    assert EpisodeReader(path).tactile is None


def test_nested_appearance_variants_share_the_recording_split(tmp_path):
    import h5py
    import json

    from sharpa_policy_protocol.dataset import make_manifest

    for segment in ("a", "b"):
        for variant in ("recorded", "random-42"):
            path = tmp_path / "grimo/T04" / segment / variant
            path.mkdir(parents=True)
            (path / "meta.json").write_text(json.dumps({"recording_id": segment, "finalized": True}))
            with h5py.File(path / "recording.hdf5", "w") as episode:
                episode.attrs["complete"] = 1
    manifest = make_manifest(tmp_path, "Return books", 0.5, 42)
    assert len(manifest.train) == len(manifest.val) == 2
    assert len({Path(session).parent for session in manifest.train}) == 1
    assert Path(manifest.train[0]).parent != Path(manifest.val[0]).parent


def test_episode_reader_reads_recorded_tactile_maps(tmp_path):
    import h5py

    from sharpa_policy_protocol.dataset import EpisodeReader
    from sharpa_policy_protocol.spec import MOBILE_TACTILE as TACTILE

    num_sensors = len(D01.tactile)
    path = tmp_path / "recording.hdf5"
    with h5py.File(path, "w") as file:
        group = file.create_group("simulation/trajectory/demo_0")
        # Each map is filled with 10 * physics sample + sensor index, so its position in the file is recoverable.
        initial = np.stack([np.full((60, 60), sensor, np.uint8) for sensor in range(num_sensors)])[None]
        rows = np.stack([
            np.stack([np.full((60, 60), 10 * (row + 1) + sensor, np.uint8) for sensor in range(num_sensors)])
            for row in range(3)
        ])
        group["initial_physics/tactile/image"] = initial
        group["physics/tactile/image"] = rows
        group["initial_physics/tactile/deform3"] = np.repeat(initial[..., None], 3, axis=-1)
        group["physics/tactile/deform3"] = np.repeat(rows[..., None], 3, axis=-1)
    reader = EpisodeReader.__new__(EpisodeReader)
    reader.path, reader.embodiment, reader.interface, reader._file = path, D01, TACTILE, None
    sensor_index = {sensor.key: index for index, sensor in enumerate(D01.tactile)}

    gray = reader.tactile_maps("gray", 0)
    assert list(gray) == list(TACTILE.tactile_keys)
    for key, image in gray.items():
        assert image.shape == (60, 60) and image.dtype == np.uint8 and image[0, 0] == sensor_index[key]
    # Row r pairs with the physics sample taken after action r - 1, like the joint state.
    deform3 = reader.tactile_maps("deform3", 2)
    for key, image in deform3.items():
        assert image.shape == (60, 60, 3) and image[0, 0, 0] == 20 + sensor_index[key]
    reader.close()


def _write_mobile_recording(path: Path, cameras: list[dict], num_rows: int = 3) -> None:
    """Write a small complete recording with random joints and touch, a dark left and a bright right head image."""
    import h5py
    import json

    from sharpa_policy_protocol.dataset import _PART_PATHS
    from sharpa_policy_protocol.spec import MOBILE

    rng = np.random.default_rng(0)
    state_parts = {}
    with h5py.File(path, "w") as file:
        for key in MOBILE.part_keys:
            group, dataset = _PART_PATHS[key]
            if group is not None:
                state_parts[group] = {"joint_names": list(D01.part(key).joint_names)}
            for kind in ("state", "action"):
                file[f"{kind}/{dataset}"] = rng.standard_normal((num_rows, D01.part(key).dim)).astype(np.float32)
                file[f"validity/{kind}/{dataset}"] = np.ones(num_rows, bool)
        for sensor in D01.tactile:
            for quantity in ("force", "torque"):
                values = rng.standard_normal((num_rows, 3)).astype(np.float32)
                file[f"observation/tactile/{sensor.key.replace('_', '/')}/{quantity}"] = values
        eyes = np.concatenate([np.full((480, 640, 3), 50, np.uint8), np.full((480, 640, 3), 200, np.uint8)])
        wrist = np.full((480, 480, 3), 100, np.uint8)
        for stream, image in (("binocular", eyes), ("wrist_left", wrist), ("wrist_right", wrist)):
            jpeg = np.frombuffer(codec.encode_jpeg(image), np.uint8)
            camera_group = file.create_group(f"observation/cameras/{stream}")
            camera_group["data"] = np.tile(jpeg, num_rows)
            camera_group["len"] = np.arange(1, num_rows + 1) * len(jpeg)
        file["observation/cameras/binocular"].attrs["stereo_layout"] = "top-bottom"
        file.attrs["complete"] = 1
        file.attrs["metadata_json"] = json.dumps(
            {"format": "sharpa-sim-episode", "state_parts": state_parts, "cameras": cameras}
        )


def _write_session(directory: Path) -> Path:
    """Write a complete session of ``NUM_ROWS`` rows in the layout of the public dataset and return its directory."""
    import json

    directory.mkdir()
    (directory / "meta.json").write_text(json.dumps({"recording_id": directory.name, "finalized": True}))
    _write_mobile_recording(directory / "recording.hdf5", cameras=[], num_rows=NUM_ROWS)
    return directory


def test_episode_reader_reads_the_stereo_pair(tmp_path):
    from types import SimpleNamespace

    from sharpa_d01.camera.cameras import HeadCamera, stereo_calibration
    from sharpa_policy_protocol.dataset import EpisodeReader
    from sharpa_policy_protocol.spec import MOBILE, MOBILE_STEREO

    head = HeadCamera()
    head.config["image_size"] = [640, 480]
    recorded = []
    simulated = []
    for side in ("left", "right"):
        mount = head.config[side]
        _, _, fx, fy, cx, cy = head.scale_intrinsics_to_image_size(side)
        recorded.append({
            "camera_id": f"head_{side}",
            "intrinsics": [fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0],
            "distortion": mount["distortion_coefficients"],
            "distortion_model": "opencv_pinhole",
            "mount_frame": "neck_link_3",
            "t_mount_C_m": mount["translation_m"],
            "q_mount_C_xyzw": mount["quaternion_xyzw"],
        })
        distortion = dict(zip(("k1", "k2", "p1", "p2", "k3"), mount["distortion_coefficients"]))
        simulated.append(
            SimpleNamespace(
                prim_path=f"neck/{side}",
                renderer_cfg=SimpleNamespace(async_rendering=False),
                offset=SimpleNamespace(pos=mount["translation_m"], rot=mount["quaternion_xyzw"], convention="ros"),
                spawn=SimpleNamespace(distortion=SimpleNamespace(fx=fx, fy=fy, cx=cx, cy=cy, **distortion)),
            )
        )
    path = tmp_path / "recording.hdf5"
    _write_mobile_recording(path, recorded)

    reader = EpisodeReader(path, interface=MOBILE_STEREO)
    frame = reader.obs_frame(1, "pick")
    reader.close()
    validate_obs_frame(frame, MOBILE_STEREO, D01)
    assert abs(int(frame["vision"]["cam_head"]["color"].mean()) - 50) <= 2
    assert abs(int(frame["vision"]["cam_head_right"]["color"].mean()) - 200) <= 2
    # The recorded calibration must equal the one that the environment sends.
    for key, value in stereo_calibration(*simulated).items():
        np.testing.assert_allclose(frame["stereo_calibration"][key], value, atol=1e-12, err_msg=key)

    assert "stereo_calibration" not in EpisodeReader(path, interface=MOBILE).obs_frame(1, "pick")
    _write_mobile_recording(path, cameras=[])
    with pytest.raises(AssertionError, match="no calibration of both head cameras"):
        EpisodeReader(path, interface=MOBILE_STEREO)


def test_manifest_save_creates_the_directory(tmp_path):
    from sharpa_policy_protocol.dataset import DatasetManifest

    manifest = DatasetManifest(root=tmp_path, instruction="pick", train=["a"], val=[], instructions={})
    path = tmp_path / "new" / "folder" / "manifest.json"
    manifest.save(path)
    assert DatasetManifest.load(path) == manifest
