# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Read recorded Platform H5 episodes (``sharpa-sim-episode``) as benchmark frames, and manage dataset splits.

Every policy trains from these readers so that training samples use the same keys, joint order and image
layout as the ObsFrames sent during evaluation. A session directory holds ``meta.json`` and either
``<session>.h5`` (Platform sessions) or ``recording.hdf5`` (replay exports); both use the same H5 layout. Row ``i`` of an episode is the state after executing the
action of row ``i``; row 0 is the initial boundary. The training target for the observation at row ``t``
therefore starts with the action at row ``t + 1``.
"""

from __future__ import annotations

import argparse
import h5py
import json
import numpy as np
import os
import random
from dataclasses import dataclass, field
from pathlib import Path

from sharpa_policy_protocol.codec import decode_jpeg
from sharpa_policy_protocol.frames import TACTILE_FRAME_KEYS, make_obs_frame
from sharpa_policy_protocol.spec import (
    BASE,
    CAM_HEAD,
    CAM_HEAD_RIGHT,
    CAM_LEFT_WRIST,
    CAM_RIGHT_WRIST,
    CORE,
    D01,
    LEFT_ARM,
    LEFT_HAND,
    RIGHT_ARM,
    RIGHT_HAND,
    TORSO,
    EmbodimentSpec,
    InterfaceSpec,
)

EPISODE_FORMAT = "sharpa-sim-episode"

# For each platform H5 part: the metadata ``state_parts`` group whose joint order must match, and the H5 dataset path
# below "state/", "action/" and "validity/<kind>/". The base velocity has no joint names to check.
_PART_PATHS = {
    LEFT_ARM: ("left_arm", "left_arm/joint/position"),
    LEFT_HAND: ("left_hand", "left_hand/joint/position"),
    RIGHT_ARM: ("right_arm", "right_arm/joint/position"),
    RIGHT_HAND: ("right_hand", "right_hand/joint/position"),
    TORSO: ("torso", "torso/position"),
    BASE: (None, "chassis/vel"),
}
EPISODE_FILE_NAMES = ("{session}.h5", "recording.hdf5")
"""Episode file names inside a session directory, in lookup order."""
# Recorded TacMaps of each tactile input, stored per physics sample in the embodiment's tactile sensor order.
_TACTILE_MAP_DATASETS = {"deform3": "deform3", "gray": "image"}
_TACTILE_MAP_GROUP = "simulation/trajectory/demo_0"
# H5 stream and eye index (0 = left, 1 = right, None = full monocular image).
_CAMERA_STREAMS = {
    CAM_HEAD: ("binocular", 0),
    CAM_HEAD_RIGHT: ("binocular", 1),
    CAM_LEFT_WRIST: ("wrist_left", None),
    CAM_RIGHT_WRIST: ("wrist_right", None),
}


def binocular_eyes(rgb: np.ndarray, stereo_layout: str | bytes = "top-bottom") -> tuple[np.ndarray, np.ndarray]:
    """Return left and right RGB views, with the left eye on top by default."""
    if isinstance(stereo_layout, bytes):
        stereo_layout = stereo_layout.decode()
    if stereo_layout == "top-bottom":
        axis = 0
    elif stereo_layout == "side-by-side":
        axis = 1
    else:
        raise ValueError(f"Unknown binocular stereo_layout: {stereo_layout!r}")
    left, right = np.split(rgb, 2, axis=axis)
    return left, right


def _rotation_matrix(q_xyzw: list[float]) -> np.ndarray:
    """Return the 3x3 rotation matrix of a quaternion."""
    x, y, z, w = np.asarray(q_xyzw, dtype=np.float64) / np.linalg.norm(q_xyzw)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def recorded_stereo_calibration(cameras: list[dict]) -> dict[str, np.ndarray]:
    """Return an ObsFrame's ``stereo_calibration`` from the camera list in a recording's metadata.

    ``M`` is the link that holds both head cameras, ``L`` the left and ``R`` the right camera. The result holds the
    intrinsics and distortion of both and the transform ``T_R_L`` in metres.
    """
    by_id = {camera["camera_id"]: camera for camera in cameras}
    assert {"head_left", "head_right"} <= set(by_id), "The recording has no calibration of both head cameras"
    left, right = by_id["head_left"], by_id["head_right"]
    assert left["mount_frame"] == right["mount_frame"], "The head cameras must share one mount link"
    calibration = {}
    for side, camera in (("left", left), ("right", right)):
        assert camera["distortion_model"] == "opencv_pinhole", f"Unexpected lens {camera['distortion_model']!r}"
        calibration[f"K_{side}"] = np.array(camera["intrinsics"], dtype=np.float64).reshape(3, 3)
        calibration[f"D_{side}"] = np.array(camera["distortion"], dtype=np.float64)
    R_R_M = _rotation_matrix(right["q_mount_C_xyzw"]).T
    calibration["R_right_left"] = R_R_M @ _rotation_matrix(left["q_mount_C_xyzw"])
    calibration["t_right_left_m"] = R_R_M @ np.subtract(left["t_mount_C_m"], right["t_mount_C_m"])
    return calibration


class EpisodeReader:
    """Random access to one recorded episode's joint states, joint targets and camera images.

    Joint arrays are loaded on construction; images are decoded on demand. The open H5 handle is not
    pickled, so readers can be shared with DataLoader worker processes.
    """

    def __init__(
        self,
        path: str | Path,
        embodiment: EmbodimentSpec = D01,
        interface: InterfaceSpec = CORE,
        end_row: int | None = None,
    ):
        """Load one episode.

        Args:
            path: Episode H5 file.
            embodiment: Robot layout of the recording.
            interface: Track whose joint parts, tactile sensors and cameras are read.
            end_row: Keep only rows ``[0, end_row)``, for example to leave out the Stop → Home tail; None keeps all.
        """
        self.path = Path(path)
        self.embodiment = embodiment
        self.interface = interface
        self._file: h5py.File | None = None
        with h5py.File(self.path, "r") as file:
            assert int(file.attrs.get("complete", 0)) == 1, f"{self.path} is not a complete recording"
            metadata = json.loads(file.attrs["metadata_json"])
            assert metadata["format"] == EPISODE_FORMAT, f"{self.path} has format {metadata['format']!r}"
            if "simulation/manifest_json" in file:
                model = json.loads(file["simulation/manifest_json"][()]).get("robot_model")
                assert model is None or model == embodiment.name, f"{self.path} records {model}, not {embodiment.name}"
            states = {}
            actions = {}
            for key in interface.part_keys:
                group, dataset = _PART_PATHS[key]
                if group is not None:
                    joint_names = tuple(metadata["state_parts"][group]["joint_names"])
                    assert joint_names == embodiment.part(key).joint_names, f"{self.path} {group} joint order differs"
                for kind, target in (("state", states), ("action", actions)):
                    valid = file[f"validity/{kind}/{dataset}"][:]
                    assert valid.all(), f"{self.path} has missing {kind} values in {dataset}"
                    target[key] = file[f"{kind}/{dataset}"][:]
            self.states = interface.concat(states, embodiment)
            self.actions = interface.concat(actions, embodiment)
            self.num_rows = len(self.states)
            assert len(self.actions) == self.num_rows, f"{self.path} state and action rows differ"
            # Tactile rows are aligned with the joint state rows.
            sensors = {}
            for key in interface.tactile_keys:
                side, finger = key.split("_", 1)
                group = file[f"observation/tactile/{side}/{finger}"]
                sensors[key] = np.concatenate([group["force"][:], group["torque"][:]], axis=-1)
                assert len(sensors[key]) == self.num_rows, f"{self.path} tactile {key} rows differ"
                assert np.isfinite(sensors[key]).all(), f"{self.path} tactile {key} has non-finite values"
            self.tactile = interface.concat_tactile(sensors, embodiment) if sensors else None
            """Fingertip force/torque per row, ``(num_rows, tactile_dim)``; None when the track has no tactile input."""
            self._camera_group = "observation/cameras" if "observation/cameras" in file else "observe"
            self.stereo_calibration = None
            """Calibration of the head camera pair that the ObsFrames carry; None on the tracks without the right eye."""
            if CAM_HEAD_RIGHT in interface.camera_keys:
                self.stereo_calibration = recorded_stereo_calibration(metadata.get("cameras", []))
            self._image_ends = {}
            for key in interface.camera_keys:
                stream, _ = _CAMERA_STREAMS[key]
                ends = file[f"{self._camera_group}/{stream}/len"][:]
                assert len(ends) == self.num_rows, f"{self.path} {stream} is not sampled on every control step"
                self._image_ends[stream] = ends.astype(np.int64)
        if end_row is not None:
            assert 2 <= end_row <= self.num_rows, f"{self.path} end_row {end_row} outside [2, {self.num_rows}]"
            self.num_rows = end_row
            self.states = self.states[:end_row]
            self.actions = self.actions[:end_row]
            if self.tactile is not None:
                self.tactile = self.tactile[:end_row]
            self._image_ends = {stream: ends[:end_row] for stream, ends in self._image_ends.items()}

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_file"] = None
        return state

    def __len__(self) -> int:
        return self.num_rows

    @property
    def num_samples(self) -> int:
        """Number of rows that have at least one future action."""
        return self.num_rows - 1

    def action_chunk(self, row: int, horizon: int) -> tuple[np.ndarray, np.ndarray]:
        """Return the ``horizon`` joint targets that follow ``row`` and their padding mask.

        Steps past the end of the episode repeat the last target and are marked as padding.

        Args:
            row: Observation row, in ``[0, num_samples)``.
            horizon: Number of future actions.

        Returns:
            ``(actions, is_pad)`` with shapes ``(horizon, dim)`` and ``(horizon,)``.
        """
        assert 0 <= row < self.num_samples, f"Row {row} has no future action"
        indices = np.arange(row + 1, row + 1 + horizon)
        is_pad = indices >= self.num_rows
        return self.actions[np.minimum(indices, self.num_rows - 1)], is_pad

    def image(self, camera_key: str, row: int) -> np.ndarray:
        """Decode the RGB image of ``camera_key`` captured at ``row``."""
        if self._file is None:
            self._file = h5py.File(self.path, "r")
        stream, half = _CAMERA_STREAMS[camera_key]
        ends = self._image_ends[stream]
        start = 0 if row == 0 else int(ends[row - 1])
        group = self._file[f"{self._camera_group}/{stream}"]
        data = group["data"][start : int(ends[row])]
        rgb = decode_jpeg(data.tobytes())
        if half is not None:
            # Legacy H5 recordings used horizontal packing before the writer stored a layout attribute.
            rgb = binocular_eyes(rgb, group.attrs.get("stereo_layout", "side-by-side"))[half]
        camera = self.embodiment.camera(camera_key)
        assert rgb.shape == (camera.height, camera.width, 3), f"{camera_key} decoded to {rgb.shape}"
        return rgb

    def tactile_maps(self, tactile_input: str, row: int) -> dict[str, np.ndarray]:
        """Return the recorded TacMap of each of the track's tactile sensors at ``row``.

        Args:
            tactile_input: ``deform3`` (60x60x3 uint8) or ``gray`` (60x60 uint8).
            row: Recording row; row 0 is the initial physics sample, like the joint state.
        """
        if self._file is None:
            self._file = h5py.File(self.path, "r")
        group = self._file[_TACTILE_MAP_GROUP]
        dataset = _TACTILE_MAP_DATASETS[tactile_input]
        if row == 0:
            maps = group[f"initial_physics/tactile/{dataset}"][0]
        else:
            maps = group[f"physics/tactile/{dataset}"][row - 1]
        sensor_keys = [sensor.key for sensor in self.embodiment.tactile]
        assert len(maps) == len(
            sensor_keys
        ), f"{self.path} has {len(maps)} {dataset} maps for {len(sensor_keys)} sensors"
        return {key: np.ascontiguousarray(maps[sensor_keys.index(key)]) for key in self.interface.tactile_keys}

    def obs_frame(
        self, row: int, instruction: str, env_idx: int = 0, tactile_inputs: tuple[str, ...] = ("force",)
    ) -> dict:
        """Return the ObsFrame the environment would have sent at ``row``.

        On tactile tracks the frame carries the force/torque readings plus the recorded TacMaps of the other inputs
        in ``tactile_inputs``, the policy's declared inputs. On stereo tracks it carries the recorded calibration of the
        head cameras.
        """
        images = {key: self.image(key, row) for key in self.interface.camera_keys}
        state = self.interface.split(self.states[row], self.embodiment)
        tactile = None if self.tactile is None else self.interface.split_tactile(self.tactile[row], self.embodiment)
        maps = {}
        if self.interface.tactile_keys:
            for name in tactile_inputs:
                if name != "force":
                    maps[TACTILE_FRAME_KEYS[name]] = self.tactile_maps(name, row)
        frame = make_obs_frame(env_idx, instruction, images, state, tactile, **maps)
        if self.stereo_calibration is not None:
            frame["stereo_calibration"] = self.stereo_calibration
        return frame

    def close(self) -> None:
        """Close the H5 handle that ``image`` keeps open; the next ``image`` call reopens it."""
        if self._file is not None:
            self._file.close()
            self._file = None


def episode_file(session_dir: Path) -> Path:
    """Return the episode H5 of a session directory; the first existing name in ``EPISODE_FILE_NAMES``.

    When none exists, the returned path is the name used in the public dataset.
    """
    for name in EPISODE_FILE_NAMES:
        path = session_dir / name.format(session=session_dir.name)
        if path.is_file():
            return path
    return session_dir / EPISODE_FILE_NAMES[-1]


def session_meta(session_dir: Path) -> dict:
    """Return a session's meta.json, or an empty dict when it is missing."""
    meta_path = session_dir / "meta.json"
    return json.loads(meta_path.read_text()) if meta_path.is_file() else {}


def is_complete_session(session_dir: Path) -> bool:
    """Whether a session directory holds a finalized meta.json and a complete H5 recording.

    Platform sessions mark ``finalized`` at the top level; replay exports mark it under ``native_metadata``
    and also require ``status == "complete"``.
    """
    meta = session_meta(session_dir)
    h5_path = episode_file(session_dir)
    if not meta or not h5_path.is_file():
        return False
    finalized = meta.get("finalized", (meta.get("native_metadata") or {}).get("finalized", False))
    if not finalized or meta.get("status", "complete") != "complete":
        return False
    with h5py.File(h5_path, "r") as file:
        return int(file.attrs.get("complete", 0)) == 1


def session_task(session_dir: Path) -> str | None:
    """Return the task id recorded in a session's meta.json, such as ``"T01"``, or None."""
    return (session_meta(session_dir).get("task") or {}).get("id")


@dataclass
class DatasetManifest:
    """Sessions and instruction of one training dataset, split once and shared by every policy."""

    root: Path
    """Directory that holds one subdirectory per session."""

    instruction: str
    """Language instruction used for every session without its own entry in ``instructions``."""

    train: list[str]
    val: list[str]
    instructions: dict[str, str]
    """Per-session instruction overrides keyed by session name."""

    end_rows: dict[str, int] = field(default_factory=dict)
    """Rows kept per session, ``[0, end_row)``, such as up to the operator's Stop; other sessions keep every row."""

    def episode_path(self, session: str) -> Path:
        return episode_file(self.root / session)

    def instruction_for(self, session: str) -> str:
        return self.instructions.get(session, self.instruction)

    def reader(self, session: str, interface: InterfaceSpec = CORE, embodiment: EmbodimentSpec = D01) -> EpisodeReader:
        """Return the episode reader of ``session``, cut at its entry in ``end_rows``."""
        return EpisodeReader(
            self.episode_path(session), embodiment=embodiment, interface=interface, end_row=self.end_rows.get(session)
        )

    def save(self, path: str | Path) -> None:
        """Write the manifest as JSON and create its directory if needed."""
        payload = {
            "version": 1,
            "root": str(self.root),
            "instruction": self.instruction,
            "instructions": self.instructions,
            "train": self.train,
            "val": self.val,
        }
        if self.end_rows:
            payload["end_rows"] = self.end_rows
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")

    @classmethod
    def load(cls, path: str | Path, root: str | Path | None = None) -> DatasetManifest:
        """Load a manifest; ``root`` relocates the session directories, for example on a training node.

        A relative ``root`` in the file, such as ``"."`` in a released dataset, is relative to the manifest's directory.
        """
        payload = json.loads(Path(path).read_text())
        assert payload["version"] == 1, f"Unsupported manifest version {payload['version']}"
        return cls(
            root=Path(root if root is not None else os.path.abspath(Path(path).parent / payload["root"])),
            instruction=payload["instruction"],
            train=list(payload["train"]),
            val=list(payload["val"]),
            instructions=dict(payload.get("instructions", {})),
            end_rows={session: int(row) for session, row in payload.get("end_rows", {}).items()},
        )


def make_manifest(
    root: Path,
    instruction: str,
    val_fraction: float,
    seed: int,
    tasks: tuple[str, ...] = (),
    task_instructions: dict[str, str] | None = None,
) -> DatasetManifest:
    """Split every complete session under ``root`` into train and val by session, deterministically.

    Args:
        root: Directory holding one subdirectory per session.
        instruction: Language instruction shared by the sessions.
        val_fraction: Fraction of sessions held out for validation.
        seed: Seed of the session shuffle.
        tasks: Task ids from meta.json to keep, such as ``("T01", "T02")``; empty keeps every task.
        task_instructions: Instruction per task id; sessions of these tasks get it as their own instruction.
    """
    recordings = {}
    instructions = {}
    for directory, children, files in os.walk(root):
        children[:] = sorted(name for name in children if not name.startswith("."))
        if "meta.json" not in files:
            continue
        path = Path(directory)
        if not is_complete_session(path):
            continue
        children.clear()
        meta = session_meta(path)
        task = (meta.get("task") or {}).get("id")
        if tasks and task not in tasks:
            continue
        session = path.relative_to(root).as_posix()
        # Appearance variants from the same trajectory must stay in the same split.
        identity = meta.get("recording_id") or session
        recordings.setdefault(identity, []).append(session)
        if task_instructions and task in task_instructions:
            instructions[session] = task_instructions[task]
    assert recordings, f"No complete sessions under {root}" + (f" for tasks {tasks}" if tasks else "")
    shuffled = list(recordings)
    random.Random(seed).shuffle(shuffled)
    num_val = round(len(shuffled) * val_fraction)
    return DatasetManifest(
        root=root,
        instruction=instruction,
        train=sorted(session for key in shuffled[num_val:] for session in recordings[key]),
        val=sorted(session for key in shuffled[:num_val] for session in recordings[key]),
        instructions=instructions,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Write a train/val manifest for recorded D01 sessions.")
    parser.add_argument("--root", type=Path, required=True, help="Directory holding one subdirectory per session")
    parser.add_argument("--instruction", required=True, help="Language instruction shared by the sessions")
    parser.add_argument("--val_fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--task", action="append", default=[], help="Keep only this meta.json task id; repeatable")
    parser.add_argument(
        "--task_instruction", action="append", default=[], help="TASK=instruction for that task's sessions; repeatable"
    )
    parser.add_argument(
        "--scene_dir",
        type=Path,
        default=None,
        help="Task scene JSONs (e.g. projects/grimo/scenes); each task.instruction applies to that task's sessions",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    task_instructions = {}
    if args.scene_dir is not None:
        for path in sorted(args.scene_dir.glob("*.json")):
            task = json.loads(path.read_text()).get("task") or {}
            if task.get("id") and task.get("instruction"):
                task_instructions[task["id"]] = task["instruction"]
    # Instructions given on the command line take precedence over the scene files.
    task_instructions.update(item.split("=", 1) for item in args.task_instruction)
    manifest = make_manifest(
        args.root.resolve(), args.instruction, args.val_fraction, args.seed, tuple(args.task), task_instructions
    )
    manifest.save(args.out)
    print(f"{len(manifest.train)} train and {len(manifest.val)} val sessions written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
