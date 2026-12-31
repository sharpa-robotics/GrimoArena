# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""D01 Platform H5 sessions presented through the sample interface of upstream ``BaseLerobotDataset``.

Upstream ``RobotVideoDataset`` asks its source for state, action and image rows at offsets from a sample index and
then builds the canvas, memory frames and processor outputs itself. This module answers those queries from the
shared ``EpisodeReader`` instead of LeRobot parquet/mp4 files, so the upstream windowing code runs unchanged.

Sample index space: every observation row that has at least one future action (``EpisodeReader.num_samples``),
episode by episode in manifest order. An offset ``o`` from sample ``(episode, row)`` is row ``row + o`` of the
same episode; rows outside ``[0, num_rows)`` are clamped and marked as padding, as LeRobot does at episode
boundaries. Action offset ``k`` is the command at row ``row + 1 + k`` (observation t pairs with t+1 ... t+H) and is
expressed relative to the measured state at ``row`` for arm and hand joints.
"""

from __future__ import annotations

import hashlib
import json
import numpy as np
import os
import torch
import torch.nn.functional as F
from collections import OrderedDict
from pathlib import Path

from sharpa_policy_protocol.dataset import DatasetManifest, EpisodeReader, is_complete_session, session_meta
from sharpa_policy_protocol.spec import CAM_HEAD, CAM_LEFT_WRIST, CAM_RIGHT_WRIST, D01
from sharpa_policy_zoo.internw0_delta.contract import ACTION_MODES, CONTRACT_VERSION, encode_actions, policy_interface

SOURCE_FORMAT = "sharpa-d01-internw0-source"
CAMERAS = (CAM_HEAD, CAM_LEFT_WRIST, CAM_RIGHT_WRIST)
UPSTREAM_CAMERA_KEYS = ("cam_high", "cam_left_wrist", "cam_right_wrist")
"""Camera keys of the upstream RoboDojo config, in canvas order (head, left wrist, right wrist)."""

RAW_IMAGE_SHAPE = (3, 480, 640)
"""Common raw RGB shape handed to the upstream processor. The D01 head is already 480x640; the 480x480 wrists are
resized to it because upstream stacks the three raw views for the frozen VLM. The canvas later resizes each view
to its own tile, so the wrists keep their square aspect there."""

_OPEN_READER_LIMIT = 8


def raw_view_tensor(rgb: np.ndarray) -> torch.Tensor:
    """Convert one HWC uint8 RGB view to the processor's raw ``(3, 480, 640)`` uint8 tensor.

    Used identically for training rows and live observations.
    """
    rgb = np.asarray(rgb)
    assert rgb.ndim == 3 and rgb.shape[-1] == 3 and rgb.dtype == np.uint8, f"Expected HWC uint8 RGB, got {rgb.shape}"
    image = torch.from_numpy(np.array(rgb, copy=True)).permute(2, 0, 1).contiguous()
    if tuple(image.shape) != RAW_IMAGE_SHAPE:
        resized = F.interpolate(
            image[None].float(), size=RAW_IMAGE_SHAPE[1:], mode="bilinear", align_corners=False, antialias=True
        )
        image = resized[0].round().clamp(0, 255).to(torch.uint8)
    return image


def manifest_signature(manifest: DatasetManifest) -> str:
    """Hash of the split, instructions and row cuts of a manifest; any change produces a new cache identity."""
    payload = dict(
        train=manifest.train, val=manifest.val, instruction=manifest.instruction, instructions=manifest.instructions
    )
    if manifest.end_rows:
        payload["end_rows"] = manifest.end_rows
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def checked_session_path(manifest: DatasetManifest, session: str) -> Path:
    """Return a session's H5 after rejecting unsafe names, unfinished sessions, failures and empty instructions."""
    relative = Path(session)
    assert not relative.is_absolute() and ".." not in relative.parts, f"Invalid session: {session}"
    path = manifest.episode_path(session)
    assert path.resolve().is_relative_to(manifest.root.resolve()), f"Invalid session path: {session}"
    assert is_complete_session(path.parent), f"Unfinished D01 session: {session}"
    meta = session_meta(path.parent)
    success = meta.get("success", (meta.get("native_metadata") or {}).get("success"))
    assert success is not False, f"Explicitly failed demonstration: {session}"
    instruction = manifest.instruction_for(session)
    assert isinstance(instruction, str) and instruction.strip(), f"A nonempty instruction is required: {session}"
    return path


def write_source_identity(out_dir: Path, manifest_path: Path, data_root: Path | None, track: str, action_mode: str):
    """Write ``out_dir/meta/{info.json,episodes.jsonl}`` describing the sessions one training run reads.

    Upstream cache fingerprints hash ``meta/info.json`` and episode metadata of each dataset directory, so the VAE
    and VLM caches are bound to this manifest, its row cuts and every H5 file's size and modification time.

    Returns:
        The identity payload written to ``info.json``.
    """
    assert action_mode in ACTION_MODES
    interface = policy_interface(track)
    manifest = DatasetManifest.load(manifest_path, root=data_root)
    sessions = manifest.train + manifest.val
    assert len(set(sessions)) == len(sessions), "Duplicate sessions or overlapping splits"
    records = []
    for split, names in (("train", manifest.train), ("val", manifest.val)):
        for session in names:
            path = checked_session_path(manifest, session)
            reader = manifest.reader(session, interface=interface)
            assert reader.num_samples > 0, f"No observation with a future action in {session}"
            assert np.isfinite(reader.states).all() and np.isfinite(reader.actions).all(), f"Non-finite {session}"
            stat = path.stat()
            records.append(
                dict(
                    session=session,
                    split=split,
                    path=path.relative_to(manifest.root).as_posix(),
                    bytes=int(stat.st_size),
                    mtime_ns=int(stat.st_mtime_ns),
                    num_rows=int(reader.num_rows),
                )
            )
            reader.close()
    info = dict(
        format=SOURCE_FORMAT,
        version=CONTRACT_VERSION,
        track=track,
        action_mode=action_mode,
        fps=D01.control_hz,
        manifest_signature=manifest_signature(manifest),
        num_train=len(manifest.train),
        num_val=len(manifest.val),
    )
    meta = Path(out_dir) / "meta"
    meta.mkdir(parents=True, exist_ok=True)
    manifest.save(meta / "manifest.json")
    if data_root is not None:
        (meta / "data_root.txt").write_text(str(Path(data_root).resolve()) + "\n")
    lines = "".join(json.dumps(record, sort_keys=True) + "\n" for record in records)
    _write_atomic(meta / "episodes.jsonl", lines)
    # Read by upstream tools/text_cache.py to find the prompts to encode; not part of the VAE identity.
    tasks = sorted({manifest.instruction_for(session) for session in sessions})
    _write_atomic(
        meta / "tasks.jsonl", "".join(json.dumps({"task": task}, ensure_ascii=False) + "\n" for task in tasks)
    )
    _write_atomic(meta / "info.json", json.dumps(info, indent=2, sort_keys=True) + "\n")
    return info


def _write_atomic(path: Path, text: str) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def load_source_identity(source_dir: Path) -> tuple[dict, DatasetManifest, list[dict]]:
    """Read an identity directory and verify its manifest and H5 inventory are unchanged."""
    meta = Path(source_dir) / "meta"
    info = json.loads((meta / "info.json").read_text())
    assert info["format"] == SOURCE_FORMAT and info["version"] == CONTRACT_VERSION, f"Not a D01 source: {source_dir}"
    root_file = meta / "data_root.txt"
    root = root_file.read_text().strip() if root_file.is_file() else None
    manifest = DatasetManifest.load(meta / "manifest.json", root=root)
    assert manifest_signature(manifest) == info["manifest_signature"], "Manifest differs from its source identity"
    records = [json.loads(line) for line in (meta / "episodes.jsonl").read_text().splitlines() if line.strip()]
    assert [r["session"] for r in records] == manifest.train + manifest.val, "Episode inventory differs from manifest"
    for record in records:
        stat = manifest.episode_path(record["session"]).stat()
        assert (stat.st_size, stat.st_mtime_ns) == (
            record["bytes"],
            record["mtime_ns"],
        ), f"{record['session']} changed after its source identity was written; prepare again"
    return info, manifest, records


class D01EpisodeSource(torch.utils.data.Dataset):
    """BaseLerobotDataset-compatible view of the train or val sessions listed by a source identity directory."""

    def __init__(
        self,
        dataset_dirs,
        shape_meta,
        action_size: int = 1,
        past_action_size: int = 0,
        obs_size: int = 1,
        past_obs_size: int = 0,
        val_set_proportion: float = 0.0,
        is_training_set: bool = False,
        global_sample_stride: int = 1,
        load_episode_stats: bool = True,
        check_local_files: bool = True,
        episode_selection=None,
        **_,
    ):
        dataset_dirs = [str(path) for path in dataset_dirs]
        assert len(dataset_dirs) == 1, "One D01 source identity directory per dataset"
        assert past_action_size == 0 and past_obs_size == 0, "D01 windows start at the observation row"
        assert int(global_sample_stride) == 1, "Every observation row is a sample"
        assert float(val_set_proportion) == 0.0, "Splits come from the shared manifest"
        assert episode_selection is None, "Sessions come from the shared manifest"
        self.dataset_dirs = dataset_dirs
        self.shape_meta = shape_meta
        self.action_size = int(action_size)
        self.obs_size = int(obs_size)
        self.global_sample_stride = 1
        self.val_set_proportion = 0.0
        self.episode_selection = None
        self.is_training_set = bool(is_training_set)
        self.processor = None
        self.return_images = True
        info, manifest, records = load_source_identity(Path(dataset_dirs[0]))
        self.info = info
        self.track = info["track"]
        self.action_mode = info["action_mode"]
        self.interface = policy_interface(self.track)
        self.fps = float(info["fps"])
        self.manifest = manifest
        split = "train" if self.is_training_set or not manifest.val else "val"
        self.split = split
        """Validation falls back to the training sessions when the manifest holds none, as upstream does with
        ``val_set_proportion=0``; such evaluation losses are diagnostics, not held-out results."""
        self.records = [r for r in records if r["split"] == split]
        assert self.records, f"No {split} sessions"
        self.sessions = [r["session"] for r in self.records]
        self.instructions = [manifest.instruction_for(s) for s in self.sessions]
        state_meta = shape_meta["state"]
        action_meta = shape_meta["action"]
        assert len(state_meta) == 1 and len(action_meta) == 1, "One concatenated D01 state and action key"
        dim = self.interface.dim(D01)
        assert int(state_meta[0]["raw_shape"]) == dim and int(action_meta[0]["raw_shape"]) == dim
        self.state_key = state_meta[0]["key"]
        self.action_key = action_meta[0]["key"]
        assert [m["key"] for m in shape_meta["images"]] == list(UPSTREAM_CAMERA_KEYS), "Head, left, right cameras"
        self.readers: list[EpisodeReader] = []
        starts, ends = [], []
        count = 0
        for record in self.records:
            reader = manifest.reader(record["session"], interface=self.interface)
            assert reader.num_rows == record["num_rows"], f"{record['session']} row count changed"
            self.readers.append(reader)
            starts.append(count)
            count += reader.num_samples
            ends.append(count)
        self.episode_data_index = {"from": torch.tensor(starts), "to": torch.tensor(ends)}
        self._num_samples = count
        self._pid = os.getpid()
        self._open = OrderedDict()

    def __len__(self) -> int:
        return self._num_samples

    def _set_return_images(self, flag: bool) -> None:
        self.return_images = bool(flag)

    def set_processor(self, processor) -> None:
        self.processor = processor
        if self.is_training_set:
            self.processor.train()
        else:
            self.processor.eval()

    def get_dataset_stats(self, preprocessor):
        raise AssertionError("Compute D01 statistics on the training split with internw0_delta.stats")

    def locate(self, idx: int) -> tuple[int, int]:
        """Return ``(episode, row)`` of a sample index."""
        assert 0 <= idx < len(self), f"Index {idx} out of bounds {len(self)}"
        episode = int(torch.searchsorted(self.episode_data_index["to"], torch.tensor(idx), right=True))
        return episode, idx - int(self.episode_data_index["from"][episode])

    def _reader(self, episode: int) -> EpisodeReader:
        if os.getpid() != self._pid:
            for reader in self.readers:
                reader.close()
            self._open.clear()
            self._pid = os.getpid()
        if episode in self._open:
            self._open.move_to_end(episode)
        else:
            self._open[episode] = None
            if len(self._open) > _OPEN_READER_LIMIT:
                previous, _ = self._open.popitem(last=False)
                self.readers[previous].close()
        return self.readers[episode]

    @staticmethod
    def _rows(row: int, offsets, num_rows: int) -> tuple[np.ndarray, torch.Tensor]:
        rows = row + np.asarray(list(offsets), dtype=np.int64)
        is_pad = (rows < 0) | (rows >= num_rows)
        return np.clip(rows, 0, num_rows - 1), torch.from_numpy(is_pad)

    def raw_image(self, episode: int, camera: str, row: int) -> torch.Tensor:
        """Decode one view as uint8 ``(3, 480, 640)``; wrists are bilinearly resized from 480x480."""
        return raw_view_tensor(self._reader(episode).image(camera, int(row)))

    def get_item_with_offset_factory(
        self, idx: int, *, offsets_factory, processor_method: str = "preprocess", decode_images: bool = True
    ):
        idx = int(idx)
        image_offsets, state_offsets, action_offsets = offsets_factory(idx)
        assert list(action_offsets) == list(range(self.action_size)), "Actions are the next action_size commands"
        episode, row = self.locate(idx)
        reader = self._reader(episode)
        state_rows, state_is_pad = self._rows(row, state_offsets, reader.num_rows)
        image_rows, image_is_pad = self._rows(row, image_offsets, reader.num_rows)
        targets, action_is_pad = reader.action_chunk(row, self.action_size)
        actions = encode_actions(targets, reader.states[row], self.track, self.action_mode)
        sample = {
            "idx": idx,
            "task": self.instructions[episode],
            "action": {self.action_key: torch.from_numpy(actions)},
            "state": {self.state_key: torch.from_numpy(reader.states[state_rows].astype(np.float32))},
            "images": {},
            "action_is_pad": torch.from_numpy(action_is_pad),
            "state_is_pad": state_is_pad,
            "image_is_pad": image_is_pad,
        }
        if decode_images and self.return_images:
            decoded = {}
            for camera, key in zip(CAMERAS, UPSTREAM_CAMERA_KEYS):
                frames = []
                for source_row in image_rows.tolist():
                    if (camera, source_row) not in decoded:
                        decoded[camera, source_row] = self.raw_image(episode, camera, source_row)
                    frames.append(decoded[camera, source_row])
                sample["images"][key] = torch.stack(frames)
        if self.processor is not None:
            sample = getattr(self.processor, processor_method)(sample)
        return sample

    def __getitem__(self, idx: int):
        offsets = (list(range(self.obs_size)), list(range(self.obs_size)), list(range(self.action_size)))
        return self.get_item_with_offset_factory(idx, offsets_factory=lambda _: offsets)

    def close(self) -> None:
        for reader in self.readers:
            reader.close()
        self._open.clear()
