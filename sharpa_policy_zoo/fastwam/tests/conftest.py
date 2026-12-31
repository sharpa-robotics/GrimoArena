# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import h5py
import io
import json
import numpy as np

import pytest
from PIL import Image

from sharpa_policy_zoo.fastwam.manifest import make_manifest, scan
from sharpa_policy_zoo.fastwam.recordings import PART_PATHS, STREAMS
from sharpa_policy_zoo.fastwam.spec import CAMERAS, DIM, PARTS


@pytest.fixture
def episode_factory(tmp_path):
    def create(
        recording_id="original-1",
        task="T01",
        variant="recorded",
        *,
        new=True,
        n=36,
        mobile=False,
    ):
        folder = tmp_path / "data" / "2026-11-28" / "grimo" / task / variant / recording_id
        folder.mkdir(parents=True)
        native = {"finalized": True}
        common = {
            "recording_id": recording_id,
            "task_id": task,
            "instruction": f"Perform {task}",
            "success": True,
            "success_type": "direct",
        }
        if new:
            meta = {
                **common,
                "status": "complete",
                "dataset": "recording.hdf5",
                "native_metadata": native,
            }
            path = folder / "recording.hdf5"
        else:
            meta = {**common, **native}
            path = folder / f"{recording_id}.h5"
        (folder / "meta.json").write_text(json.dumps(meta))
        states = (np.arange(n)[:, None] * 0.01 + np.arange(DIM)[None] * 0.003).astype(np.float32)
        actions = (states + 0.05 + np.arange(n)[:, None] * 0.002).astype(np.float32)
        steps = np.zeros((n, 3), np.uint64)
        steps[:, 0] = np.arange(n) + 1
        steps[:, 1] = steps[:, 0] * 33333333
        with h5py.File(path, "w") as f:
            f.attrs["complete"] = 1
            f.attrs["metadata_json"] = json.dumps({
                "format": "sharpa-sim-episode",
                "version": 4,
                "state_parts": {
                    group: {"joint_names": part["joint_names"]} for part, (group, _) in zip(PARTS, PART_PATHS)
                },
            })
            f.create_dataset("steps/time", data=steps)
            offset = 0
            for part, (_, dataset) in zip(PARTS, PART_PATHS):
                end = offset + len(part["joint_names"])
                for kind, values in (("state", states), ("action", actions)):
                    f.create_dataset(f"{kind}/{dataset}", data=values[:, offset:end])
                    f.create_dataset(
                        f"validity/{kind}/{dataset}",
                        data=np.ones((n, end - offset), np.uint8),
                    )
                offset = end
            if mobile:
                rows = np.arange(n, dtype=np.float32)
                base_state = np.column_stack((0.1 + rows * 0.01, -0.2 + rows * 0.002, rows * 0.003))
                base_action = np.column_stack((-0.3 + rows * 0.004, 0.4 - rows * 0.001, -0.1 + rows * 0.002))
                for kind, values in (("state", base_state), ("action", base_action)):
                    f.create_dataset(f"{kind}/chassis/vel", data=values)
                    f.create_dataset(f"validity/{kind}/chassis/vel", data=np.ones((n, 3), np.uint8))
            f.require_group("simulation").attrs["source_step_offset"] = 1
            for c, stream in enumerate(STREAMS):
                camera = CAMERAS[c]
                chunks, ends = [], []
                for row in range(n):
                    image = np.zeros(
                        (camera["height"], camera["width"] * (2 if c == 0 else 1), 3),
                        np.uint8,
                    )
                    image[:, : camera["width"], c] = 100 + row
                    if c == 0:
                        image[:, camera["width"] :, 2] = 200
                    data = io.BytesIO()
                    Image.fromarray(image).save(data, format="JPEG", quality=90)
                    chunks.append(data.getvalue())
                    ends.append(sum(len(x) for x in chunks))
                group = f.require_group(f"observation/cameras/{stream}")
                group.create_dataset("data", data=np.frombuffer(b"".join(chunks), np.uint8))
                group.create_dataset("len", data=ends)
                group.create_dataset("source_step", data=np.arange(n))
                group.create_dataset("sys_time", data=steps[:, 1].astype(np.float64) * 1e-9)
        if mobile:
            states = np.concatenate((states, base_state), axis=-1)
            actions = np.concatenate((actions, base_action), axis=-1)
        return path, states, actions

    return create


@pytest.fixture
def dataset_manifest(episode_factory, tmp_path):
    for original in ("a", "b", "c", "d"):
        episode_factory(original)
    root = tmp_path / "data"
    records, rejected = scan(root)
    assert not rejected
    manifest = make_manifest(root, records, val_fraction=0.25, seed=42)
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    return path


@pytest.fixture
def mobile_dataset_manifest(episode_factory, tmp_path):
    for original in ("a", "b", "c", "d"):
        episode_factory(original, mobile=True)
    root = tmp_path / "data"
    records, rejected = scan(root)
    assert not rejected
    manifest = make_manifest(root, records, val_fraction=0.25, seed=42)
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    return path
