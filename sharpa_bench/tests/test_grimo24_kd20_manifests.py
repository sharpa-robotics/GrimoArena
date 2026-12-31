# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""CPU test of writing the grimo24_kd20 recordings into the joint and per-task training manifests."""

import json

from sharpa_bench import grimo24_kd20_manifests
from sharpa_policy_protocol.dataset import DatasetManifest


def test_manifests_train_on_every_session(tmp_path):
    data_root = tmp_path / "data"
    # The released data keeps the sessions of each task in a folder of their own.
    tasks_in_order = [f"T{index % 24 + 1:02d}" for index in range(72)]
    task_of = {f"{task}_name/session_{index:03d}": task for index, task in enumerate(tasks_in_order)}
    for session, task in task_of.items():
        (data_root / session).mkdir(parents=True)
        (data_root / session / "meta.json").write_text(json.dumps({"task": {"id": task}}))
    DatasetManifest(
        root=data_root,
        instruction="Tidy up the room.",
        train=sorted(task_of),
        val=[],
        instructions={session: f"Do {task}." for session, task in task_of.items()},
        end_rows={session: 100 + index for index, session in enumerate(task_of)},
    ).save(data_root / "manifest.json")

    out = tmp_path / "manifests"
    assert grimo24_kd20_manifests.main(["--data_root", str(data_root), "--out", str(out)]) == 0

    joint = DatasetManifest.load(out / "joint.json")
    assert joint.train == sorted(task_of) and joint.val == []
    tasks = [DatasetManifest.load(out / f"T{index:02d}.json") for index in range(1, 25)]
    assert all(len(task.train) == 3 and task.val == [] for task in tasks)
    assert [task.instruction for task in tasks] == [f"Do T{index:02d}." for index in range(1, 25)]
    assert {session: row for task in tasks for session, row in task.end_rows.items()} == joint.end_rows
