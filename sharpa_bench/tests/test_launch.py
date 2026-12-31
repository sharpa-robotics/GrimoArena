# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import pytest

from sharpa_bench import launch


def test_smoke_manifest_keeps_first_sessions_and_their_entries(tmp_path: Path):
    manifest = tmp_path / "full.json"
    manifest.write_text(
        json.dumps({
            "version": 1,
            "root": "sharpa_d01/data/sessions",
            "instruction": "pick",
            "instructions": {"a": "pick a", "c": "pick c", "v1": "pick v1"},
            "train": ["a", "b", "c"],
            "val": ["v1", "v2"],
            "end_rows": {"b": 10, "c": 20, "v2": 5},
        })
    )
    smoke = json.loads(launch.smoke_manifest(manifest, 2, tmp_path / "smoke.json").read_text())
    assert smoke["train"] == ["a", "b"]
    assert smoke["val"] == ["v1"]
    assert smoke["instructions"] == {"a": "pick a", "v1": "pick v1"}
    assert smoke["end_rows"] == {"b": 10}
    assert smoke["root"] == "sharpa_d01/data/sessions"


def test_smoke_manifest_without_validation_borrows_the_next_training_session(tmp_path: Path):
    manifest = tmp_path / "full.json"
    payload = {"root": "/r", "instruction": "x", "instructions": {}, "train": ["a", "b", "c"], "val": []}
    manifest.write_text(json.dumps(payload))
    smoke = json.loads(launch.smoke_manifest(manifest, 2, tmp_path / "smoke.json").read_text())
    assert smoke["train"] == ["a", "b"] and smoke["val"] == ["c"]


def test_smoke_manifest_without_validation_uses_a_training_session_when_none_is_left(tmp_path: Path):
    manifest = tmp_path / "full.json"
    manifest.write_text(json.dumps({"root": "/r", "instruction": "x", "instructions": {}, "train": ["a"], "val": []}))
    smoke = json.loads(launch.smoke_manifest(manifest, 2, tmp_path / "smoke.json").read_text())
    assert smoke["train"] == ["a"] and smoke["val"] == ["a"]


def test_every_smoke_setting_formats_with_the_smoke_placeholders():
    placeholders = dict(python="python", out="/run/train", run_dir="/run", track="core", port=8000)
    for policy, entry in launch.load_registry().items():
        settings = entry.get("smoke")
        if not settings:
            continue
        assert "train" in entry, f"{policy} has smoke settings but no train command"
        assert settings.get("gpus", 1) >= 1
        serve = settings.get("serve", entry.get("serve"))
        if serve and "<" not in serve:
            command = serve.format(**placeholders)
            assert "8000" in command, f"{policy}: smoke serve command does not use {{port}}"


def test_lock_mirrors_reads_url_prefix_pairs(monkeypatch):
    monkeypatch.delenv("SHARPA_BENCH_LOCK_MIRRORS", raising=False)
    assert launch.lock_mirrors() == []
    monkeypatch.setenv("SHARPA_BENCH_LOCK_MIRRORS", "https://a/p/=http://m/p/ https://b/=http://m/b/")
    assert launch.lock_mirrors() == [("https://a/p/", "http://m/p/"), ("https://b/", "http://m/b/")]
    monkeypatch.setenv("SHARPA_BENCH_LOCK_MIRRORS", "1")
    with pytest.raises(AssertionError):
        launch.lock_mirrors()


def test_manifest_argument_is_an_existing_file(tmp_path: Path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}")
    assert launch.manifest_path(str(manifest)) == manifest
    with pytest.raises(AssertionError, match="not found"):
        launch.manifest_path("grimo24_kd20_20261207")


def test_registry_names_and_tracks_match_the_policies():
    from sharpa_policy_zoo.replay.model import ReplayPolicyModel

    registry = launch.load_registry()
    assert tuple(registry["replay"]["tracks"]) == ReplayPolicyModel.supported_tracks
    assert "phoenix" in registry


def test_a_run_stores_absolute_paths_for_relative_arguments(tmp_path: Path, monkeypatch):
    (tmp_path / "data").mkdir()
    (tmp_path / "weights").mkdir()
    (tmp_path / "data/manifest.json").write_text(json.dumps({"root": ".", "train": ["a"], "val": []}))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(launch, "ROOT", tmp_path / "bench")
    monkeypatch.setattr(launch, "checked_env", lambda env, directory: directory)
    monkeypatch.setattr(launch, "env_dir", lambda env: tmp_path / "env")
    monkeypatch.setattr(launch, "snapshot_source", lambda run_dir: {})
    monkeypatch.setattr(launch, "node", lambda run_dir: 0)
    for data_root in ([], ["--data_root", "data"]):
        arguments = ["train", "pi0", "--track", "mobile", "--manifest", "data/manifest.json", "--pretrained", "weights"]
        with pytest.raises(SystemExit) as result:
            launch.main([*arguments, *data_root, "--name", f"run{len(data_root)}"])
        assert result.value.code == 0
        [run_dir] = (tmp_path / "bench/runs/pi0").glob(f"*_run{len(data_root)}")
        run = json.loads((run_dir / "run.json").read_text())
        assert run["data_root"] == str(tmp_path / "data") and run["pretrained"] == str(tmp_path / "weights")
        assert json.loads((run_dir / "manifest.json").read_text())["root"] == str(tmp_path / "data")
