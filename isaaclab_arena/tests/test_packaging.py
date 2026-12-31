# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for the editable-install packaging of the Arena packages.

These tests need no simulator and no third-party runtime dependencies; they
validate that an installed ``isaaclab_arena`` exposes every package root and
that modules resolve through the installed mapping. CI runs them against a
bare ``--no-deps --editable`` install in the native uv job.
"""

import importlib.util
import shutil
import subprocess
import sys
import tarfile
import zipfile
from importlib import metadata
from pathlib import Path

import pytest

PACKAGE_ROOTS = (
    "isaaclab_arena",
    "isaaclab_arena_curobo",
    "isaaclab_arena_environments",
    "isaaclab_arena_examples",
)

DISCOVERABLE_MODULES = (
    "isaaclab_arena.evaluation.policy_runner",
    "isaaclab_arena.tasks.sequential_composite_tasks.franka_put_and_close_door_task",
)

REPOSITORY_ROOT = Path(__file__).parents[2]


def test_package_roots_importable():
    for package_root in PACKAGE_ROOTS:
        assert importlib.util.find_spec(package_root) is not None, package_root


def test_modules_discoverable():
    for module in DISCOVERABLE_MODULES:
        assert importlib.util.find_spec(module) is not None, module


def test_package_version_resolves():
    assert metadata.version("isaaclab_arena")


def test_arena_archives_include_package_data_and_exclude_local_outputs(tmp_path):
    """Exercise the Arena build configuration on a small D01 directory tree."""
    pytest.importorskip("setuptools")
    pytest.importorskip("wheel")
    for name in ("setup.py", "pyproject.toml", "README.md"):
        shutil.copyfile(REPOSITORY_ROOT / name, tmp_path / name)
    host = Path("sharpa_d01")
    included = (
        host / "control/__init__.py",
        host / "control/native_sdk/libsharpa_control_cpu.so",
        host / "robot/__init__.py",
        host / "robot/home.json",
    )
    excluded = (host / "assets/robot/config.json", host / "outputs/run/meta.json")
    for path in (host / "__init__.py", *included, *excluded):
        file = tmp_path / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.touch()
    subprocess.run(
        [sys.executable, "setup.py", "-q", "sdist", "bdist_wheel"], cwd=tmp_path, check=True, capture_output=True
    )
    dist = tmp_path / "dist"
    with zipfile.ZipFile(next(dist.glob("*.whl"))) as wheel, tarfile.open(next(dist.glob("*.tar.gz"))) as sdist:
        source_names = {Path(*Path(name).parts[1:]) for name in sdist.getnames()}
        for names in ({Path(name) for name in wheel.namelist()}, source_names):
            assert set(included) <= names
            assert not set(excluded) & names
