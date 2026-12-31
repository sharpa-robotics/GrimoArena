# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0


"""Probe feedback is public, bounded and separate from scored revisions."""

import numpy as np
from types import MappingProxyType, SimpleNamespace

import pytest

from sharpa_policy_zoo.aspire import fix_loop
from sharpa_policy_zoo.aspire.worker import probe_report


def test_probe_public_result():
    execution = SimpleNamespace(
        ok=True,
        stdout="sample",
        calls=tuple(range(40)),
        result=MappingProxyType({"joint": np.float32(0.5), "image": np.zeros((480, 640, 3), dtype=np.uint8)}),
    )
    report = probe_report(execution)
    assert report["result"] == {"joint": 0.5, "image": {"shape": [480, 640, 3], "dtype": "uint8"}}
    assert report["calls"] == list(range(8, 40)) and report["truncated"]
    execution.result = "x" * 40000
    assert not probe_report(execution)["ok"]


@pytest.mark.parametrize("version", ["probe_view", "v00"])
def test_feedback_only_for_probes(tmp_path, monkeypatch, version):
    def trial(spec, folder, source, seed):
        assert bool(spec.get("aspire_probe")) == version.startswith("probe_")
        folder.mkdir()
        return {"result": 42, "stdout": "hello", "calls": [], "ok": True, "private": "hidden"}

    monkeypatch.setattr(fix_loop, "development_trial", trial)
    spec = {"root": str(tmp_path)}
    fix_loop.dispatch(spec, "write_version", dict(version=version, source="result=42", notes="test"))
    reply = fix_loop.dispatch(spec, "run_seed", dict(version=version, seed=51))
    if version == "v00":
        assert not reply
    else:
        assert reply == {"ok": True, "result": 42, "stdout": "hello", "calls": []}
        with pytest.raises(ValueError):
            fix_loop.dispatch(spec, "run_batch", dict(version=version))


def test_probe_failure_keeps_prior_output():
    report = probe_report(SimpleNamespace(ok=False, result=None, stdout="before", calls=(), error="ValueError"))
    assert not report["ok"]
    assert report["error"] == "ValueError"
    assert report["stdout"] == "before"
