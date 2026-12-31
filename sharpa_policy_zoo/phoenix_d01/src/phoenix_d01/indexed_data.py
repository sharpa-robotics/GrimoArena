# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Reuse the verified prepared episode index without reopening every RGB H5 on each rank."""

import json
import os
from collections import OrderedDict
from pathlib import Path

from phoenix_d01.contract import window_count
from phoenix_d01.data import PhoenixDataset
from phoenix_d01.io import verify
from phoenix_d01.normalization import D01Normalization, validate_manifest
from phoenix_d01.prepare import PREPARED_SCHEMA

from sharpa_policy_protocol.dataset import DatasetManifest


class IndexedPhoenixDataset(PhoenixDataset):
    def __init__(self, prepared, split="train", *, max_open=2):
        if split not in ("train", "val") or max_open < 1:
            raise ValueError("Invalid split or reader limit")
        prepared = Path(prepared)
        marker = verify(prepared, PREPARED_SCHEMA)
        self.manifest = DatasetManifest.load(prepared / "manifest.json")
        self.normalization = D01Normalization.load(prepared / "normalization.json")
        validate_manifest(self.manifest)
        self.normalization.check_manifest(self.manifest)
        self.sessions, self.split = list(getattr(self.manifest, split)), split
        episodes = [e for e in json.loads((prepared / "episodes.json").read_text()) if e["split"] == split]
        if [e["session"] for e in episodes] != self.sessions:
            raise ValueError("Prepared episode order differs from the manifest")
        self.ends, self.counts = [], []
        total = 0
        for e in episodes:
            expected = window_count(e["rows"])
            if e["windows"] != expected:
                raise ValueError("Prepared window count differs")
            total += expected
            self.counts.append(expected)
            self.ends.append(total)
        if total != marker["windows"][split]:
            raise ValueError("Prepared total window count differs")
        self.max_open, self._pid, self._readers = max_open, os.getpid(), OrderedDict()
