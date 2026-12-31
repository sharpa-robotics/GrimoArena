# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""CPU-only dataset audit, train statistics and model configuration preparation."""

import argparse
import copy
import hashlib
import json
import numpy as np
import shutil
import sys
import time
from pathlib import Path

from phoenix_d01.contract import CONTRACT, semantics, window_count
from phoenix_d01.io import atomic_json, file_sha256, json_sha256, publish
from phoenix_d01.normalization import fit_normalization, validate_manifest

from sharpa_policy_protocol.dataset import DatasetManifest
from sharpa_policy_protocol.spec import MOBILE

PREPARED_SCHEMA = "phoenix.d01.prepared.v1"
PROJECT = Path(__file__).resolve().parents[2]


def validate_sources(prepared):
    """Reject changed H5 or metadata before pairing current labels with frozen features."""
    episodes = json.loads((Path(prepared) / "episodes.json").read_text())
    for row in episodes:
        path = Path(row["path"])
        stat = path.stat()
        if (stat.st_size, stat.st_mtime_ns) != (row["size"], row["mtime_ns"]):
            raise ValueError(f"H5 changed after numeric preparation: {row['session']}")
        if file_sha256(path.parent / "meta.json") != row["meta_sha256"]:
            raise ValueError(f"Recording metadata changed: {row['session']}")
    return episodes


def prepare(manifest_path, output, *, data_root=None, config_root=None):
    output = Path(output)
    stage = output.with_name(output.name + ".partial")
    if output.exists() or stage.exists():
        raise FileExistsError("Use a new preparation directory; never overwrite a completed dataset")
    manifest = DatasetManifest.load(manifest_path, root=data_root)
    validate_manifest(manifest)
    normalization, index = fit_normalization(manifest)
    stage.mkdir(parents=True)
    manifest.save(stage / "manifest.json")
    normalization.save(stage / "normalization.json")
    episodes, counts = [], {"train": 0, "val": 0}
    for split in ("train", "val"):
        for session in getattr(manifest, split):
            reader = manifest.reader(session, interface=MOBILE)
            try:
                windows = window_count(reader.num_rows)
                if reader.num_rows != index[session]["rows"]:
                    raise ValueError("Recording length changed during numeric preparation")
                stat = reader.path.stat()
                digest = hashlib.sha256()
                for array in (reader.states, reader.actions):
                    digest.update(np.ascontiguousarray(array, dtype=np.float32).tobytes())
                if (stat.st_size, stat.st_mtime_ns) != (reader.path.stat().st_size, reader.path.stat().st_mtime_ns):
                    raise ValueError("H5 changed during numeric preparation")
                episodes.append(
                    dict(
                        session=session,
                        split=split,
                        rows=reader.num_rows,
                        windows=windows,
                        path=str(reader.path),
                        size=stat.st_size,
                        mtime_ns=stat.st_mtime_ns,
                        meta_sha256=file_sha256(reader.path.parent / "meta.json"),
                        numeric_sha256=digest.hexdigest(),
                        instruction=manifest.instruction_for(session),
                        recording_id=index[session]["recording_id"],
                        trajectory_sha256=index[session]["trajectory_sha256"],
                        trajectory_session=index[session]["trajectory_session"],
                    )
                )
                counts[split] += windows
            finally:
                reader.close()
    if not counts["train"]:
        raise ValueError("No training windows")
    atomic_json(stage / "episodes.json", episodes)
    source = Path(config_root) if config_root else PROJECT / "configs"
    config = copy.deepcopy(json.loads((source / "core.json").read_text()))
    config.update(
        schema="phoenix.d01.mobile.config.v1",
        contract=CONTRACT,
        native_dim=69,
        profile="sharpa_d01_mobile",
        execution_horizon=32,
        **{k: v for k, v in semantics().items() if k in ("action_mode", "wire_actions", "window_policy")},
    )
    registry_source = json.loads((source / "source_registry.json").read_text())
    registry = copy.deepcopy(registry_source)
    registry.update(
        version="sharpa.d01.mobile69.capacity28.v1",
        assigned_count=registry_source["assigned_count"] + 1,
        parent_registry_sha256=json_sha256(registry_source),
        parent_package_contract=registry_source["package_contract"],
        d01_contract=CONTRACT,
        package_contract=dict(
            kind="sharpa.dataset_manifest.v1",
            package_sha256=file_sha256(stage / "manifest.json"),
            norm_sha256=file_sha256(stage / "normalization.json"),
        ),
    )
    registry["embodiments"][19], registry["slot_status"][19] = "sharpa_d01", "assigned"
    registry["profile_to_embodiment_id"]["sharpa_d01_mobile"] = 19
    atomic_json(stage / "core.json", config)
    atomic_json(stage / "d01_registry.json", registry)
    shutil.copyfile(source / "source_registry.json", stage / "source_registry.json")
    metadata = dict(
        schema=PREPARED_SCHEMA,
        contract=CONTRACT,
        semantics=semantics(),
        windows=counts,
        episodes={s: len(getattr(manifest, s)) for s in counts},
        manifest_signature=normalization.manifest_signature,
        source_validation="numeric SHA256 + meta SHA256 + H5 size/mtime; RGB content not hashed/decoded",
        tail_policy="rows t < rows - 4 after the end_rows cut; actions/frames past the end repeat the last row, masked",
        normalization_fit=dict(
            train_sessions=len(manifest.train),
            unique_train_trajectories=len(normalization.fit_sessions),
            action_labels=normalization.action.count,
        ),
        visual_bytes=sum(counts.values()) * 96 * 3 * 16 * 48 * 2,
        cpu_runtime=dict(python=sys.version, numpy=np.__version__),
        gpu_started=False,
        prepared_at=time.time(),
    )
    publish(stage, output, metadata)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config-root", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            prepare(args.manifest, args.output, data_root=args.data_root, config_root=args.config_root),
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
