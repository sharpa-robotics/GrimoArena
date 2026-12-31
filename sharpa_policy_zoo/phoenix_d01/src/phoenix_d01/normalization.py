# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Train-only per-axis q01/q99 normalization of mobile69 states and mixed (delta/absolute) action labels.

Statistics use recorded rows after the manifest ``end_rows`` cut and count every unique training control
trajectory once: appearance variants/replays of one recording do not add weight. State uses every row
(absolute). Action uses every valid label of every training window, encoded exactly as trained: arm/hand
targets relative to the window's current state, torso/base absolute (``contract.encode_actions``); padded
steps past the episode end are excluded. Quantiles use linear interpolation in float64.

Forward: ``(x - q01) * 10 / (q99 - q01) - 5`` clamped to [-5, 5], so q01 -> -5 and q99 -> +5. When
``q99 - q01 < 1e-4`` the axis keeps unit slope centered at q01 (``x - q01``). Decode inverts the affine
map; an axis whose training minimum equals its maximum decodes to that observed constant.
"""

import contextlib
import hashlib
import json
import numpy as np
import uuid
from dataclasses import dataclass
from pathlib import Path

from phoenix_d01.contract import (
    ACTION_MODE,
    CONTRACT,
    HORIZON,
    NATIVE_DIM,
    WINDOW_POLICY,
    encode_actions,
    joint_names,
    window_count,
)
from phoenix_d01.io import atomic_json, json_sha256

from sharpa_policy_protocol.dataset import is_complete_session, session_meta
from sharpa_policy_protocol.spec import MOBILE

SCHEMA = "phoenix.d01.mobile69.normalization.v3mix"
METHOD = "q01q99"
QUANTILES = (0.01, 0.99)
OUTPUT_RANGE = 5.0
"""q01 maps to -OUTPUT_RANGE and q99 to +OUTPUT_RANGE."""
CLAMP = 5.0
"""Forward clamp of normalized values."""
RANGE_TOLERANCE = 1e-4
FIT_POLICY = (
    "once_per_unique_train_control_trajectory_state_all_rows_after_end_row_"
    "action_every_valid_window_label_arm_hand_delta_torso_base_absolute"
)
RULES = dict(
    quantiles=list(QUANTILES),
    quantile_output_range=[-OUTPUT_RANGE, OUTPUT_RANGE],
    forward_clip=[-CLAMP, CLAMP],
    range_tolerance=RANGE_TOLERANCE,
    near_constant="unit_scale_centered_at_q01",
    constant_inverse="observed_minimum_when_minimum_equals_maximum",
    quantile_interpolation="linear_float64",
)


def manifest_signature(manifest):
    return json_sha256(
        dict(
            train=manifest.train,
            val=manifest.val,
            instruction=manifest.instruction,
            instructions=manifest.instructions,
            end_rows=manifest.end_rows,
        )
    )


def validate_manifest(manifest, *, check_files=True):
    sessions = manifest.train + manifest.val
    if not manifest.train or len(set(sessions)) != len(sessions):
        raise ValueError("Require nonempty training and disjoint unique train/val sessions")
    paths = set()
    for session in sessions:
        p = Path(session)
        if p.is_absolute() or not p.parts or any(x in (".", "..") for x in p.parts):
            raise ValueError(f"Unsafe session: {session}")
        if not manifest.instruction_for(session).strip():
            raise ValueError(f"Empty instruction: {session}")
        if check_files:
            folder = manifest.root / session
            meta = session_meta(folder)
            if (
                not is_complete_session(folder)
                or meta.get("success", (meta.get("native_metadata") or {}).get("success")) is False
            ):
                raise ValueError(f"Incomplete or explicitly failed episode: {session}")
            resolved = manifest.episode_path(session).resolve()
            if resolved in paths:
                raise ValueError("Two session names alias the same recording")
            paths.add(resolved)


@dataclass
class JointQuantiles:
    minimum: np.ndarray
    q01: np.ndarray
    q99: np.ndarray
    maximum: np.ndarray
    count: int

    def __post_init__(self):
        for name in ("minimum", "q01", "q99", "maximum"):
            value = np.asarray(getattr(self, name), np.float64)
            if value.shape != (NATIVE_DIM,) or not np.isfinite(value).all():
                raise ValueError(f"Invalid mobile69 quantile statistics: {name}")
            setattr(self, name, value)
        if (
            type(self.count) is not int
            or self.count <= 0
            or (self.minimum > self.q01).any()
            or (self.q01 > self.q99).any()
            or (self.q99 > self.maximum).any()
        ):
            raise ValueError("Expected minimum <= q01 <= q99 <= maximum and a positive count")
        width = self.q99 - self.q01
        self.near_constant = width < RANGE_TOLERANCE
        self.scale = np.where(self.near_constant, 1.0, 2 * OUTPUT_RANGE / np.where(self.near_constant, 1.0, width))
        self.center = np.where(self.near_constant, self.q01, self.q01 + OUTPUT_RANGE / self.scale)
        self.constant = self.minimum == self.maximum

    def encode(self, values):
        """Return ``(values - q01) * 10 / (q99 - q01) - 5`` clamped to [-5, 5].

        Near-constant axes use ``values - q01``.
        """
        from phoenix_d01.contract import native_vector

        result = (native_vector(values).astype(np.float64) - self.center) * self.scale
        return np.clip(result, -CLAMP, CLAMP).astype(np.float32)

    def decode(self, values):
        """Return native values of normalized ``values``; constant training axes return their observed value."""
        from phoenix_d01.contract import native_vector

        result = native_vector(values).astype(np.float64) / self.scale + self.center
        return np.where(self.constant, self.minimum, result).astype(np.float32)

    def to_dict(self):
        return dict(
            count=self.count,
            minimum=self.minimum.tolist(),
            q01=self.q01.tolist(),
            q99=self.q99.tolist(),
            maximum=self.maximum.tolist(),
        )


def fit_quantiles(values):
    """Return ``JointQuantiles`` of an ``N x 69`` array with linear float64 interpolation per axis."""
    values = np.asarray(values)
    if values.ndim != 2 or values.shape[1] != NATIVE_DIM or not len(values) or not np.isfinite(values).all():
        raise ValueError("Quantile fit needs finite N x 69 values")
    bounds = {key: [] for key in ("minimum", "q01", "q99", "maximum")}
    for axis in range(NATIVE_DIM):
        column = values[:, axis].astype(np.float64)
        for key, value in zip(bounds, np.quantile(column, [0.0, *QUANTILES, 1.0], method="linear")):
            bounds[key].append(float(value))
    return JointQuantiles(count=len(values), **bounds)


def recording_id(h5_path):
    """Return the source recording id of a session (meta.json, replay metadata or H5 metadata), or None."""
    import h5py

    meta = session_meta(Path(h5_path).parent)
    native = (meta.get("native_metadata") or {}).get("user_metadata") or {}
    ids = [meta.get("recording_id"), native.get("recording_id"), (meta.get("user_metadata") or {}).get("recording_id")]
    with h5py.File(h5_path, "r") as h5:
        raw = json.loads(h5.attrs.get("metadata_json", "{}"))
        ids.append((raw.get("user_metadata") or {}).get("recording_id"))
        if "simulation/manifest_json" in h5:
            ids.append(json.loads(h5["simulation/manifest_json"][()]).get("recording_id"))
    values = set()
    for value in ids:
        if value is not None and str(value).strip():
            text = str(value).strip()
            with contextlib.suppress(ValueError):
                text = uuid.UUID(text).hex
            values.add(text)
    if len(values) > 1:
        raise ValueError(f"Conflicting source recording IDs in {h5_path}: {sorted(values)}")
    return next(iter(values), None)


def trajectory_sha256(states, actions):
    digest = hashlib.sha256()
    for array in (states, actions):
        digest.update(np.asarray(array.shape, dtype="<i8").tobytes())
        digest.update(np.ascontiguousarray(array, dtype="<f4").tobytes())
    return digest.hexdigest()


def trajectory_representatives(manifest, index):
    """Map each session to the first session of its control trajectory (by recording id, else by content).

    ``index[session]`` holds ``recording_id`` and ``trajectory_sha256``. A trajectory shared between train and
    val is rejected, as is one recording id with two different (cut) control trajectories.
    """
    by_id, ids_for_hash = {}, {}
    for session in manifest.train + manifest.val:
        source, digest = index[session]["recording_id"], index[session]["trajectory_sha256"]
        if source:
            if by_id.setdefault(source, digest) != digest:
                raise ValueError(f"Recording {source!r} has conflicting control trajectories at {session}")
            ids_for_hash.setdefault(digest, set()).add(source)
    first, representatives = {}, {}
    for split in ("train", "val"):
        for session in getattr(manifest, split):
            source, digest = index[session]["recording_id"], index[session]["trajectory_sha256"]
            if not source:
                candidates = ids_for_hash.get(digest, set())
                if len(candidates) > 1:
                    raise ValueError(f"Ambiguous control trajectory at {session}")
                source = next(iter(candidates), None)
            key = ("recording", source) if source else ("content", digest)
            previous_split, representative = first.setdefault(key, (split, session))
            if previous_split != split:
                raise ValueError(f"Control trajectory shared across train and val: {representative}, {session}")
            representatives[session] = representative
    return representatives


@dataclass
class D01Normalization:
    state: JointQuantiles
    action: JointQuantiles
    manifest_signature: str
    train_sessions: list
    fit_sessions: list

    def check_manifest(self, manifest):
        if self.manifest_signature != manifest_signature(manifest) or self.train_sessions != manifest.train:
            raise ValueError("Statistics belong to another manifest or train split")

    def save(self, path):
        atomic_json(
            path,
            dict(
                **_header(),
                manifest_signature=self.manifest_signature,
                train_sessions=self.train_sessions,
                fit_sessions=self.fit_sessions,
                state=self.state.to_dict(),
                action=self.action.to_dict(),
            ),
        )

    @classmethod
    def load(cls, path):
        p = json.loads(Path(path).read_text())
        if p.get("schema") != SCHEMA:
            raise ValueError("Unsupported Phoenix normalization schema; run phoenix_d01.prepare to write a v3mix file")
        if any(p.get(k) != v for k, v in _header().items()):
            raise ValueError("Incompatible Phoenix normalization")
        return cls(
            JointQuantiles(**p["state"]),
            JointQuantiles(**p["action"]),
            p["manifest_signature"],
            p["train_sessions"],
            p["fit_sessions"],
        )


def _header():
    return dict(
        schema=SCHEMA,
        contract=CONTRACT,
        track="mobile",
        action_mode=ACTION_MODE,
        joint_names=joint_names(),
        units=["rad"] * 66 + ["m/s", "m/s", "rad/s"],
        method=METHOD,
        rules=RULES,
        fit_policy=FIT_POLICY,
        window_policy=WINDOW_POLICY,
    )


def trajectory_index(manifest, sessions):
    """Return ``{session: {rows, recording_id, trajectory_sha256}}`` of the (cut) recordings."""
    index = {}
    for session in sessions:
        reader = manifest.reader(session, interface=MOBILE)
        try:
            if not np.isfinite(reader.states).all() or not np.isfinite(reader.actions).all():
                raise ValueError(f"Non-finite numeric source: {session}")
            index[session] = dict(
                rows=reader.num_rows,
                recording_id=recording_id(reader.path),
                trajectory_sha256=trajectory_sha256(reader.states, reader.actions),
            )
        finally:
            reader.close()
    return index


def action_label_count(rows):
    """Valid labels of an episode with ``rows`` rows: offsets 1..HORIZON of every window, inside the episode."""
    windows = window_count(rows)
    return sum(min(windows, rows - offset) for offset in range(1, HORIZON + 1) if rows > offset)


def action_labels(states, actions, out=None):
    """Write every valid encoded label of one episode's windows into ``out`` (or a new array) and return it."""
    rows = len(states)
    windows = window_count(rows)
    out = np.empty((action_label_count(rows), NATIVE_DIM), np.float32) if out is None else out
    filled = 0
    for offset in range(1, HORIZON + 1):
        # Windows at rows [0, min(windows, rows - offset)) have a real label at this offset.
        count = min(windows, rows - offset)
        if count <= 0:
            continue
        out[filled : filled + count] = encode_actions(actions[offset : offset + count], states[:count])
        filled += count
    if filled != len(out):
        raise ValueError("Action label buffer does not match the episode")
    return out


def fit_normalization(manifest, index=None):
    """Fit per-axis q01/q99 statistics on the unique training control trajectories only.

    Returns the normalization and the per-session trajectory index (with ``trajectory_session``).
    """
    validate_manifest(manifest)
    if index is None:
        index = trajectory_index(manifest, manifest.train + manifest.val)
    representatives = trajectory_representatives(manifest, index)
    for session, representative in representatives.items():
        index[session]["trajectory_session"] = representative
    fitted = [session for session in manifest.train if representatives[session] == session]
    states, actions = [], []
    for session in fitted:
        reader = manifest.reader(session, interface=MOBILE)
        try:
            if trajectory_sha256(reader.states, reader.actions) != index[session]["trajectory_sha256"]:
                raise ValueError(f"Control trajectory changed while fitting statistics: {session}")
            states.append(np.asarray(reader.states, np.float32))
            actions.append(np.asarray(reader.actions, np.float32))
        finally:
            reader.close()
    if not fitted:
        raise ValueError("No training rows for normalization")
    labels = np.empty((sum(action_label_count(len(s)) for s in states), NATIVE_DIM), np.float32)
    filled = 0
    for state, action in zip(states, actions):
        count = action_label_count(len(state))
        action_labels(state, action, labels[filled : filled + count])
        filled += count
    if not len(labels):
        raise ValueError("No training action labels for normalization")
    normalization = D01Normalization(
        fit_quantiles(np.concatenate(states)),
        fit_quantiles(labels),
        manifest_signature(manifest),
        list(manifest.train),
        fitted,
    )
    return normalization, index
