# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Exercise OpenWAM's two-environment reset and action ordering over a live PolicyServer."""

import argparse
import numpy as np
from contextlib import closing
from pathlib import Path

from sharpa_policy_protocol.client import PolicyClient
from sharpa_policy_protocol.dataset import DatasetManifest, EpisodeReader
from sharpa_policy_protocol.frames import action_matrix_from_frames
from sharpa_policy_protocol.spec import D01, MOBILE
from sharpa_policy_zoo.openwam.contract import policy_interface


def read_observation(manifest, session, env_idx, interface=MOBILE):
    with closing(EpisodeReader(manifest.episode_path(session), interface=interface)) as reader:
        return reader.obs_frame(0, manifest.instruction_for(session), env_idx=env_idx)


def read_actions(client, env_ids, interface=MOBILE):
    chunks = client.get_action(env_ids)
    assert len(chunks) == len(env_ids)
    matrices = [action_matrix_from_frames(chunk, interface, D01) for chunk in chunks]
    for actions in matrices:
        assert actions.shape == (32, interface.dim(D01))
    return matrices


def check_reset(client, first_frame, second_frame, interface=MOBILE):
    info = client.hello(D01.name, interface.track, num_envs=2, control_hz=D01.control_hz)
    assert info["track"] == interface.track and info["action_horizon"] == 32
    assert list(info["cameras"]) == list(interface.camera_keys)
    client.reset([0, 1])
    client.update_obs([first_frame])
    (original_zero,) = read_actions(client, [0], interface)

    client.update_obs([second_frame])
    one, zero = read_actions(client, [1, 0], interface)
    np.testing.assert_allclose(zero, original_zero, rtol=1e-6, atol=1e-6)
    assert not np.allclose(one, zero), "The two observations must produce distinguishable chunks"

    client.reset([1])
    try:
        client.get_action([1])
    except RuntimeError as error:
        assert "obs" in str(error).lower(), f"Unexpected server error after reset: {error}"
    else:
        raise AssertionError("env 1 supplied actions after reset without a fresh observation")
    (retained,) = read_actions(client, [0], interface)
    np.testing.assert_allclose(retained, original_zero, rtol=1e-6, atol=1e-6)

    # Give the reset environment the very same input used to establish env 0's reference.
    client.update_obs([dict(first_frame, env_idx=1)])
    (refreshed,) = read_actions(client, [1], interface)
    np.testing.assert_allclose(refreshed, original_zero, rtol=1e-6, atol=1e-6)
    print(
        f"PASS two environments: [1, 0] ordering, partial reset, new observation, 32 x {interface.dim(D01)} finite"
        " actions"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--track", choices=("core", "mobile"), default="mobile")
    parser.add_argument("--split", choices=("train", "val"), default="train", help="Observations for protocol checks")
    args = parser.parse_args()
    manifest = DatasetManifest.load(args.manifest)
    interface = policy_interface(args.track)
    sessions = getattr(manifest, args.split)
    if len(sessions) < 2:
        parser.error("The protocol test requires two recorded observations")
    first = read_observation(manifest, sessions[0], env_idx=0, interface=interface)
    second = read_observation(manifest, sessions[1], env_idx=1, interface=interface)
    with closing(PolicyClient(args.host, args.port)) as client:
        check_reset(client, first, second, interface)
