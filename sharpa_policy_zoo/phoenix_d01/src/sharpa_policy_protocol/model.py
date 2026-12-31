# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Base class implemented by every benchmark policy and served by PolicyServer."""

from __future__ import annotations

from abc import ABC, abstractmethod

from sharpa_policy_protocol.spec import EMBODIMENTS, SCHEMA_VERSION, EmbodimentSpec, InterfaceSpec, interface_for_track


class PolicyModel(ABC):
    """Batched policy keyed by environment index.

    The server calls ``hello`` once per connection, ``reset`` at the start of each environment's episode,
    ``update_obs`` on every control step, and ``get_action`` when an environment has used up its last chunk.
    """

    name: str = ""
    """Policy name reported in the handshake."""

    version: str = "0"
    """Checkpoint or code version reported in the handshake."""

    supported_embodiments: tuple[str, ...] = ("sharpa_d01",)
    supported_tracks: tuple[str, ...] = ("core",)

    def __init__(self):
        self.embodiment: EmbodimentSpec | None = None
        self.interface: InterfaceSpec | None = None
        self.num_envs = 0

    @property
    @abstractmethod
    def action_horizon(self) -> int:
        """Number of ActionFrames returned per environment by ``get_action``."""

    def hello(self, request: dict) -> dict:
        """Validate the client's embodiment, track and rate, then configure the model for ``num_envs``.

        Args:
            request: Handshake fields ``schema_version``, ``embodiment``, ``track``, ``num_envs`` and ``control_hz``.

        Returns:
            Handshake reply with the policy name, version, track, action horizon and required cameras.
        """
        assert request["schema_version"] == SCHEMA_VERSION, f"Client schema {request['schema_version']!r} unsupported"
        assert request["embodiment"] in self.supported_embodiments, f"Embodiment {request['embodiment']!r} unsupported"
        assert request["track"] in self.supported_tracks, f"Track {request['track']!r} unsupported by {self.name}"
        embodiment = EMBODIMENTS[request["embodiment"]]
        assert (
            abs(float(request["control_hz"]) - embodiment.control_hz) < 1e-6
        ), f"Client control rate {request['control_hz']} Hz differs from {embodiment.control_hz} Hz"
        self.embodiment = embodiment
        self.interface = interface_for_track(request["track"])
        self.num_envs = int(request["num_envs"])
        assert self.num_envs > 0, "num_envs must be positive"
        self.configure()
        return {
            "schema_version": SCHEMA_VERSION,
            "policy_name": self.name,
            "policy_version": self.version,
            "track": self.interface.track,
            "action_horizon": self.action_horizon,
            "cameras": list(self.interface.camera_keys),
        }

    def configure(self) -> None:
        """Allocate per-environment state after ``embodiment``, ``interface`` and ``num_envs`` are set."""

    @abstractmethod
    def reset(self, env_ids: list[int]) -> None:
        """Clear the policy state of the listed environments only."""

    @abstractmethod
    def update_obs(self, frames: list[dict]) -> None:
        """Record one validated ObsFrame per listed environment for the current control step."""

    @abstractmethod
    def get_action(self, env_ids: list[int]) -> list[list[dict]]:
        """Return ``action_horizon`` ActionFrames per listed environment, in the order of ``env_ids``."""
