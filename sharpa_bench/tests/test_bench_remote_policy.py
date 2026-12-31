# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""CPU tests of the ObsFrames BenchRemotePolicy sends and the actions it executes, with a fake client and adapter."""

import numpy as np
import torch
from collections import deque

import pytest

from sharpa_bench.bench_remote_policy import BenchRemotePolicy, BenchRemotePolicyCfg, inference_hold_steps

NUM_ENVS = 3
START = 100.0
"""Measured joint position on step 0; it grows by 1 per step, so tests see which step's state is held."""


class FakeAdapter:
    num_envs = NUM_ENVS

    def obs_frames(self, observation, instruction):
        state = {"value": START + observation, "base_velocity": np.array([0.5, 0.0, 0.0])}
        return [{"env_idx": env_id, "step": observation, "state": state} for env_id in range(NUM_ENVS)]

    def actions_to_tensor(self, frames):
        return torch.tensor([frame["value"] for frame in frames])


class FakeClient:
    def __init__(self, horizons):
        self.horizons = horizons
        self.sent = []
        self.requested = []

    def update_obs(self, frames):
        self.sent.append([(frame["env_idx"], frame["step"]) for frame in frames])

    def get_action(self, env_ids):
        self.requested.append(env_ids)
        return [[{"value": float(env_id)}] * self.horizons[env_id] for env_id in env_ids]


@pytest.mark.parametrize("obs_history", [True, False])
def test_obs_frames_sent_per_step(obs_history):
    policy = BenchRemotePolicy(BenchRemotePolicyCfg())
    # Chunks of 1, 2 and 3 actions: env 0 requests every step, env 1 every other, env 2 every third.
    policy.client = FakeClient(horizons=[1, 2, 3])
    policy.adapter = FakeAdapter()
    policy._queues = [deque() for _ in range(NUM_ENVS)]
    policy._obs_history = obs_history
    for step in range(4):
        action = policy.get_action(None, step)
        assert action.tolist() == [0.0, 1.0, 2.0]
    assert policy.client.requested == [[0, 1, 2], [0], [0, 1], [0, 2]]
    if obs_history:
        assert policy.client.sent == [[(env_id, step) for env_id in range(NUM_ENVS)] for step in range(4)]
    else:
        assert policy.client.sent == [[(0, 0), (1, 0), (2, 0)], [(0, 1)], [(0, 2), (1, 2)], [(0, 3), (2, 3)]]


class FakeEnv:
    def __init__(self, active):
        self.unwrapped = type("Base", (), {})()
        self.unwrapped.active_episode_mask = torch.tensor(active)


@pytest.mark.parametrize("obs_history", [True, False])
def test_spent_environments_hold_their_last_action_without_inference(obs_history):
    policy = BenchRemotePolicy(BenchRemotePolicyCfg())
    policy.client = FakeClient(horizons=[1, 1, 1])
    policy.adapter = FakeAdapter()
    policy._queues = [deque() for _ in range(NUM_ENVS)]
    policy._obs_history = obs_history
    env = FakeEnv([True, True, True])
    assert policy.get_action(env, 0).tolist() == [0.0, 1.0, 2.0]
    # Env 1 finished its counted episode: it repeats its last action and is no longer served or sent.
    env.unwrapped.active_episode_mask = torch.tensor([True, False, True])
    for step in (1, 2):
        assert policy.get_action(env, step).tolist() == [0.0, 1.0, 2.0]
    assert policy.client.requested == [[0, 1, 2], [0, 2], [0, 2]]
    assert policy.client.sent == [[(0, 0), (1, 0), (2, 0)], [(0, 1), (2, 1)], [(0, 2), (2, 2)]]


def test_inactive_environment_without_a_previous_action_is_still_served():
    policy = BenchRemotePolicy(BenchRemotePolicyCfg())
    policy.client = FakeClient(horizons=[1, 1, 1])
    policy.adapter = FakeAdapter()
    policy._queues = [deque() for _ in range(NUM_ENVS)]
    assert policy.get_action(FakeEnv([True, False, True]), 0).tolist() == [0.0, 1.0, 2.0]
    assert policy.client.requested == [[0, 1, 2]]


class NumberedClient(FakeClient):
    """Return chunks whose joint targets count up over all chunks of an environment while the base drives at 1 m/s."""

    def __init__(self, horizons):
        super().__init__(horizons)
        self.next_target = [0] * NUM_ENVS

    def get_action(self, env_ids):
        self.requested.append(env_ids)
        chunks = []
        for env_id in env_ids:
            first = self.next_target[env_id]
            self.next_target[env_id] += self.horizons[env_id]
            chunks.append([
                {"value": float(target), "base_velocity": np.array([1.0, 0.0, 0.0])}
                for target in range(first, self.next_target[env_id])
            ])
        return chunks

    def reset(self, env_ids):
        pass


def _live_policy(hold_steps, horizons):
    policy = BenchRemotePolicy(BenchRemotePolicyCfg())
    policy.client = NumberedClient(horizons)
    policy.adapter = FakeAdapter()
    policy._queues = [deque() for _ in range(NUM_ENVS)]
    policy._obs_history = False
    policy._hold_steps = hold_steps
    return policy


def _executed(policy, steps, env_id):
    """Step the policy and return environment ``env_id``'s joint target and forward base velocity on every step."""
    executed = []
    for step in steps:
        policy.get_action(None, step)
        action = policy._last_actions[env_id]
        executed.append((action["value"], action["base_velocity"][0]))
    return executed


def test_robot_holds_its_targets_and_stops_the_base_during_inference():
    policy = _live_policy(2, horizons=[2, 3, 7])
    # Every chunk follows 2 held steps and runs from its first action; the robot holds its start pose before the first.
    start, held = [(START, 0.0)] * 2, [(1.0, 0.0)] * 2
    assert _executed(policy, range(8), 0) == [*start, (0.0, 1.0), (1.0, 1.0), *held, (2.0, 1.0), (3.0, 1.0)]
    # The observation of the step on which a chunk ran out is the one the next chunk is inferred from.
    assert policy.client.sent == [[(0, 0), (1, 0), (2, 0)], [(0, 4)], [(1, 5)]]


def test_reset_holds_the_next_episodes_start_pose():
    policy = _live_policy(2, horizons=[2, 2, 2])
    _executed(policy, range(5), 0)
    policy.reset(torch.tensor([0]))
    # The pose measured after the reset is held, not the last target of the previous episode.
    assert _executed(policy, range(5, 9), 0) == [(START + 5, 0.0), (START + 5, 0.0), (4.0, 1.0), (5.0, 1.0)]
    # Environment 1 was not reset: it ran its second chunk and holds that chunk's last target on step 8.
    assert policy._last_actions[1]["value"] == 3.0
    assert policy._last_actions[1]["base_velocity"][0] == 0.0


def test_no_latency_pauses_the_simulation():
    policy = _live_policy(0, horizons=[2, 2, 2])
    assert _executed(policy, range(4), 0) == [(0.0, 1.0), (1.0, 1.0), (2.0, 1.0), (3.0, 1.0)]


@pytest.mark.parametrize("latency_s, steps", [(0.0, 0), (0.001, 1), (0.1, 3), (0.174, 6), (0.589, 18)])
def test_hold_steps_round_the_latency_up(latency_s, steps):
    assert inference_hold_steps(latency_s, 30.0) == steps


def _dynamic_policy(monkeypatch, name, durations, horizons):
    from types import SimpleNamespace

    from sharpa_bench import bench_remote_policy

    policy = _live_policy(0, horizons)
    policy.config.dynamic_latency = True
    policy._control_hz = 30
    policy.server_info = {"policy_name": name}
    times = iter(t for duration in durations for t in (0, duration))
    monkeypatch.setattr(bench_remote_policy, "time", SimpleNamespace(perf_counter=lambda: next(times)))
    return policy


def test_dynamic_rua_waits_once_per_complete_chunk(monkeypatch):
    policy = _dynamic_policy(monkeypatch, "rua", [0.05, 1, 1, 0.1, 0.03], [2, 1, 1])
    observations = []

    def get_chunk(idx, step):
        observations.append((idx, step))
        return policy.client.get_action([idx])[0]

    policy.client.get_action_chunk = get_chunk
    assert _executed(policy, range(9), 0) == [
        (START, 0),
        (START, 0),
        (0, 1),
        (1, 1),
        (1, 0),
        (1, 0),
        (1, 0),
        (2, 1),
        (3, 1),
    ]
    assert observations == [(0, 0), (1, 0), (2, 0), (0, 4)]
    policy.reset(torch.tensor([0]))
    assert _executed(policy, [9, 10], 0) == [(START + 9, 0), (4, 1)]
    assert observations[-1] == (0, 0)


@pytest.mark.parametrize("name", ["rax", "aspire"])
def test_dynamic_program_does_not_charge_other_environments_or_each_fast_step(monkeypatch, name):
    policy = _dynamic_policy(monkeypatch, name, [0.1, 10.0, 20.0] + [0.002] * 29 + [2.3], [1, 1, 1])
    assert _executed(policy, range(33), 0) == [(START, 0)] * 3 + [(i, 1) for i in range(30)]
    # 2.3 seconds from the previous dispatch, including a single tick already spent executing it.
    assert _executed(policy, range(33, 102), 0) == [(29, 0)] * 68 + [(30, 1)]
    assert all(len(batch) == 1 for batch in policy.client.sent)
    assert policy.client.requested.count([1]) == policy.client.requested.count([2]) == 1


def test_dynamic_stream_rounding_and_mode_exclusion():
    from sharpa_bench.bench_remote_policy import DecisionClock

    clock = DecisionClock(step=1)
    assert sum(clock.holds(0.04, 30, True) for _ in range(100)) == 20
    assert clock.holds(60, 30, False) == 1800
    with pytest.raises(ValueError, match="dynamic or fixed"):
        BenchRemotePolicy(BenchRemotePolicyCfg(dynamic_latency=True, inference_latency_s=0.1))


def test_policy_deadline_is_not_a_transport_error(monkeypatch):
    from isaaclab_arena.policy.policy_base import PolicyBudgetExpired
    from sharpa_policy_protocol.model import DecisionBudgetExpired

    policy = BenchRemotePolicy(BenchRemotePolicyCfg())
    policy.client = FakeClient([1] * NUM_ENVS)
    policy.adapter = FakeAdapter()
    policy._queues = [deque() for _ in range(NUM_ENVS)]

    def expired(ids):
        raise DecisionBudgetExpired

    monkeypatch.setattr(policy.client, "get_action", expired)
    with pytest.raises(PolicyBudgetExpired):
        policy.get_action(None, 0)
    assert not any(policy._queues)
