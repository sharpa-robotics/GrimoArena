# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Strict root bounds and independently seeded finite yaw ranges."""

import torch

import pytest

from isaaclab_arena.relations.object_placer_params import ObjectPlacerParams
from isaaclab_arena.relations.placement_candidate_generator import PlacementCandidateGenerator
from isaaclab_arena.relations.relation_solver_state import RelationSolverState
from isaaclab_arena.relations.relations import IsAnchor, PositionLimitsBox, RotateAroundSolution
from isaaclab_arena.relations.validation.pre_physics import PositionLimitsBoxValidator
from isaaclab_arena.tests.dummy_object import DummyObject, make_candidate_batch
from isaaclab_arena.utils.bounding_box import AxisAlignedBoundingBox


def test_yaw_offsets_are_seeded_and_relative_to_nominal():
    asset = DummyObject("robot", AxisAlignedBoundingBox((-1, -1, 0), (1, 1, 1)))
    asset.add_relation(RotateAroundSolution(yaw_rad=0.5))
    generator = PlacementCandidateGenerator(ObjectPlacerParams(yaw_ranges_rad={"robot": (-0.1, 0.2)}))

    def draws():
        rng = torch.Generator().manual_seed(42)
        return [generator.generate_orientations([asset], set(), rng)[asset] for _ in range(30)]

    values = draws()
    assert values == draws()
    assert all(0.4 <= value <= 0.7 for value in values)
    assert len(set(values)) == len(values)
    with pytest.raises(AssertionError):
        ObjectPlacerParams(yaw_ranges_rad={"robot": (1, -1)})


def test_box_projection_and_validator_keep_locked_height():
    asset = DummyObject("robot", AxisAlignedBoundingBox((-1, -1, 0), (1, 1, 1)))
    asset.add_relation(PositionLimitsBox(x_min=-1, x_max=1, z_min=0.002, z_max=0.002))
    positions = [{asset: (2, 3, 4)}]
    bounds = [{asset: asset.get_bounding_box()}]
    batch = make_candidate_batch(positions, [{}], bounds)
    validator = PositionLimitsBoxValidator(ObjectPlacerParams())
    assert validator.validate_batch(batch, []) == [False]
    from isaaclab_arena.utils.pose import Pose

    anchor = DummyObject("ground", asset.get_bounding_box(), initial_pose=Pose.identity(), relations=[IsAnchor()])
    state = RelationSolverState([anchor, asset], [{anchor: (0, 0, 0), asset: (2, 3, 4)}])
    state.project_position_limits()
    batch.candidates[0].positions = state.get_final_positions()[0]
    assert validator.validate_batch(batch, []) == [True]
    assert batch.candidates[0].positions[asset] == pytest.approx((1, 3, 0.002))
