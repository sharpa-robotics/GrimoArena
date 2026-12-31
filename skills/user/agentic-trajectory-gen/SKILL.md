---
name: agentic-trajectory-gen
description: Plan, generate, filter and replay robot manipulation trajectories automatically with the D01 Agent in Arena. Use for simulation trials of object interaction, pressing, reaching, pick and place and tool motions, for batches of variations, and for requests that give only a scene without a task. It uses real joint control and contact and applies no compensating external force to objects.
---

# Physical manipulation trajectories for D01

## Determine the motion and the scene

1. Run `.venv/bin/python` from the repository root. First read the scene JSON the user names, and confirm the robot's initial pose, the object names, the joint types and the ranges of motion. The task may be empty. Without an explicit task, follow the motion the user asks for and a result that can be measured. You do not need to add a task, change success conditions or change the scene to generate a trajectory.
2. Read the [Agent interface](../../../sharpa_d01/interface/README.md) and the [generator](../../../sharpa_d01/examples/generate_trajectories.py). Use `query(["scene_state", "scene_geometry"])` and `get_state()` of `open_agent` and the joint ranges to choose the hand, choose the grasp point and check reachability. Use the values measured after each reset. Object information is simulation ground truth, so record what it was used for.
3. First run one sample on the CPU with a single environment, and check memory, GPU memory and running previews. The simulation uses the existing device configuration with cameras and touch disabled. Batches reset one seed after another. Write the output to a new local directory and do not overwrite earlier trials.

## Generate

Every mode starts from the normal Home pose and scene reset. The example below uses a scene path in the repository.
Replace it with the input of the request. Set `OUT` to a new output root for this round.

```bash
OUT="$(mktemp -d /tmp/d01-trajectories.XXXXXXXX)"
GEN=sharpa_d01.examples.generate_trajectories
SCENE=projects/grimo/scenes/T01_return_desk_stationery.json
.venv/bin/python -m "$GEN" --scene "$SCENE" --reach 0.06 0 0.04 --side left --seed 42 --output "$OUT/reach"
```

- `--press ASSET SLIDE` uses the measured collision surface, the finger pose and the bounded inverse kinematics of W01 to approach, press, hold, let the part rebound and withdraw the hand. It suits sliding joints that move straight down and spring back by themselves near zero. Press and release are judged by the effective travel, and real contact of the last finger segment for a minimum time is required. The number of presses is independent of the task definition.
- `--reach DX DY DZ` translates relative to the measured hand frame, along the axes of the chassis frame, in meters. The hand keeps its orientation. The tolerance at the end point is 2 cm. It verifies only that the position is reached.
- `--plan PATH` reads a JSON array. Each segment gives `seconds` and optionally `positions` and `eef_B`. A segment without action fields means hold. Joints are in radians, in the order of [PART_JOINTS](../../../sharpa_d01/interface/kinematics.py). `eef_B` is the absolute pose `[x,y,z,qx,qy,qz,qw]` of the W01 hand frame of the chosen hand in the chassis frame, with the position in meters. Send it in a different segment from commands for the same arm or the torso. The example lifts the right arm slightly from Home and returns it.

```json
[
  {"seconds": 0.8, "positions": {"right_arm": [0.83, -0.52, 1.05, 1.14, -1.05, -0.44, 0.26]}},
  {"seconds": 0.25},
  {"seconds": 0.8, "positions": {"right_arm": [0.7854, -0.5236, 1.0472, 1.0472, -1.0472, -0.4363, 0.2618]}}
]
```

## Extended manipulation

When the user gives a goal, generate a plan from the scene measurements yourself and run it. For complex manipulation,
write a small Python planning script in the output directory of this round. Reuse `solve`, `move` and `step` of
[Rollout](../../../sharpa_d01/interface/trajectory.py) and the same recording process. Prefer grasp points in the
object's local frame that are generated from measured geometry, then transform them into the chassis frame. Recompute
them in every round for randomized objects. Do not write object states back from earlier trajectories.

- Pick and place goes through pre-grasp, alignment, closing the fingers, a test lift, transport, lowering, release and withdrawal. Check effective contact on both sides, the height above the table, relative slip, and a stable resting place after the release. For a cup with a handle, check the gap where the fingertips pass through the handle.
- Pull a drawer along its measured slide. For opening a door, flipping a lid or turning a faucet, place the targets on the arc around the joint axis. For tool motions also check the contact between the tool and the target. Use the actual displacement, rotation angle or sustained contact as separate acceptance conditions.
- Variation comes from sampling the hand, approach direction, grasp type, rhythm and start point within reach. Use continuous transitions of velocity and acceleration, and keep the torso target stable during contact. Do not add noise frame by frame. On penetration, visible jitter, an empty grasp, a control fault or an accidental touch, keep the failure record, adjust the robot targets and try again.
- Create motion only through the Agent's robot targets and normal physics steps. These are forbidden: external forces or torques on objects, gravity compensation, suction, welding, changing friction, and changing collisions temporarily. It is also forbidden to write robot or object states during the motion. Keep the original controller and scene physics. If the audit detects an external force on an object, stop at once and report it. Do not clear it and continue.

## Verify and deliver

Replay the generated commands in the same scene after an independent reset. The replay reads only the control targets
and does not write back the measured sequence.

```bash
.venv/bin/python -m "$GEN" --scene "$SCENE" --replay "$OUT/reach/trial_42_passed.npz" --output "$OUT/replay"
```

Deliver the paths of the NPZ and the JSON with the same name, the scene, seed, physics backend, source of the
observations, number of trials, measured contact or end-effector error, and the reasons for failures. Distinguish the
acceptance of the motion from the formal `task.success`. Without a task, the latter is null. A custom plan is
`unscored` by default. It needs a separate acceptance of the motion before you can call it a success. Put only samples
that passed acceptance into the success set. If the user needs a video, render a separate replay of the commands, and
state the camera, the frame rate and whether the success was reproduced.
