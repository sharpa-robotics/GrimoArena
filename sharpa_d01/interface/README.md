# D01 Agent Interface

Control one D01 simulation from your own code. `open_agent` (`local.py`) starts the simulation in the same Python
process and advances it step by step.

It runs on `D01SimulatorInterface` (`simulator_interface.py`) and creates one Arena instance with a single environment.
The chassis stays parked. It does not send commands to a preview that is already running. Policy evaluation does not use
this interface. See the [policy interface](../../sharpa_policy_protocol/README.md).

## Local synchronous control

Use the existing `.venv/bin/python` from the repository root.

```python
from sharpa_d01.interface.local import open_agent
from sharpa_d01.interface.messages import RobotAction

with open_agent("projects/grimo/scenes/T01_return_desk_stationery.json") as agent:
    initial = agent.reset(seed=42)
    q = initial.positions["torso"].copy()
    q[5] += 0.02
    feedback = agent.step(RobotAction(torso=q))
    for _ in range(14):
        feedback = agent.step()
    print(feedback.positions["torso"], agent.get_task_progress())
    print(list(agent.query(["scene_state"])["scene_state"]))
```

- `get_state()` reads the latest joint positions, velocities and forward kinematics (FK) in the chassis frame. Pass
  `include_fk=False` to skip FK. The feedback covers the five motion joint groups and has no chassis data.
- `send_action()` stores a target. `step(action)` submits a target and advances one control period. `step()` keeps the
  target and advances one more step. The five groups are `torso` with 8 joints, `left_arm` and `right_arm` with 7 each,
  and the left and right hands with 22 each. Absolute positions are in radians. Give every joint of a group. A whole
  group may be omitted. The joint order is in [PART_JOINTS](kinematics.py). Actions are checked for dimension and finite
  values, then executed by the Arena control SDK.
- `get_images()` and `get_tactile()` return the latest sample by camera name and fingertip name. Turn on
  `enable_cameras` and `enable_tactile` in `open_agent` to use them.
- `query` accepts `scene_state`, `scene_geometry` and the CPU-only `contact_report`. Simulation ground truth and robot
  observations are provided separately. `reset(seed)` samples again through the normal scene events.
  `get_task_progress()` returns the official stages and result, or `None` without a task.
- The default physics is `mujoco_cpu`. Pass `physics_solver="mujoco_warp"` to change it. The physics backend and the
  Newton state device are two separate settings.

## Automatic generation and replay

See [agentic-trajectory-gen](../../skills/user/agentic-trajectory-gen/SKILL.md). It runs locally on the CPU in a single
environment and sends only robot targets at each frame. The kinematics use the bounded W01 IK. The trajectory and the
official task are judged separately. Trajectories can also be generated without a task.

```bash
OUT="$(mktemp -d /tmp/d01-motion.XXXXXXXX)"
SCENE=projects/grimo/scenes/T01_return_desk_stationery.json
.venv/bin/python -m sharpa_d01.examples.generate_trajectories --scene "$SCENE" \
  --reach 0.06 0 0.04 --side left --count 3 --seed 42 --output "$OUT/batch"
.venv/bin/python -m sharpa_d01.examples.generate_trajectories --scene "$SCENE" \
  --replay "$OUT/batch/trial_42_passed.npz" --output "$OUT/replay"
```

Each trajectory has an NPZ file and a JSON file with the same name. The NPZ stores `targets_rad` and `measured_rad` (N ×
66 each), `joint_names`, `stage`, `time_s`, the position of the index finger's last link, and the contact and travel of
a press. The JSON stores the seed, the checksum of the scene JSON, the goal, the motion result, the optional official
task and the number of audit samples. Motions other than a press have no sliding joint, so their contact and travel
columns are filled with false and 0. A replay submits only the saved joint targets. Use the same USD, robot
configuration and dependency versions, because the scene checksum covers only the JSON.

At every control period, the audit checks `xfrc_applied` and `qfrc_applied` of all rigid bodies and degrees of freedom
in the CPU solver that do not belong to the robot. A nonzero or non-finite value stops the run at once. The audit does
not change the external force arrays or the control built into the robot SDK. Contacts, springs, friction and gravity
are computed by the original physics model. The audit covers the boundaries of completed control steps.
