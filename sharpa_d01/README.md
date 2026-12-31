# Sharpa D01

This package adds the D01 robot to Arena. It provides a floating base, joint-space control, proprioception in a fixed
order, independent reset per environment, and execution and reports through Arena experiments.

Newton runs with **MuJoCo CPU** or **MuJoCo Warp (GPU)**. In the plain demo the main scene uses an **OVRTX** window.
With cameras enabled, the main scene uses a Newton GL window, and OVRTX renders the head and wrist images. Rendering can
also be turned off.

The robot cameras are off by default. `--enable_cameras` turns on the head and wrist cameras together. Tactile sensing
is off by default. `--enable_tactile` turns on sampling and the GUI, and `--viz none` samples without a window. The
parameters are in `tactile/tactile_config.json`. Usage is in [tactile/README.md](tactile/README.md).

The [agent interface](interface/README.md) supports IK for the end effector of the W01 hand and
[automatic generation of manipulation trajectories](../skills/user/agentic-trajectory-gen/SKILL.md). The format of
existing recordings is described in [recording data](recording/README.md). The chassis supports separate planar velocity
control and batched execution on CPU or GPU. See `examples/chassis.py`.

## Structure

| Path | Role |
| --- | --- |
| `config.py` | Reads and checks the robot JSON, reads effort limits and armature from the USD, render configuration |
| `environment.py` / `registration.py` | The registered D01 scene environment. Importing the package does not start the simulation |
| `runtime.py` | Lifecycle without Kit, OVRTX frame checks |
| `experiment_runner.py` | Entry point for policy evaluation. Runs standard Arena YAML files with Arena's cleanup, timing and reports |
| `diagnostics.py` | Environment check after installation |
| `robot/` | Joint and action contract, embodiment, observations, robot reset events. `robot_config.json` holds kp/kd, the initial pose, the simulation step and the solver |
| `camera/` | Mounting and capture of the head and wrist cameras. `head_camera.json` and `wrist_camera.json` hold the mounting pose, intrinsics, distortion and output size |
| `tactile/` | Tactile sensing on ten fingertips. `tactile_config.json` holds the defaults for sampling, calibrated mounting, target selection and the compliant material mode |
| `control/`, `backends/` | Control SDK and chassis control, compatibility handling for the Newton / MuJoCo export |
| `preview/` | Task Preview web page, joint panel, third-person window and task stage display |
| `interface/` | Direct control of the simulation from Python: `open_agent`, `D01SimulatorInterface` |
| `evaluation/` | Conversion between a policy server and the D01 environment, task judgment, per-step state recording |
| `recording/` | Reading and replay of recordings, success check |
| `scene_layout/` | Generation of more layouts of a scene |
| `benchmarks/` | Performance sampling, physics health checks, environment count sweep in subprocesses |
| `examples/` | Examples of whole-body motion, chassis, tactile sensing and generated trajectories. `examples/experiments/` holds experiment configurations that Hydra can override |
| `tests/` | Tests without a simulator, most of which need a CUDA GPU, and bounded native simulation checks |

The default scene is `projects/grimo/scenes/T01_return_desk_stationery.json`. Scene configuration checks and asset
loading are in `scene_builder/`.

### Where to control D01

| Goal | Entry point |
| --- | --- |
| Evaluate a policy (VLA, WAM, RAX, ASPIRE, Direct-RUA) | Implement [`PolicyModel`](../sharpa_policy_protocol/README.md) and serve it with `PolicyServer`. `experiment_runner` connects to it and evaluates in parallel |
| Control one simulation step by step from Python | `sharpa_d01.interface.local.open_agent`, see [agent interface](interface/README.md) |

`open_agent` uses `D01SimulatorInterface`. It supports only one environment and is not used for evaluation.

`assets/` is tracked in Git, and its `.usdc` files use Git LFS. `results/` is ignored by Git. Neither folder is shipped
with the Python package. Observations use the explicit `ALL_JOINTS` order, not the internal order of the USD.

## Scene randomization

The Grimo task files `T*.json` use the USD of a complete room. The per-object fields `enabled`, `visible`,
`collision_enabled` and `visible_in_replay` control loading and display. Randomization is written in the same JSON. With
`placement_mode:"uniform"`, every reset draws a layout from the ranges of the task and draws again when objects overlap
or leave their support surface. Each task sets its own ranges for the robot and the objects. The object list, the lid
that follows its box and the configuration are described in [Grimo scenes](../projects/grimo/README.md).

For the start poses of the tasks in the Grimo room, see
[Grimo task start poses](../projects/grimo/README.md#task-start-poses). Select a scene with `--scene_config`. The demo
entry point supports `--num_envs N`, which copies the same scene N times.

A scene JSON defines the assets, the base layout and `randomization`. If this field is missing or
`randomization.enabled: false` is set, the scene stays fixed during policy execution. To start, select one scene file:

```bash
.venv/bin/python -m sharpa_d01.experiment_runner \
  --experiment_config sharpa_d01/examples/experiments/randomized_scene.yaml \
  --output_dir outputs/sharpa_d01/randomized-example
```

The scene JSON holds the assets, nominal poses, material bindings, Arena support relations and randomization ranges. An
experiment selects a scene only through `environment.scene_config`. This path is relative to the experiment YAML.
Resource paths such as USD, MDL and HDR are relative to the scene JSON. Save a different randomization scheme as another
complete scene JSON. There is no separate randomization file. A scene needs no Python code. `randomization.placement` in
each Grimo task JSON gives the XY and yaw offset ranges of the robot and the objects relative to their base poses.
Offsets are always relative to the configured base pose. The robot keeps the base values of Z, roll and pitch.

If the constraints have no solution, an error is raised. The code does not fall back to a colliding or out-of-range
layout. If the main switch or a placement target is off, that target keeps its configured base pose. The spatial
relation solver does not place it again.

Example of the `randomization` field in a scene:

```json
{
  "enabled": true,
  "seed": 42,
  "min_unique_layouts_per_env": 5,
  "placement": {
    "robot": {
      "offset_x_m": [-0.05, 0.05],
      "offset_y_m": [-0.05, 0.05],
      "yaw_offset_deg": [-10, 10]
    },
    "mug": {"yaw_offset_deg": [-180, 180]}
  },
  "appearance": {
    "mug": {
      "color_rgb": [[0.8, 0.2, 0.2], [0.2, 0.5, 0.8]],
      "roughness": [0.3, 0.8]
    }
  }
}
```

With `placement_mode: "uniform"`, one task JSON can use continuous offsets and discrete initial poses together. The
example below shows such a `randomization` field. Every reset picks one posture of the can with equal probability, then
samples its XY position and heading. Check the height of the lying can with test samples, based on the origin, the
radius and the support surface of that can. The 3 cm in the example only illustrates the configuration.

```json
{
  "enabled": true,
  "seed": 42,
  "placement_mode": "uniform",
  "placement": {
    "can": {"offset_x_m": [-0.05, 0.05], "offset_y_m": [-0.05, 0.05], "yaw_offset_deg": [-30, 30]}
  },
  "pose_groups": {
    "can_posture": {
      "upright": {},
      "sideways": {"can": {"rotation_xyz_deg": [90, 0, 0], "offset_xyz_m": [0, 0, -0.03]}}
    }
  }
}
```

Each group picks one choice per reset. All objects in that choice change together. An empty choice uses the base poses
of the scene. In `uniform` mode, translations (continuous offsets and discrete initial poses) are in meters. x points
forward along the robot's default heading, y points to its left, and z points up. The rotation of a discrete initial
pose is given as extrinsic angles in degrees about these three fixed axes, applied at the object's own origin. If the
robot's default heading is 0, these axes equal the environment axes. One object can combine one continuous offset rule
with a discrete initial pose. One group selects the discrete pose.

To swap the contents of two pen holders, set `follow` in `placement` for the pen and the glue stick to their own
original holders. Then give one group the choices `"original": {}` and
`"swapped": {"pen": {"follow": "glue_holder"}, "glue": {"follow": "pen_holder"}}`. Each object keeps its relative pose
inside its original holder, and translates and rotates with the holder selected in this reset.

A follow rule can also have its own `offset_x_m`, `offset_y_m` and `yaw_offset_deg`. They randomize the object inside
the object it follows, for example food in a pan or a bulb in a box:
`"pan_toast": {"follow": "hanging_frying_pan", "offset_x_m": [-0.035, 0.035], "offset_y_m": [-0.035, 0.035], "yaw_offset_deg": [-180, 180]}`.
X and Y follow the heading of the followed object's nominal pose (its yaw about the environment Z axis). Yaw turns about
the environment Z axis at the follower's own origin. The offsets first apply to the nominal relative pose. The result
then moves with the translation and rotation of the followed object in this reset. A follow rule without ranges draws no
extra samples.

In `uniform` mode, the random stream of each environment depends by default on `seed` and the environment index. With
`"seed_per_env": true`, environment i samples like environment 0 with the seed `seed + i`. A Run with N environments
then has the same initial layouts as N single-environment Runs with consecutive seeds. The evaluation setting uses this
to merge several blocks with the same lighting into one Run.

If 200 consecutive layout samples collide, the objects return to their initial poses in the scene. The robot is sampled
separately and keeps its last start pose. `randomization.nominal_fallback` in `meta.json` is then `true`. `offsets` in
`placement` and in each `pose_groups` entry records the offsets that took effect. A group choice that was not fully
applied is recorded as `choice: null`. `seed` and `draw_index` of each random item still identify the last sample.

An asset with randomized appearance must declare `material_paths` in the scene (for example `["visual"]` for a mug), and
can declare initial `material` values. The binding covers only these named subtrees and does not change the source USD.
Arena Variations update color, roughness and metallic at every effective reset.

MDL resources in `randomization.appearance.<asset>.materials`, and `randomization.light.intensity`,
`randomization.light.color_rgb` and `randomization.light.texture_files`, are build-time Variations. A reset does not
rebuild them. Use a new experiment Run or `num_rebuilds` to switch these resources. Lighting is shared by the whole
scene. An MDL material uses a local `mdl_path`. By the Isaac Lab convention, the material with the same name as the file
is selected. Numeric channel changes are not guaranteed to work on every MDL.

Startup can reset the scene several times. `reset_epoch` therefore identifies a scene reset and is not an episode count.
When the layout pool is used up, Arena solves new layouts synchronously. Measure the callback time on your own scene.

### Different materials per environment

The top-level scene field `env_materials` lists material bindings in environment order. It has one entry per
environment, and the number of entries must equal the number of environments:

```json
{
  "env_materials": [
    {"low_collision_room/Background/desk/Asset/ReviewedVisual/mesh_000": "low_collision_room/EvalSurface/Paint_l000"},
    {}
  ]
}
```

The key is the mesh or material subset to change. The value is a material that already exists in the same environment.
Both are written as `asset_name/relative_path`. Parts that are not listed keep their material, and an empty entry leaves
that environment unchanged. The bindings are written to the OVRTX renderer at startup, persist across resets and do not
affect physics. Condition C of grimo24_v1 uses them to give the layouts of one Run different table colors.

### Material changes on contact

The top-level scene field `contact_materials` declares rules by name. T14 uses a cylinder-shaped detection zone in the
frame of the lamp stand to follow the position of the bulb tip.

```json
{
  "contact_materials": {
    "bulb_lit": {
      "first": "lamp_stand",
      "second": "light_bulb",
      "point_in_cylinder": {
        "center_xy": [-0.00010144, 0.00000080],
        "z_range": [0.0, 0.07754],
        "radius": 0.0115
      },
      "material": "light_bulb/GlobeMaterial",
      "on_contact": {"emissive_color": [7.2, 4.2, 0.27]},
      "release_substeps": 4
    }
  }
}
```

With `point_in_cylinder`, `first` and `second` are names of rigid assets. Every physics substep reads both poses and
checks the point `point_xyz` of `second` (default: its origin) in the local frame of `first`. The cylinder lies along
the local Z axis. Lengths are in meters, and the boundary is inside the zone. The detection zone only reads poses. In
T14 the upper bound matches the bottom face of the socket, and the lower bound reaches the origin of the lamp stand, so
the bulb is still detected while it is screwed in further. Without `point_in_cylinder`, the rule reads the contact pairs
that the solver already has. Each end can be a whole asset name or `asset_name/relative_collider_path`. `material` names
a separate bound material in any scene asset, including the material of a third object. All surfaces bound to it change
together, so a part that needs its own control must have its own material. The numeric channels are `color`,
`roughness`, `metallic` and `emissive_color`. They use the unconnected inputs that the shader supports. Emissive RGB
values can be larger than 1.

`on_contact` is applied when a contact is detected or the point enters the zone. The original values return after
`release_substeps` consecutive physics substeps of separation or outside the zone. The default is 1. `null` keeps the
change until the next reset of this environment.

The code is divided as follows. No package entry point imports the runtime early:

```text
scene_builder/
  config.py       Configuration checks and conversion to ArenaEnvGraphSpec
  builder.py      Construction of USD, collision and lighting
  placement.py    Arena Placement, object and robot constraints
  appearance.py   Arena Variations and explicit material bindings
  snapshot.py     Snapshot of the actual scene
  runtime.py      Queries on the simulation thread and reset requests at episode boundaries
projects/grimo/scenes/             Complete scene JSON files with optional randomization
sharpa_d01/examples/experiments/   Experiment settings, which select a scene with scene_config
sharpa_d01/recording/              Recording format, render settings of the evaluation cameras, offline success check
sharpa_d01/examples/scene_extensions.py  Minimal example of generated layouts and several policies
```

For layouts written by an AI model, use `write_generated_layout(graph, asset_catalog, destination)`. It checks the Arena
graph first. It then maps the graph to a D01 scene JSON, using only the asset catalog that the caller allows. The same
experiment entry point runs the result.

This adapter converts only the scene. The host still selects the task and the embodiment, and no AI code is executed.

A code-as-policy method implements the existing `PolicyBase.get_action`. The `SplitActionPolicy` example assigns
different policies to separate action columns and executes them in the same environment step. Do slow inference in the
outer loop, not in a simulation reset or Stop callback. An outer RSI loop only needs to generate a new configuration,
call `experiment_runner` and compare the output results.

`env.unwrapped.d01_scene_runtime.describe()` returns the actual snapshot.
`request_reset(scene_cfg=..., seed=..., env_ids=...)` only stores a request. A custom host collects it at the episode
boundary with `take_reset_request()`. For a plain reset, call the existing host reset. To change the scene definition or
the seed, close the old environment first, write the new configuration to the experiment input and build again.

| Scope | How RoboDojo does it | D01 interface |
|---|---|---|
| Scene, assets, support relations | Scene configuration and task scripts | JSON + Arena Graph/Placement; existing asset catalog |
| Initial poses of objects and robot | Random sampling per episode | XY/yaw ranges around the base pose, collision check, partial reset |
| Changes of appearance and resources | Material/texture/lighting variants | Numeric materials at reset; build-time variants for MDL/HDR/shared lighting |
| Policies, AI layouts, multiple agents | Task/policy entry points | Graph, PolicyBase and the split action column example |

The table covers scenes, randomization and policy access. RoboDojo's tasks and benchmark results are not ported.

## Before you run

Install Arena and its native Newton / OVRTX dependencies first, as described in the main document of the repository. Run
the commands below from the repository root.

Tactile sensing is a simulation feature. It depends on PyTorch / Newton in the base environment. The shared D01 launcher
loads the installed NVRTC compiler library that matches the CUDA version of PyTorch. Run
`.venv/bin/python -m sharpa_d01.diagnostics` to check CUDA compilation for the simulation without starting a scene. The
OVRTX window needs a usable GPU and a graphical display. `--viz none` creates no window.

By default, the robot is `assets/d01_robot.usdc`, set by `robot_usd` in `robot/robot_config.json`. No environment
variable is needed. Relative asset paths in the configuration are relative to the folder of the JSON file. Absolute
paths also work.

Prepare a custom robot USD yourself. Remove extra scene content, and set the collision shapes and collision exclusions.
The code loads this file directly. It does not create a derived USD, needs no JSON manifest next to the file, and checks
no file hash or version.

You can also override the asset path temporarily:

```bash
export SHARPA_D01_USD="/path/to/your/d01_robot.usdc"
```

Priority, from high to low: `environment.robot_usd` in the experiment configuration or `--robot_usd` on the command
line, then `SHARPA_D01_USD`, then `robot_usd` in the robot JSON. Relative paths in the first two are relative to the
working directory.

Restart the program after you replace the USD. The adapter requires the D01 joint names and types, and the articulation
`/Geometry/north` under the default root. If these change, change the adapter too. Joint effort limits and armature are
read from the USD. kp/kd are read only from `robot_config.json`. The gains in the USD are not read, and Python has no
default gains.

`control.command_delay_s` adds a causal delay to the whole position/velocity/feedforward packet, after native command
processing and before the actuators. Policies, the demo and the local agent share this path. If native processing is
off, the configured delay still applies to position targets.

The delay does not include existing interpolators or the physical response time. A delay that is not a whole number of
control periods uses linear interpolation between neighboring past packets. After startup or a partial reset, the robot
holds the measured pose with zero velocity and zero feedforward until enough history exists. A fault stop does not wait
in the queue.

An empty dictionary or an axis that is not listed means no extra delay. For example,
`"command_delay_s": {"left_arm_joint_2": 0.05}` adds 50 ms.

`control.target_limit_margin_deg` keeps a margin to the limits for the targets of the named joints, before native
trajectory processing. The unit is degrees.

Torso axes with direct drive use the intersection of the USD limits and the SDK motor limits, converted to joint space.
The SDK still does IK and motor protection for the parallel waist axes. The joint limits of the parallel waist are
checked against the USD before IK. In the ABI, the two crank motor limits use the ±180° range of the native protocol. Do
not enter the joint limits of waist pitch/roll there.

The margin can be set for all 66 motion joints. The default JSON sets it to 0 for all of them. For example, neck axis 3
has an SDK upper limit of 50°. With a margin of 5°, its upper target limit is 45°. The CMC joint of the little finger
has a range of only 15°. With a margin of 1° on each side, 13° remain. The margin also applies to Home, so a home target
near a limit moves inward. The parked chassis joints and the wheels are not part of this native motion control path.

This is a static target limit that leaves more room to decelerate. It does not guarantee that a dynamic trajectory never
overshoots, so the native check for positions out of range stays active. Raw commands and real feedback do not change.
The margin affects only the targets sent to the SDK. An axis that is not listed, or a value of zero, means no margin.
This setting takes effect only with `control_processing=true`.

## Scene configuration

The demo, evaluation and diagnostics all read Grimo T01 (`projects/grimo/scenes/T01_return_desk_stationery.json`) by
default. `scene_config_path()` provides the default path. The scene JSON sets the positions. The robot asset, initial
pose and control parameters come from `robot_config.json`.

Pass `--scene_config` to select another Grimo task or a custom scene.

To calibrate trajectories against the real robot, use `--scene_config sharpa_d01/control/fixtures/ground_only.json`. It
contains only the robot and a static ground with its top surface at z=0. Gravity, the floating base and robot
self-collision stay on. The scene loads no room, table or props, so external contacts do not affect kp/kd calibration.
The ground is 8 m × 8 m. Use an environment spacing of at least 10 m for batches of candidates. Calibration runs
directly on native D01 control and the Newton backend.

The robot loader disables the preview ground `Geometry/ground` of the asset in an in-memory session layer. The scene
configuration provides the actual ground, so the same plane is not solved twice for collision. The source USD does not
change.

Edit the JSON and restart to apply a change. You can also copy it and pass the copy with
`--scene_config /path/to/scene.json` on the demo and benchmark commands, or with `environment.scene_config` in the
experiment YAML. Relative asset paths are relative to **the folder of the JSON**. Adjust the paths when you move the
file. You do not need to export the whole scene USD again, and the source USD/USDZ files are not rewritten.

| Field | Meaning |
| --- | --- |
| `assets[].name` | Unique scene key and USD prim name, for example `mug`. It must not repeat a built-in name such as the robot or a camera |
| `assets[].usd_path` | Path of a USD, USDC, USDA or USDZ file |
| `assets[].enabled` | Whether to load this asset. The file of a disabled asset may be missing |
| `assets[].type` | `static`: fixed collision environment. `rigid`: rigid body that moves under forces. `kinematic`: rigid body whose pose is set by the program and that stays fixed under forces (such as the lamp stand in T14). `articulation`: asset with joints, with the articulation root at the asset root. `visual`: visual background without collision. A `rigid` or `kinematic` asset must be a single rigid body at the asset root, or a root prim without a rigid body API |
| `assets[].t_E_O` | Position of the asset origin in the local environment frame, in meters |
| `assets[].q_E_O` | Rotation from the asset frame to the environment frame, as a **wxyz** quaternion. No rotation is `[1, 0, 0, 0]` |
| `assets[].scale` | Positive scale on three axes, default `[1, 1, 1]` |
| `assets[].collision_approximation` | Mesh approximation attribute written to the scene USD: `convexHull`, `boundingCube` or `boundingSphere`. D01 skips the automatic rebuild and imports non-SDF collision meshes declared as `convexHull` as `CONVEX_MESH`. |
| `assets[].mass_kg` | Optional mass override of a dynamic object, in kg. Without it, the value from the USD or from the backend density is kept |
| `assets[].viewer_source_usd` | Default `false`. Accepted on static assets but has no effect. RTX Viewer shows the simulation USD directly |
| `assets[].preserve_lights` | Default `false`. `true` keeps the lights of the asset, also for the sensor cameras |
| `robot` | Optional. Initial pose of the robot base in this scene, `t_E_B` (meters) and `q_E_B` (wxyz). Replaces `initial_state` in `robot_config.json` |
| `light` | `enabled`, `intensity` and RGB `color` of the global DomeLight. Built-in lights of assets without `preserve_lights` get zero intensity at runtime |

D01 uses the native collision detection of MuJoCo-Warp. The robot, the finger pads and the scene assets import their USD
collision shapes one by one. Concave objects such as mugs and bowls can keep their cavity with several convex collision
bodies. A new `static`/`rigid`/`kinematic` asset needs its own collision shapes. Loading rejects assets of these types
without collision shapes, and assets that contain an articulation but do not use the type `articulation`. `visual` needs
no collision shapes, and disables existing collision and rigid bodies.

The default initial base position of the robot is `[-0.05, 0, 0.002]` m, facing +X. The `robot` field of a scene JSON
can override it for one scene. The robot and the scene assets keep their original size. Every reset restores the initial
position, orientation and zero velocity of the objects. You can reset selected environments only.

`d01_execution.json` in the experiment output contains the resolved absolute paths and a snapshot of the scene
parameters. Adding an object to the simulation does not add a grasp policy. The next section describes the success
conditions of a task.

### Task success

Besides `id` and `name`, `task` in a task JSON can have `episode_length_s` (default 120 seconds) and `success`. In a
policy evaluation, time starts after the episode reset. The episode succeeds and ends early once the condition holds for
`hold_s` seconds in a row (default 1 second). It fails on timeout. The report gives the success rate.

`success.all_of` lists the conditions that must hold together. Nodes can combine `all_of`, `any_of` and `not`.
`{"at_least": n, "of": [...]}` means that at least n of them hold (for example, two of three bottles are in place). A
leaf `predicate` calls an Arena predicate function directly, with the same arguments as the function signature:
`object_in_target_aabb`, `lateral_in_proximity`, `depth_in_range`, `tilt_axis_aligned`, `velocity_below_threshold`,
`objects_in_proximity`, `is_away_from_rest_openness` (joints are given as `asset_cfg: {"name", "joint_names"}`). Two
more come from D01. `point_in_box` checks a point of the subject against a box in the root frame of the receiver, and
consists of three `depth_in_range` checks. `joint_position_in_range` reads the raw joint position without normalizing it
by the limits, which suits revolute joints without limits that can add up full turns. Objects listed in `settled` must
also have a linear speed below `max_speed_mps` (default 0.05 m/s). Static furniture (`static`) and articulations can be
receivers. `object_in_target_aabb` supports only rigid bodies and static furniture.

`success.milestones` lists the intermediate stages in order. Each entry is `{"name", "hold_s", "all_of"}` and can add
`"scored": false`. `name` is in English snake_case and must not be `success`, which is the stage name of the final
condition. The stages are locked in order, each after it holds for `hold_s` seconds in a row. This is the ordered
`predicate_sequence` of Arena's `CompletionCriteria`. Only stages with `"required": true` belong to the success
condition: the final condition counts only after they are reached in order. In T19, for example, the scissors must first
be taken out, opened and closed again. Stages with `"required": false` never delay or prevent success. If no stage in a
file has the field `required`, all its stages are required.

The stages also give a stage score. Success scores 1. A failed episode shares 0.5 equally among the scored stages and
gets the part of the completed ones, for example 0.25 for each of two scored stages. A stage with `"scored": false`
gives no score. `progress.overall_score` of Arena in the evaluation record is this score, and `progress.events` records
the step at which each stage was completed. Besides the success rate, `projects.grimo.evaluation.grimo_report` reports
the average stage score and the completion rate of every stage (stage funnel).

A stage looks only at object and joint states, not at which hand the robot uses. Every demonstration of a task must pass
all stages in order. The initial state must not satisfy any stage.

T01–T24 all have success conditions and intermediate stages. The offline check counts time from the first frame of the
trajectory and restores the state frame by frame with the recorded control step. It does not step physics again. The
rules and the time limit come from the recorded snapshot. If the snapshot has none, the current task JSON is used. As in
a policy evaluation, reaching the goal after the time limit counts as a timeout:

```bash
.venv/bin/python -m sharpa_d01.recording.check_success <recording_dir>... --output check.json
```

For each recording, the output gives the time of the first success, the stage score and the completion time of each
stage. Without success, it lists the conditions that still do not hold at the end of the judgment window. It warns if
the whole final condition or any intermediate stage already holds in the first frame. The original success flag of a
recording is kept only for reference. For an example of a policy evaluation, see
`projects/grimo/evaluation/grimo_task_eval.yaml`.

## Robot parameters

The default is `robot/robot_config.json` in this package, independent of the launch directory. You can edit it directly,
or copy it and pass the copy with `--robot_config /path/to/robot.json` on the demo and benchmark commands, or with
`environment.robot_config` in the experiment YAML. A relative custom path is relative to the launch directory.

| JSON field | Meaning |
| --- | --- |
| `robot_usd` | Path of the robot USD. A relative path is relative to the folder of this JSON |
| `control.kp` / `control.kd` | PD gains of each joint by full joint name. All 79 joints are required. Zero is a valid value |
| `control.effort_limit` | Fills in the maximum force/torque only where the USD has **none**. A value set in the USD always wins, including zero and explicit infinity |
| `control.command_delay_s` | Extra command delay by full joint name, in seconds, range 0–1. Only the first 66 motion joints are supported. A joint that is not listed has 0 |
| `initial_state.t_E_B` | Position of the base origin in the local environment frame, in meters |
| `initial_state.q_E_B` | Rotation from the base to the environment frame, unit quaternion in wxyz order |
| `initial_state.joint_pos` | Initial position of each joint: radians for revolute joints, meters for sliding joints |
| `physics` | Simulation step, control decimation, collision gap, solver iterations and capacity |

The defaults are `physics.dt=1/240` and `physics.decimation=8`. Physics runs at 240 Hz. Each `env.step()` advances 8
physics steps, about 33.33 ms, so the outer control rate is 30 Hz. To run at 1:1 with wall-clock time, the host loop
must also be scheduled with a period of about 33.33 ms. The configuration itself does not limit the speed.

`q_E_B` in the JSON is always wxyz (no rotation is `[1, 0, 0, 0]`). The adapter converts it to xyzw for Isaac Lab.

kp/kd are in Nm/rad and Nm·s/rad for revolute joints, and in N/m and N·s/m for sliding joints. Effort limits are in Nm
and N.

A missing kp/kd, a misspelled joint name, a repeated JSON key or an invalid number raises an error. An effort limit that
is set in neither the USD nor the JSON also raises an error. The default JSON keeps a fill-in value of 10 Nm only for
`JT16_steer_joint`, which has no limit in the source USD.

The USD provides mass, inertia and armature. Calibration against the real robot keeps the whole USD file and the
armature fixed. The stiffness/damping of a USD Drive correspond to kp/kd, but the adapter always uses the values in the
JSON. The code does not rewrite the source USD.

`control.friction` and `control.viscous_friction` are optional mappings by full joint name. They are passed to the
in-memory actuators only when the robot loads. The first is the dry friction limit of Newton/MJWarp (Nm for revolute
axes, N for sliding axes). The second is passive viscous damping, independent of the control kd (Nm·s/rad or N·s/m).
Joints that are not listed keep the imported result, and an explicit zero disables that part. Only finite, nonnegative
numbers are accepted. The backend does not support separate dynamic friction or a static/dynamic friction ratio, so
there is no option that would be ignored silently. Do not compensate a curve error by changing the USD or the armature.
Check the effect of a parameter with a runtime readback and a comparison on complete replays and motions. The timing and
amplitude of the demo motion, the number of environments, the number of steps, the output folder and the viewer window
have their own options. The head and wrist cameras are off by default.

## Single-environment interface and physics backends

The [agent guide](interface/README.md) shows the synchronous use of `open_agent`. To generate trajectories, run
`.venv/bin/python -m sharpa_d01.examples.generate_trajectories`. It takes an action and a scene directly and needs no
formal task.

Task Preview and the local Python agent share `D01SimulatorInterface` (`interface/simulator_interface.py`). Each start
creates its own Arena environment, and one control loop drives one environment. The preview prepares actions with the
same interface, and Arena advances the simulation. An agent calls `step()` directly, and each call advances one control
period.

| Command line | Configuration field `physics.solver` | Use |
|---|---|---|
| `--physics gpu` | `mujoco_warp` | Default for policy evaluation and interactive demos with several environments. Supports one or more environments |
| `--physics cpu` | `mujoco_cpu` | Default for Task Preview and the local agent with one environment. Uses the CPU control SDK and turns off the physics CUDA Graph |

`--physics-solver` or `--physics_solver` with the full name from the configuration field also works. The command line
takes priority over the robot JSON. The physics backend and the state device are configured separately. With the CPU
solver, the Newton state and OVRTX can still use CUDA. Both backends keep the 240 Hz physics step and the 30 Hz control
period.

Start a local agent with `open_agent(scene)`. The default is CPU. Pass `physics_solver="mujoco_warp"` to select the GPU.
If you pass a custom `robot_config`, its solver is used. An explicit `physics_solver` has the highest priority. Targets
are submitted per body part, in radians. `PART_JOINTS` gives the joint order of each part. Parts that are left out keep
their target. A formal task is judged with the time limit in the scene, and the result is kept until an explicit reset.

```python
from sharpa_d01.interface.local import open_agent
from sharpa_d01.interface.messages import RobotAction

with open_agent("projects/grimo/scenes/T01_return_desk_stationery.json") as agent:
    torso = agent.get_state().positions["torso"].copy()
    torso[5] += 0.02
    agent.send_action(RobotAction(torso=torso))
    for _ in range(12):
        state = agent.step()
    print(state.positions["torso"], agent.get_task_progress())
    agent.reset()
```

### Interface contract

This is the contract of `agent.interface` (`D01SimulatorInterface`). To create the environment yourself, first create a
D01 environment with `num_envs=1` and call `env.reset()`. Then construct `D01SimulatorInterface(env)` in the thread that
owns the simulation. The environment ID is always the integer `0`.

- `get_states()` returns positions and velocities of both arms (7 axes each), the torso (8 axes) and both hands (22 axes
  each). `PART_JOINTS` gives the joint order, which does not depend on the internal order of the articulation. Snapshots
  are immutable, and repeated reads in one step reuse the same snapshot. Measurements that are unavailable or not finite
  are `None`.
- The hold targets start from the measured positions at the first connection and at every reset. Parts submitted with
  `send_targets()` or `send_joint_positions()` replace their hold targets, and the other parts keep holding. The target
  velocity of the four wheels is zero, and `chassis` accepts only zero velocity. Targets change only after the whole
  submission passes the checks. With native processing on, the native SDK handles motion targets out of range with its
  limits and jump protection. With it off, targets are clipped to the USD limits.
- `step()` advances one outer control step and returns the targets that were executed. `sim_step` is Arena's
  `common_step_counter`. The default control rate is 30 Hz, with 8 physics steps of 1/240 s per step. A reset increases
  the episode and does not clear the step number.
- If native control or chassis protection triggers, `step()` raises `ControlFaultError` and keeps the current episode.
  Call `reset()` explicitly to recover. The latest control data is written to `outputs/sharpa_d01/control_faults/`, and
  the log gives the NPZ path.
- With scene cameras on, `get_images()` returns HWC RGB uint8 snapshots of head_left / head_right / wrist_left /
  wrist_right, as present in the scene. It does not trigger rendering. Without cameras, `descriptor.cameras=()`.
  `get_tactile()` reads the tactile cache of the completed step and does not advance the simulation.
- `build_step_actions()` returns a `[1, 79]` float32 action tensor and the targets of each part, for callers whose
  environment is advanced by Arena (such as Task Preview).

## Demo and standard experiments

The demo runs through the Arena experiment runner and collects no performance data:

```bash
.venv/bin/python -m sharpa_d01.examples.demo --viz ovrtx --num_envs 2 --steps 1000
```

By default, the demo uses the full thumbs-up target (`--hand_scale 1.0`). The MCP/PIP/DIP joints of all four fingers
flex. Use `--hand_scale 0.5` to compare with half the amplitude, which gives a half-closed hand. This option scales only
the hand angles and does not change the torso and arm targets. The hand joint order and the unit (radians) are the same
as in the Platform / MuJoCo interfaces, and the flexion direction is not inverted. How far the fist closes still depends
on the self-collision settings of the external USD. The performance benchmark entry point uses a default amplitude of
50%.

Add `--enable_cameras` to the same command to turn on the head and wrist cameras. `--viz ovrtx` shows a preview, and
`--viz none` captures images without a window:

```bash
.venv/bin/python -m sharpa_d01.examples.demo --viz ovrtx --num_envs 2 --steps 1000 --enable_cameras
```

The viewer shows four separate image windows: `head_camera_left`, `head_camera_right`, `wrist_camera_left` and
`wrist_camera_right`. `Cameras > Robot` in the sidebar switches the robot number. For interactive speed, the head images
are 480×360 and the wrist images are 480×480. By default, the cameras capture 30 sets of four images per simulation
second (`--camera_fps 30`), and the viewer shows only the latest cached set. Hiding a camera window does not stop
sampling. Camera parameters, image sizes and the parent links are in `head_camera.json` and `wrist_camera.json`.

RTX Viewer with the default `--preview full` uses materials rebuilt by Newton, so its colors differ from the camera
images. If the third-person view must look like the head camera, use `--preview third_person`. It places an OVRTX RGB
camera at `viewer.eye` of the scene JSON, looking at `viewer.lookat` (horizontal field of view 70°, resolution equal to
the window size). The camera uses the same renderer and configuration as the robot cameras, and its image of env 0 fills
the window. This camera renders only when the window refreshes (`--preview_fps`, default 15). It is not part of the
observations or the recording. In the window, left drag orbits around the look-at point, right or middle drag pans, the
wheel zooms, and `R` returns to the view configured in the scene. As in MuJoCo, `Ctrl` + right drag pulls the rigid body
under the cursor with a spring force (Newton dragging, acceleration limit 5 g). While you drag, the image shows a line
from the grabbed point to the cursor target with the spring force in N. The line gets redder as the force approaches the
limit. Release the button to let go. `Backspace` resets the scene through the normal environment reset at the end of the
current control step. The WASD keys do not move the camera.

```bash
.venv/bin/python -m sharpa_d01.examples.demo --viz ovrtx --num_envs 1 --preview third_person \
  --scene_config projects/grimo/scenes/T15_grind_pepper_into_pan.json
```

To switch between Grimo tasks, run the Task Preview web page. `http://127.0.0.1:8790` lists T01–T24 with the dynamic and
static objects of each task. The page is in English by default and can switch to Chinese with the language buttons at
the top right. Expand the task list and click a task to see its configuration. Double-click it or click "Load in
preview" to stop the current preview and load that task (about 30–60 seconds). The robot in this preview starts from the
Home pose (its targets are in `robot/home.json`).

"Joint control" on the right shows a 3D model of D01. Its pose comes from the simulated link poses of the same step as
the measured angles. Click a part to find its joint, or choose among 66 joints in six groups. Left drag rotates, the
wheel or a two-finger gesture zooms, and right drag or `Shift` drag pans. The button at the top right expands or
restores the view, and `Esc` collapses it. In a browser without WebGL 2, the groups and sliders still work.

While you drag a slider, the target angle changes at once, and the measured angle and the model follow the simulation.
The joints use the speed limits of the Home task (0.5 rad/s for torso and neck, 1 rad/s for arms and hands). You can
send all joints or one group back to Home. After a `Backspace` reset the robot also returns to Home. For a single scene,
`demo --joint_panel_port 8791` gives the same behavior. The panel interface is `GET /state`, `POST /targets`
(`{"positions": {joint_name: radians}}`) and `POST /home`. Usage is in the
[preview-d01-tasks skill](../skills/user/preview-d01-tasks/SKILL.md).

```bash
.venv/bin/python -m sharpa_d01.preview.task_preview --scene T16_tongs_food_to_pot.json
```

To preview a custom D01 scene, use `--scene_config` instead of `--scene`. The page then lists only the given JSON. The
Home start, the joint panel and mouse dragging stay available. The scene may have no `task`. The `viewer` of the scene
is used if present. Otherwise the view is from above and behind the robot. Press `C` in the window to switch the
collision wireframe.

```bash
.venv/bin/python -m sharpa_d01.preview.task_preview --scene_config path/to/scene.json
```

Task Preview uses CPU physics and Full quality by default. Start with `--physics gpu` for GPU physics, or select CPU /
GPU under `Physics` in the top bar of the page or `Physics (resets)` in the simulation sidebar. Changing the backend
closes the old simulation and restarts the same scene. The applied randomization settings and the current quality are
kept. The pose and the task progress are reset. Selecting the current backend again does not reset anything. The change
lasts only for this preview session.

By default, the preview follows the wall clock with a period of `env.step_dt`. The default target for D01 is 30 control
steps per second, each with 8 physics steps of 1/240 s. If the machine is too slow, the actual speed is shown and all
physics steps are kept. `--preview_fps` limits only the refresh rate of the window, default 30. `--no-realtime` turns
off only the synchronization with the wall clock.

Press `Q`, click a quality button in `CONTROLS` of the simulation window, or use `Rendering` in the top bar of the page
to change the third-person quality. The camera can pause briefly. The view, robot pose, task progress and random layout
are kept. Both levels use the same physics and control parameters. Evaluation keeps its own configuration.

| Startup option | Image |
|---|---|
| `--render-quality full` (default) | Full uses the original OVRTX quality and synchronous rendering. It keeps details such as metal reflections. The step rate can be below 30 Hz |
| `--render-quality performance` | Performance uses asynchronous rendering, DLSS Performance and two light bounces. The image can be one frame late |

After [author-environment](../skills/developer/author-environment/SKILL.md) creates or changes a D01 scene, task,
success condition or randomization, it starts this preview with the final JSON by default. Click **Open web panel** at
the bottom of `CONTROLS` in the top left of the simulation window to open the page of this instance in the default
browser. The view and the task progress do not change. The button shows the actual page address. It is hidden when
`demo` runs on its own. Add `/?lang=zh` to the page address to open it in Chinese.

The window controls are listed only in the top left of the simulation. `Sim … Hz` to the right of `CONTROLS` shows the
number of control steps completed per second over about the last second, or `--` if there are too few samples. The left
side of the page shows the task name as a large title, followed by the task instruction, the stages and success
judgment, and the randomization settings. The right side has the joint control. Expand "Scene objects" to search objects
by name. For a task with `task.success`, the panel shows the instruction, the condition of each step, the number of
consecutive steps it has held, the stage score and the success state. Expand a condition to see its parameters. `H`
shows or hides the panel in the top left. `C` cycles the collision wireframe (off, scene, scene and robot). The preview
judges continuously from the first control step and has no episode time limit. Each stage still has to hold for
`hold_s`, and success is kept until a reset. Formal evaluation and trajectory replay keep using `episode_length_s` of
the task.

On the page you can turn randomization on or off, change the seed, and change the X/Y offset and yaw ranges of the
configured targets. Applying a change checks and reloads a temporary JSON. Restoring reloads the source file. Position
ranges are shown in centimeters, and initial environment coordinates in meters. `Backspace` or a reset on the page
samples again with the current configuration. Expand the settings of discrete poses, appearance and lighting to see
them.

`i18n/<same_file_name>.json` next to the scene JSON can provide translations for the preview, for example
`{"zh": {"Move the toy.": "<translated text>"}}`. The page looks up the task name, instruction and stage names in the
selected language. Without a translation, the original text is shown. The formal task and the policy instruction do not
change.

No window, four OVRTX cameras, Newton + MuJoCo Warp:

```bash
.venv/bin/python -m sharpa_d01.examples.demo \
  --viz none --enable_cameras --camera_fps 30 --num_envs 4 --steps 2000
```

If you run `experiment_runner` directly, set `environment.enable_cameras: true`, `environment.camera_fps: 30`,
`environment.camera_output_device: gpu` and `environment.render.backend: none` in the YAML. `render.backend` controls
only the window. The robot cameras always use OVRTX. The camera rate must be greater than zero and not higher than the
control rate.

Sampling follows simulation time and is not limited by wall-clock time. With the default 30 Hz control loop, a 30 Hz
camera captures at every control step. If the rates differ, captures happen at control boundaries. For example, with a
100 Hz control loop, each step advances 10 ms, and a 30 Hz camera captures at 40, 70, 100, 140 ms and so on. The
long-term average is 30 Hz, the error is less than one control step, and drift does not accumulate. After initialization
and after a reset, one extra set is captured so that no old image is used across a reset. A reset of some environments
refreshes the whole image batch.

With cameras on, `observation["cameras"]` contains a `[num_envs, H, W, 3]` uint8 RGB tensor for each of the four camera
names, and `[num_envs, 1]` tensors `frame_id` (int64 batch number) and `timestamp` (float64 global simulation seconds).
A control step without a new frame reuses the cache and does not trigger rendering. By default the tensors are on the
GPU. `--camera_output_device cpu` copies them to the CPU at each new sample, and the copy counts as capture time.
`proprio` is still updated at every control step.

A standard experiment without rendering:

```bash
.venv/bin/python -m sharpa_d01.experiment_runner \
  --experiment_config sharpa_d01/examples/experiments/whole_body.yaml \
  --output_dir outputs/sharpa_d01/my-experiment \
  runs.motion.rollout_limit.num_steps=1000 \
  runs.motion.num_rebuilds=2
```

The output folder must not exist or must be empty. The output contains `arena_experiment_result.json`, the Arena timing
files, `index.html`, and `d01_execution.json` with the final configuration, the USD path, the robot JSON path and a
snapshot of the parameters.

NoTask has no termination condition, so it needs `rollout_limit.num_steps`. "completed" in the report means that the run
finished. It is not a success rate for grasping or placing. A failure stops the experiment by default. Only
`--continue_on_error` continues with the next Run, and the final exit code is still nonzero.

The general Arena CLI starts Kit, so this package has its own thin entry point. The experiment logic of Arena is
unchanged.

Common YAML fields and their Hydra overrides:

```yaml
runs:
  motion:
    environment:
      type: sharpa_d01
      robot_usd: /path/to/your/d01_robot.usdc
      robot_config: /path/to/your/robot_config.json  # Without it, the configuration in the package is used
      scene_config: /path/to/your/scene_config.json  # Without it, the default scene is used
      enable_cameras: false
      render:
        backend: ovrtx  # or none
        width: 1920
        height: 1080
    policy:
      type: sharpa_d01_whole_body_motion
      transition: 4.0
      hold: 2.0
      settle: 2.0
      hand_scale: 1.0
      stagger: false
    environment_builder:
      num_envs: 2
      env_spacing: 10.0
      solve_relations: false
      presets: NEWTON  # Typed Arena YAML uses the enum name
    rollout_limit:
      num_steps: 1000
```

Other policies can be connected with a registered name or a class path in Arena's `policy.type`. They must follow the
action and observation contract below.

To use D01 in your own task, call `register_components()` in the native runtime and combine `D01Embodiment` with Arena's
Scene, Task and ArenaEnvBuilder. The table and the demo trajectory are not part of the robot core. To create the robot
directly, use `D01Embodiment(usd_path, robot_config=load_robot_config("/path/to/robot.json"))`. In a custom scene, pass
`physics` of the same configuration to `configure_simulation`. Control gains, the physics step and the decimation are
set only in the robot JSON.

## Control and observation contract

- The action has shape `[num_envs, 79]`. The first 75 values are **absolute position targets** in the order of
  `POSITION_JOINTS`. The last 4 are wheel speeds in the order of `WHEEL_JOINTS`. No default pose offset is added, and
  the input is not scaled.
- In the position part, the 4 sliding joints of the chassis use meters and all others use radians. Wheel speeds use
  radians/second. `ACTION_NAMES` and `ACTION_UNITS` in `robot/joints.py` list names and units.
- `observation['proprio']` has shape `[num_envs, 158]`: 79 joint positions in the order of `ALL_JOINTS`, then 79 joint
  velocities in the same order. Sliding joints use meters and meters/second, all others radians and radians/second.
  Observation noise is off.
- The root position in the default JSON is `(-0.05, 0, 0.002)` in local environment coordinates. The initial joint
  positions are zero, and the base is not fixed.
- A reset restores only the root state and joint states of `robot` in the selected environments. Other robots and
  environment instances are not affected. The demo trajectory uses the episode clock of each environment.
- The default PD is an implicit joint-space PD, set by the exact joint names in the JSON. It is not a copy of the
  coupled motor controller of the real robot.

To tune kp/kd, edit only the JSON. Replacing the USD does not change them. Your USD defines the collision shapes and
self-collision exclusions. In the export, a mesh whose convex hull is smaller than `1e-12 m³`, or that has no 3D convex
hull, uses a box proxy. If collision is enabled on that mesh, MuJoCo-Warp computes contacts with the compiled proxy.

### Native position command processing

The defaults are `control_processing=true`, `control_backend=cuda` and `control_command_guard=false`. In this section,
Platform means the control software of the real D01. `control_command_guard` is a startup option. For the torso and both
arms, it controls catch-up after target jumps, Hold and the transition planning that they trigger. It also controls the
protection against tracking error between reference and feedback position for all joints of both arms (`0x80000009`). It
is off by default. An arm that cannot follow its reference because of delay or a blocked contact then does not stop for
this position error alone. Other faults can still stop it.

New targets still pass input angle limits, normal interpolation, the parallel waist conversion, motor output limits, and
the protection against feedback out of range, overspeed and non-finite numbers. The normal interpolation reference of
both arms matches Platform. If an intermediate position briefly leaves the joint limits, it is not clipped, and this
alone does not trigger `0x80000008`. This rule does not depend on the option. The transition reference of catch-up and
takeover is still checked against the absolute angle limits, and the measured position is still checked against a range
with tolerance.

Hand processing does not depend on this option. If the option is on, the per-step thresholds, catch-up, Hold and arm
tracking error thresholds of the Platform parameters apply. If it is off, the SDK is created with a zero step size and a
zero tracking error threshold, which ABI 1 supports, to disable these checks. The packaged parameters and other limits
do not change. The option cannot change while the program runs. Restart to change it. It affects only the SDK processor
in Arena, not the Platform plugin of the real robot.

`control_processing=false` turns off the whole native processor, and `control_command_guard` then has no effect.

Policies support several environments. The local agent and Task Preview use one environment. Both call the processor
once per `env.step()` for the whole batch, in `process_actions()` of D01's own action term. The SDK advances by the
simulation time of the step and does not read the wall clock. The numerical base is 1 ms. For example, a 60 Hz outer
interval has 16, 17 and 17 substeps in turn, and each environment accumulates its own remainder.

The default is the optimized interval path. For normal interpolation, it first bounds the curve with its Bézier control
points. This proves that the whole position segment, and the tracking error if that check is on, stays within the limits
and does not converge early. It then computes only the states at the end and at the previous substep. The latter keeps
the handover velocity. Near the end of a segment, when safety cannot be proven, during catch-up and on direction
changes, the light trajectory substeps and the checks of the intermediate reference are kept. Feedback checks, target
acceptance and dynamics feedforward run once per interval. If the waist motor reference does not change, its coordinate
conversion is reused.

CUDA starts one processing kernel per outer step. All entry points share this path. The outer simulation period can be 1
ms to 1 s. If the wall-clock rate drops to 1 FPS with `env.step_dt=1/60`, each step still advances only 1/60 second of
simulation time. One second of control is not made up.

A new command is accepted once, at the start of the interval. The input period estimate and the catch-up time use its
original simulation timestamp, so one command never counts as several arrivals. The timestamp of the next interval must
equal the end time of the previous one. It can start again after a reset.

The substeps keep the measured feedback and base pose of the current step. `Processor(..., optimized=False)` keeps the
complete 1 ms loop as a numerical reference. The default optimized path also contains the handover braking described
below. This does not raise the rate of physics feedback or whole-body control (WBC) commands, and it does not restore
intermediate targets that the caller dropped. It is not a 1 kHz physical closed loop.

Only the first 66 motion joints are processed. The other 13 dimensions use the plain action path. The simulation step,
decimation and KP/KD do not change.

The source code of the libraries is not in this repository. Arena ships only four shared libraries in
`control/native_sdk/` (joint control and chassis control, each for CPU and CUDA), a thin Python binding, the HA1.2
parameters (`ha12.json`, `chassis_ha12.json`) and two source manifests.

The shared libraries and parameters are for noncommercial use only, under
[PolyForm Noncommercial 1.0.0](control/native_sdk/LICENSE.md). The Python binding is Apache 2.0. If a file is missing,
the ABI does not match or a resource hash changed, startup raises an error. The wheel contains these resources and has a
Linux platform tag.

```bash
# CPU reference backend
.venv/bin/python -m sharpa_d01.examples.demo --viz none --control_backend cpu
# Turn native processing off explicitly
.venv/bin/python -m sharpa_d01.examples.demo --viz none --no-control_processing
# Override in a standard experiment: runs.motion.environment.control_processing=false

# Turn on catch-up, Hold and arm tracking error protection (off by default); the benchmark has the same option
.venv/bin/python -m sharpa_d01.examples.demo --viz none --control_command_guard
# Turn off catch-up, Hold and arm tracking error protection explicitly, and keep the other SDK processing
.venv/bin/python -m sharpa_d01.examples.demo --viz none --no-control_command_guard
# Override in a standard experiment: runs.motion.environment.control_command_guard=true
```

In an experiment YAML, set `control_command_guard: true` or `false` under `environment` of the run. Recording snapshots
and benchmark reports record this setting. In the Python binding it is `Processor(..., command_guard=False)`, also off
by default.

For both arms, the SDK provides target acceptance, predictive quintic interpolation, separate smooth transitions,
feedback protection, differential mapping and UDP quantization. For the torso, it provides IK/FK of the parallel waist,
protection in motor space and quantization to encoder counts. For the hands, it provides tracking of the latest target
and a step limit with a common ratio.

In CSP position control, the torso sends only position counts, and its velocity and feedforward are zero. MIT gravity
compensation for the torso is not included. The jump acceptance, catch-up, Hold, takeover transition and arm tracking
error protection described below are active only with `control_command_guard=true`.

Algorithm history and faults are stored per environment. Hold, catch-up, normal limits and a rejected waist target do
not end the episode. A latched algorithm fault outputs a finite hold reference. In a general Arena environment,
`d01_control_fault` ends that environment. `D01SimulatorInterface` instead latches the fault and pauses stepping until
an explicit reset, so the fault state is kept. A partial reset clears the history, velocity and feedforward of that
environment.

For normal command streams of both arms, the last accepted target is the reference for jump and Hold recovery checks, as
in Platform. The interpolation output does not replace this reference, so the lag during catch-up is not mistaken for a
new jump.

The nominal input period of the torso and both arms is computed from `env.step_dt` at initialization. If needed, the
maximum segment period is raised to fit this input period. The file keeps Platform's base value of 20 ms, which still
applies if you use the original single-step interface of the SDK. The computed value changes only the input timing. It
does not relax speed, acceleration or protection thresholds with the actual FPS.

In the default simulation path, the catch-up allowance uses the simulation time between two valid commands of the same
body part. The first command uses the current `env.step_dt`. The 20 ms interval limit of the real robot does not apply.
Without a new command, nothing is accepted again. The jump threshold, the step limit per accepted command, Hold and the
trajectory speed/acceleration protection still apply. The reference path with `optimized=False` keeps the 20 ms catch-up
interval limit of the real robot, so the two paths do not have to give the same output during catch-up at low rates.

The control limits in `control/native_sdk/ha12.json` are the Platform HA1.2 values. The Hold thresholds are
`[6, 6, 12, 12, 12, 15, 15, 15]` degrees for the torso and `[20, 20, 20, 20, 30, 30, 30]` degrees for each arm. The
normal jump thresholds and catch-up speed limits match Platform.

Normal interpolation is limited to 10 rad/s and 30 rad/s² for both arms, and to 60°/s and 120°/s² for the torso. The
position tracking error threshold of both arms is 0.3491 rad for the first four axes and 0.6982 rad for the last three.
It is checked only with `control_command_guard=true`. When it is on, a deviation between reference and feedback above
this threshold, for example because of a blocking contact, latches a fault (a general environment ends,
`D01SimulatorInterface` pauses). Sending new targets does not clear it. Reset to continue.

The simulation interval path has one explicit adaptation. The speed of normal interpolation can be above the takeover
limit of the catch-up planner. In that case the motion state is kept and braked with the catch-up acceleration limit
until the speed allows a takeover. The original planner then starts. During braking, position and tracking error are
still checked in every substep. If motion within the limits is impossible, a fault is triggered. The speed is never set
to zero at once.

The complete substep reference path keeps Platform's behavior of rejecting the takeover, so the two paths do not have to
give the same output in such cases.

Target margins, explicit command delays and the physical PD parameters are independent of these control settings. If you
change the packaged parameters, also update the SHA-256 of the file in `manifest.json`. The change takes effect after a
restart.

Initialization reads only the joint frames, topology, mass, center of mass, full inertia tensor and physical limits of
the USD that is used, and converts them to SI. The exported limits are not rounded. Gravity comes from the current
simulation configuration, and the current base pose gives its direction for both arms at runtime. The fixed hand load
uses the HA1.2 parameters. The fixed hand mount in the USD defines the load frame, and the mass of the USD hand subtree
is not added again.

The SDK does not compute PD. The implicit actuators of Newton/MuJoCo Warp do. The SDK writes only the feedforward of the
position control path. The effort limit of a joint limits the PD force of the backend. The added feedforward is written
to `joint_f` and is not clipped by this PD limit. Do not read this value as a common limit for the sum of PD and
feedforward. The SDK applies the original feedforward limit in motor space and then maps it back. The internal results
are available as `processor.position/velocity/feedforward/status` of the action term. The layout of observations and
recordings does not change.

```bash
.venv/bin/python -m pytest -q sharpa_d01/tests/test_control_sdk.py
.venv/bin/python -m pytest -q sharpa_d01/tests/test_control_clock.py
.venv/bin/python -m sharpa_d01.tests.control_runtime_checks --outer_hz 10
.venv/bin/python -m sharpa_d01.tests.control_runtime_checks
.venv/bin/python -m sharpa_d01.tests.control_runtime_checks --num_envs 1
.venv/bin/python -m sharpa_d01.tests.control_runtime_checks --control_backend cpu
.venv/bin/python -m sharpa_d01.tests.control_runtime_checks --control_command_guard
.venv/bin/python -m sharpa_d01.tests.control_runtime_checks --no-control_processing
```

## Benchmark and checks

An AI agent that records D01 performance results, compares existing results or writes a report should first use the
[run-performance-benchmark](../skills/developer/run-performance-benchmark/SKILL.md) skill. The user decides the test
parameters. The skill only asks to record the parameters that took effect, and to use the metrics and the result format
of the [output protocol](../skills/developer/run-performance-benchmark/references/protocol.md). The
[D01 field description](../skills/developer/run-performance-benchmark/references/d01-runners.md) explains the output.
The original JSON of the runner is kept, and the skill adds a parameter snapshot and a report. There are no default
levels, fixed test combinations or required parameters.

The camera benchmark uses a light test policy. At each control step it reads proprio and four RGB images, slightly
changes the amplitude of an existing motion based on the state and the mean image brightness, and outputs an action. It
needs no trained model and does not represent the inference cost of a real model. The camera benchmark requires
`--viz none`. The commands below create no main scene window and no camera preview window:

```bash
# One setting: physics + camera sampling + test policy, camera 30 Hz and control 30 Hz by default
.venv/bin/python -m sharpa_d01.benchmarks.run \
  --viz none --enable_cameras --camera_fps 30 --num_envs 4 \
  --warmup 200 --steps 2000 --output outputs/sharpa_d01/camera-4.json

# Sweep of the parallel capacity: one process per setting, stops after a failure or timeout
.venv/bin/python -m sharpa_d01.benchmarks.sweep \
  --viz none --enable_cameras --camera_fps 30 \
  --counts 1 2 4 8 16 --warmup 200 --steps 2000
```

Both entry points support `--camera_output_device cpu`. The default is `gpu`.

The benchmark supports `--timing_mode synchronized|throughput`. The default `synchronized` synchronizes the measurement
before and after each capture and at each control step.

`throughput` waits for the GPU only at the start and the end of the measured interval and adds no synchronization per
step. Waiting for camera mapping, image copies, completion events, image use by the policy, and the data dependencies of
control and physics stay the same. Both modes check the count of new frames of each camera and the motion health. In
throughput mode, `camera_capture_mean_ms`, `camera_capture_p95_ms` and `control_step_p95_ms` are `null`. Do not read the
batch throughput as the latency of a single step. `camera_fps` still follows simulation time. With the default 30 Hz
control rate, `--camera_fps 30` captures at every control step, and higher values are rejected. The time of the whole
pipeline decides the actual wall-clock frame rate.

Start with a small run, then refine `--counts` near the point where performance drops. The sweep writes a JSON/log per
setting, `summary.csv` and `summary.json`. The last one records the largest valid number of environments and the largest
number that runs in real time, among the tested settings only.

| Result field | Meaning |
| --- | --- |
| `camera_fps_requested` | Configured sampling rate in simulation time |
| `camera_sample_rate_sim_hz` | New batches / simulation seconds in the measured interval. Short intervals have a quantization error at the boundaries |
| `camera_fps_per_env_per_camera` | New frames of each camera in each environment / wall-clock seconds |
| `camera_images_per_second` | Total image throughput of the four cameras in all environments |
| `camera_capture_mean_ms` / `camera_capture_p95_ms` | Time to render, read and deliver the batch of four cameras in all environments |
| `control_step_p95_ms` | P95 time of the test policy + environment step (with captures that are due) |
| `single_env_real_time_factor` | Advanced simulation time / wall-clock time. ≥1 means real time on average |
| `sampled_process_vram_peak_mib` | Peak process memory from periodic nvidia-smi samples. Short peaks can be missed |

Warmup does not count toward throughput. The benchmark checks that the actual frame count of all environments and all
four cameras matches the schedule. Timing synchronizes the GPU at each control step and sampling boundary. It includes
the cost of this synchronization, so it does not measure only the time to submit asynchronous work.

`meets_realtime` uses the real-time factor of the whole interval. It does not mean that every frame meets a hard
real-time deadline. Use only results that pass the physics health check to judge capacity. Keep separate output folders
for different rates, resolutions and GPU/CPU delivery modes.

```bash
# Record performance and physics health; interpret throughput and rendering separately
.venv/bin/python -m sharpa_d01.benchmarks.run \
  --viz none --num_envs 2 --steps 1000 --warmup 200 --check_reset \
  --output outputs/sharpa_d01/benchmark.json

# Small sweep; each environment count runs in a new subprocess
.venv/bin/python -m sharpa_d01.benchmarks.sweep \
  --counts 1 2 --steps 1000 --viz none

# Regression tests; they start no simulator but need a CUDA GPU
.venv/bin/python -m pytest -q sharpa_d01/tests

# Bounded simulation contract test with external assets, 2 environments and 10 control steps
.venv/bin/python -m sharpa_d01.tests.runtime_checks
```

`--snapshots <directory>` of the benchmark works only with `--viz ovrtx` and serves to check real RGB frames. Do not
compare results with snapshots or trace on to plain throughput data. A complete default motion cycle, with the first
wait, takes about 18 seconds of simulation time. A short smoke run only shows that loading and the interfaces work. It
does not replace a complete motion or a capacity test.

The default parameters were fitted on recordings of the real robot. The fit adjusted kp/kd of the 8 torso axes, added
dry friction and passive viscous damping to some arm joints, and set an extra command delay of 33 ms on J2 of both arms.
The hands use a dry friction of 0.017 Nm on J18 of each hand (`left_pinky_CMC`, `right_pinky_CMC`). The control/physics
rates are 30/240 Hz. The USD and armature were kept fixed. These are equivalent end-to-end fit values, not identified
parameters of the real motors. Some complete replays still do not match the real robot, so do not assume that every
joint is aligned with it.

J6 of both arms was fitted at low and medium speed: kp 220 left / 200 right, kd 20 on both sides, viscous damping 4 left
/ 6 right Nm·s/rad, dry friction 0. The fit covers command speeds of 0.05–1 rad/s. It excludes speeds ≥1 rad/s and the
0.5 seconds before and after them, so it does not cover the full speed range.
