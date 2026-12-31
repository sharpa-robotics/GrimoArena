# Policy interface of the D01 benchmark

## Purpose

This document defines the observations (obs) and actions (act) that every policy in the D01 simulation benchmark uses.
With one interface, vision-language-action models (VLAs), world action models (WAMs), robot-use agents and imitation
learning (IL) policies are compared in the same environment, on the same data and with the same evaluation.

Arena runs the simulation, the tasks, the evaluation loop and the report. Each policy runs in its own process with its
own dependencies and talks to Arena through this protocol. Tasks, success conditions and deployment on the real robot
are outside the scope of this document.

Goals:

- Observations and actions mean exactly the same thing for every policy. A fair comparison depends on this.
- The conversion between D01 and the interface exists once, on the environment side. A new policy changes no environment
  code.
- All policies share the same training data and the same split.
- The wheeled base and touch are optional capabilities, organized as tracks. Results are reported per track.

## Design principles and references

The interface follows [XPolicyLab](https://github.com/XPolicyLab/XPolicyLab) in three points: separate processes for the
policy and the environment, a websocket policy server, and standard dictionaries for observations and actions. Package
and class names are our own. The observation keys (such as `left_arm_joint_state` and `cam_head`) stay compatible, so
XPolicyLab's policy adapters are easy to port.

Six principles are added:

1. **One meaning, set on the environment side.** The interface has a single definition of observations and actions. A
   policy handles its own deltas, normalization and image resizing.
2. **Dimensions are defined once.** Part dimensions and joint order exist only in `EmbodimentSpec`. Training, data
   conversion and evaluation all read it.
3. **Handshake before running.** The policy server declares its tracks and dimensions. The client checks them when it
   connects and reports a mismatch before the evaluation starts.
4. **Reset per environment.** `reset(env_ids)` carries environment indices, like Arena's partial reset.
5. **Capabilities are tracks.** The base and touch are part of the interface but optional. A policy without them can
   still take part in the basic track.
6. **Versioned frames.** Every observation frame carries `schema_version`, currently `sharpa.v1`.

## Layers and names

All three packages are in this repository. `sharpa_policy_protocol` is a small package that both sides import.
`sharpa_bench` extends Arena. `sharpa_policy_zoo` has one directory and one environment per policy.

To control a single simulation step by step from your own Python code, use
[`open_agent`](../sharpa_d01/interface/README.md). It and this interface do not call each other, and it is not used for
evaluation.

```mermaid
flowchart LR
    subgraph arena["Arena process (sharpa_bench)"]
        runner["Arena runner<br/>tasks · evaluation loop · report"] --> brp["BenchRemotePolicy<br/>PolicyBase implementation, manages action chunks"]
        brp --> adapter["D01InterfaceAdapter<br/>converts between D01 and standard frames"]
        adapter <--> env["D01 environment<br/>Newton + MuJoCo Warp"]
    end
    proto["sharpa_policy_protocol<br/>ObsFrame · ActionFrame<br/>InterfaceSpec · EmbodimentSpec<br/>PolicyClient · PolicyServer<br/>websocket + msgpack"]
    subgraph zoo["Policy process (sharpa_policy_zoo)"]
        server["PolicyServer<br/>handshake · reset · inference"] --> model["NAME/policy_model.py<br/>PolicyModel subclass"]
        model --> upstream["Upstream model code and weights<br/>own conda / uv environment"]
    end
    brp <--> proto <--> server
```

Arena only knows `BenchRemotePolicy`, and each policy only implements `PolicyModel`. A new policy changes no Arena code.

| Class | Package | Role |
| --- | --- | --- |
| `InterfaceSpec` | `sharpa_policy_protocol` | Keys, dimensions, units and rate of one track |
| `EmbodimentSpec` | `sharpa_policy_protocol` | Part dimensions and joint order of the robot, defined once |
| `ObsFrame` / `ActionFrame` | `sharpa_policy_protocol` | Structure of one step's observation and action; the ObsFrame carries `schema_version` |
| `PolicyClient` / `PolicyServer` | `sharpa_policy_protocol` | Websocket client and server, with the handshake and retries of the first connection |
| `PolicyModel` | `sharpa_policy_protocol` | Base class of a policy: `update_obs`, `get_action`, `reset(env_ids)` |
| `BenchRemotePolicy` | `sharpa_bench` | Arena's `PolicyBase` implementation, manages action chunks |
| `D01InterfaceAdapter` | `sharpa_d01.evaluation` | Converts D01 observations and actions to and from standard frames |

`D01InterfaceAdapter` is unrelated to the `EmbodimentAdapter` class in Arena's `remote_policy_base.py`.

## Interface tracks

There are 5 tracks: `core`, `mobile`, `mobile_tactile`, `mobile_stereo` and `mobile_stereo_tactile`. A policy declares
the tracks it supports, and scores are compared only within one track. Touch is combined only with the mobile base;
there is no track with a fixed base and touch. The torso belongs to `core`, because it moves throughout the
demonstrations (lower body joints change by about 0.6 rad, the neck by 0.3–0.57 rad). A fixed torso would make training
and evaluation differ.

| Track | Action | Extra observations | When the policy does not support it |
| --- | --- | --- | --- |
| `core` | Arms 7+7, hands 22+22, torso 8; 66 dimensions in total | None (three cameras, joint states of arms, hands and torso, instruction) | - |
| `mobile` | `core` + base command | Base velocity in the base frame | The base velocity is 0 |
| `mobile_stereo` | Same as `mobile` | Synchronized right-eye head RGB, fixed intrinsics and distortion of both eyes, and the transform between them | The policy must declare this track |
| `mobile_tactile` | Same as `mobile` | Touch on ten fingertips, sent as the inputs the policy declares (see below) | The policy must declare this track |
| `mobile_stereo_tactile` | Same as `mobile_stereo` | Stereo images with fixed calibration, plus touch on ten fingertips, sent as the inputs the policy declares | The policy must declare this track |

On the tactile tracks each fingertip input is optional. The policy lists the inputs it reads (at least one) in
`tactile_inputs` of its handshake reply, and the client sends only those:

| Input | ObsFrame field | Content |
| --- | --- | --- |
| `force` | `tactile` | 6-D force and torque of ten fingertips |
| `deform3` | `tactile_deform3` | XYZ deformation maps of ten fingertips |
| `gray` | `tactile_image` | TacMap grayscale depth images of ten fingertips |

ACT, DP, π0, π0.5, GR00T N1.7 and DM0.5 read `force` when they are trained on a tactile track. TouchWAM and FTP-1 read
`gray`, and the tactile variants of OpenWAM read `deform3`. The D01 robot-use agents read `force` and `deform3`. `deform3` and `gray` need fingertip deformation enabled in the simulation, which is the default.

`core` measures whole-body dexterous manipulation with a still base. `mobile` measures mobile dexterous manipulation.

## Observation format: ObsFrame

One `ObsFrame` describes one environment at one control step. Angles are in rad and lengths in m. The joint order
follows `EmbodimentSpec`.

| Key | Shape | Content | D01 source | Track |
| --- | --- | --- | --- | --- |
| `schema_version` | string | Currently `sharpa.v1` | - | All |
| `env_idx` | int | Index of the parallel environment | Arena env id | All |
| `instruction` | string | Language instruction of the task | Task definition | All |
| `vision/cam_head/color` | (480, 640, 3) uint8 | RGB | Left eye of the stereo head camera | All |
| `vision/cam_head_right/color` | (480, 640, 3) uint8 | RGB | Right eye of the stereo head camera | Both stereo tracks |
| `vision/cam_left_wrist/color` | (480, 480, 3) uint8 | RGB | Left wrist camera | All |
| `vision/cam_right_wrist/color` | (480, 480, 3) uint8 | RGB | Right wrist camera | All |
| `stereo_calibration` | dictionary | Intrinsics and distortion of both eyes and the transform between them; no per-frame world pose | Fixed calibration | Both stereo tracks |
| `state/left_arm_joint_state` | (7,) | Left arm joint positions | `left_arm_joint_1..7` | All (`core` part) |
| `state/right_arm_joint_state` | (7,) | Right arm joint positions | `right_arm_joint_1..7` | All (`core` part) |
| `state/left_ee_joint_state` | (22,) | Left hand joint positions | 22 joints of the left hand | All (`core` part) |
| `state/right_ee_joint_state` | (22,) | Right hand joint positions | 22 joints of the right hand | All (`core` part) |
| `state/torso_joint_state` | (8,) | Torso joint positions | `lower_body_joint_1..5`, `neck_joint_1..3` | All (`core` part) |
| `state/base_velocity` | (3,) | Measured `[vx, vy, wz]` in the base frame | Base velocity | All mobile tracks |
| `tactile/<hand>_<finger>` | (6,) | `[fx, fy, fz, tx, ty, tz]`, force in N, torque in N·m, sensor frame | Touch on ten fingertips | Tactile tracks, when the policy declares `force` |
| `tactile_deform3/<hand>_<finger>` | (60, 60, 3) uint8 | XYZ deformation in the fingertip frame S; zero deformation is `[128, 128, 64]` | `observation["tactile"]["deform3"]` | Tactile tracks, when the policy declares `deform3` |
| `tactile_image/<hand>_<finger>` | (60, 60) uint8 | TacMap grayscale depth image, the same as `physics/tactile/image` in the recordings | `observation["tactile"]["image"]` | Tactile tracks, when the policy declares `gray` |

Further rules:

- Camera images are always RGB. They are sent as JPEG with an RGB mark, and the policy server decodes them before it
  calls the model. Images keep their native resolution. The policy does its own resizing.
- `<hand>` is `left` or `right`. `<finger>` is `thumb`, `index`, `middle`, `ring` or `little`. Forces and torques form a
  60-dimensional vector in the order left thumb to left little finger, then right thumb to right little finger. The D01
  simulation does not model torque, so the three torque values are always 0.
- With the default live tactile configuration, fields such as `frame["tactile_deform3"]["right_thumb"]` carry each
  finger's [TacMap deformation codes](../sharpa_d01/tactile/README.md#data-interface) without loss through msgpack,
  separate from the force vector. If the policy declares `deform3` or `gray` and the simulation has deformation turned
  off, the client reports an error at the start of the evaluation. Offline, `EpisodeReader` reads the fingertip force by
  default and the recorded maps through the `tactile_inputs` argument of `obs_frame`.
- Only the fields of the track agreed in the handshake are sent. For touch, only the inputs that the policy declared are
  sent.

## Action format: ActionFrame

Actions are always absolute joint targets in rad. A policy returns a list of H `ActionFrame`s each time, called an
action chunk. The policy declares H in the handshake. A policy that predicts deltas converts them to absolute targets
before it returns them.

| Key | Shape | Content | Track |
| --- | --- | --- | --- |
| `left_arm_joint_state` | (7,) | Left arm joint targets | All (`core` part) |
| `right_arm_joint_state` | (7,) | Right arm joint targets | All (`core` part) |
| `left_ee_joint_state` | (22,) | Left hand joint targets | All (`core` part) |
| `right_ee_joint_state` | (22,) | Right hand joint targets | All (`core` part) |
| `torso_joint_state` | (8,) | Torso joint targets | All (`core` part) |
| `base_velocity` | (3,) | Base velocity command `[vx, vy, wz]` in the base frame, in m/s, m/s and rad/s | All mobile tracks |

On the environment side, `D01InterfaceAdapter` writes the `ActionFrame` into D01's 79-dimensional action:

| Part of the D01 action | Dimensions | Source |
| --- | --- | --- |
| Arms + hands + torso | 66 | The five `core` keys |
| Park joints | 9 | Always the default values; not exposed to the policy |
| Four chassis wheels (rad/s) | 4 | 0 in this vector. On the mobile tracks the chassis controller computes the steering and wheel commands from `base_velocity` |

Checks: a wrong dimension or a non-finite value raises an error and ends the run. The interface does not reject targets
outside the joint ranges. D01's control library limits them.

## Protocol and runtime behavior

Messages use websocket + msgpack (with numpy support). Regular calls are batched: even with one environment, a list is
sent whose entries are identified by `env_idx`.

By default the simulation pauses during inference (`inference_latency_s` is 0 and dynamic latency is off) and advances
only after the reply arrives. With `inference_latency_s` above 0 the simulation does not pause. The client simulates the
wait with a fixed inference latency per policy: the robot holds its last joint targets with a base velocity of 0 for
⌈latency × control rate⌉ control steps, then executes the new chunk from its start. The first inference of an episode
counts too, and the robot holds its start pose during that wait. The latencies come from
[inference_latency.yaml](../projects/grimo/evaluation/inference_latency.yaml) and do not depend on the speed of the
evaluation machine. The task time limit of the Grimo evaluation then rises from 1.5 times the longest recording to 3
times, waiting included.

The evaluation of a robot-use agent can set `dynamic_latency: true`; the fixed latency must then be 0. The time from
sending an observation to receiving the action is measured for each environment. After the reply, the same time is
simulated as waiting, in whole simulation steps. The first reply is counted in full. Direct-RUA is charged once per
complete action chunk. For RAX and ASPIRE, each later step is charged only for the part beyond one control period, and
the rounding remainder carries over to the next steps. While waiting, the robot holds its joint targets with a base
velocity of 0. A reset clears the timing state of that environment.

| Call | Direction | Content |
| --- | --- | --- |
| `hello` | client → server | `schema_version`, embodiment name, requested track, `num_envs`, control rate |
| `hello` reply | server → client | Policy name and version, the agreed track, chunk length H, required cameras, fingertip inputs read on tactile tracks (`tactile_inputs`), whether the policy needs the observation of every step (`obs_history`) |
| `reset(env_ids)` | client → server | Clears the policy state of the listed environments only |
| `update_obs(frames)` | client → server | A list of `ObsFrame`s |
| `get_action(env_ids)` | client → server | Returns one action chunk per environment |
| `get_action_chunk(env_id, observation_step)` | client → server | Only for the dynamic evaluation of Direct-RUA; returns one environment's complete chunk of 1–20 frames |

Order of calls in an episode:

1. The client connects and sends the handshake. An unsupported track or dimension raises an error before the evaluation
   starts.
2. At the start of an episode the client calls `reset(env_ids)` for that environment.
3. The client calls `update_obs` on every control step, because policies with memory need the frames in between. A
   policy that declares `obs_history` as false gets observations only on the steps that request a new chunk.
4. When an environment has used up its chunk, the client calls `get_action` for it and executes the new chunk step by
   step.
5. When an episode ends by success or timeout, the environment's remaining actions are dropped and the order restarts at
   step 2.

Other rules:

- The control rate is 30 Hz, which matches D01's control step of 33.3 ms.
- The server answers a repeated request ID on the same connection with its stored reply. A server that restarts loses
  the policy state, and the current run stops.
- A timeout or a server failure counts as an evaluation error. It is not part of the denominator of the success rate.

## EmbodimentSpec: D01

D01 has 66 motion joints. The interface exposes the arms, hands, torso and base; the park joints are not exposed.
`EmbodimentSpec` uses the same joint names as `sharpa_d01/robot/joints.py` and is the only source of the joint order in
the interface.

| Part | Dimensions | Joints, in order |
| --- | --- | --- |
| `left_arm` / `right_arm` | 7 / 7 | `<side>_arm_joint_1` … `_7` |
| `left_hand` / `right_hand` | 22 / 22 | Thumb `CMC_FE`, `CMC_AA`, `MCP_FE`, `MCP_AA`, `IP`; index, middle and ring finger each `MCP_FE`, `MCP_AA`, `PIP`, `DIP`; little finger `CMC`, `MCP_FE`, `MCP_AA`, `PIP`, `DIP` |
| `torso` | 8 | `lower_body_joint_1` … `_5`, `neck_joint_1` … `_3` |
| `chassis` | 4 wheels | `chassis_wheel_joint_1` … `_4` (rad/s); the interface uses `base_velocity` |
| park | 9 | Not exposed |

Cameras: the stereo head camera has 640×480 per eye and a pinhole model. The two wrist cameras have 480×480 each and a
fisheye model. All are sampled at 30 Hz. Touch: ten fingertips with a geometric penetration model. It gives only the
three-axis force (the torque is always 0), and the force is not calibrated.

## Training data and training protocol

Every policy reads the Platform H5 files (`sharpa-sim-episode` v4) directly. There is no second training format.

`sharpa_policy_protocol` provides a shared `EpisodeReader`. It reads the H5 file into the same `ObsFrame` /
`ActionFrame` keys as at inference, so training and inference use the same keys and the same joint order:

| Sample key | H5 source | Track |
| --- | --- | --- |
| `state/left_arm_joint_state`, `state/right_arm_joint_state` | `state/<side>_arm/joint/position` | `core` |
| `state/left_ee_joint_state`, `state/right_ee_joint_state` | `state/<side>_hand/joint/position` | `core` |
| `state/torso_joint_state` | `state/torso/position` | `core` |
| `vision/cam_head/color` | `observation/cameras/binocular` (JPEG, left eye cut out) | `core` |
| `vision/cam_left_wrist/color`, `cam_right_wrist/color` | `observation/cameras/wrist_left`, `wrist_right` | `core` |
| Arms, hands and torso of the action | `action/<part>/joint/position`, `action/torso/position` | `core` |
| `base_velocity` | Measured: `state/chassis/vel`; command: `action/chassis/vel` | `mobile` |
| `tactile/<hand>_<finger>` | `observation/tactile/<side>/<finger>/force` followed by `torque`, in the same row as the joint state; online it comes from `observation["tactile"]["force6d"]` | `mobile_tactile` |

Reading rules:

- **Completeness:** only sessions with `finalized=true` in `meta.json` and the H5 root attribute `complete=1` are used.
- **Alignment:** row i of the H5 file is the state after the action of row i was executed, and row 0 is the initial
  boundary. The training target for the observation in row t therefore starts with the action in row t+1.
- **Missing values:** a value whose `validity` is 0 is missing, not a measured 0. `EpisodeReader` rejects a session with
  missing joint or base values.
- **Policy-specific structures:** ACT's time window, openpi's batch structure and similar are computed from the output
  of `EpisodeReader` in each policy's training code, without a second copy of the data on disk. A cache is only for
  speed and can be deleted and rebuilt at any time.

Training protocol:

- **Task instruction:** the H5 files have no instruction field. The dataset manifest gives the instruction of each
  session.
- **Split:** train and val are split by session and written to the dataset manifest, which all policies share.
- **Normalization:** each policy computes its own statistics from the train split only.
- **Training setup:** VLAs and WAMs are fine-tuned on all tasks together. IL policies are trained separately for each
  task.

## References and licenses

- [XPolicyLab](https://github.com/XPolicyLab/XPolicyLab): Apache-2.0. When only its design is used, naming the source in
  this document is enough. When its code is copied, keep the original copyright notice and name the source in `NOTICE`.
  The policies under its `policy/` contain upstream code with licenses of their own.
- Arena's own remote policy implementation: `isaaclab_arena/policy/remote_policy_base.py`.
- Similar benchmarks: Bench2Dex, HandsOn.
