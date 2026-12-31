# D01 Recording Data

This package reads D01 recording files and holds the render settings of the evaluation cameras. Teleoperation capture
and offline replay export are not included.

| File | Purpose |
| --- | --- |
| `renderer_cfg.py`, `renderer.py` | OVRTX render settings of the evaluation cameras, taken from `render` in [`projects/grimo/export.json`](../../projects/grimo/export.json) |
| `config.py` | Validation of the render settings |
| `check_success.py` | Restores every recorded state and checks success and stage scores offline with the task conditions, without recomputing physics |

```bash
.venv/bin/python -m sharpa_d01.recording.check_success <recording folder>...
```

A recording folder contains `recording.hdf5` (main data) and `meta.json`. The data is complete when
`meta.json.status="complete"` and the H5 root attribute is `complete=1`.
For visualization, see [visualize-d01-recording](../../skills/user/visualize-d01-recording/SKILL.md).

### H5 fields

The root attribute `metadata_json` stores the schema (current sample version 4), joint order, field units, camera
calibration, sensor descriptions and encoding rules. Files with `observation_layout_version=1` keep camera and
tactile data together under `/observation`. This layout version is independent of the native sample schema.

| H5 path | Content |
| --- | --- |
| `/state/{left_arm,right_arm}/joint/...` | Measured joint state, 7 axes per arm |
| `/state/{left_hand,right_hand}/joint/...` | Measured joint state, 22 axes per hand |
| `/state/torso/...` | Torso and neck state, 8 axes in total |
| `/state/chassis/joint/{position,velocity}` | Chassis state with 12 axes: drive and steering of the four corners interleaved, then four telescopic axes |
| `/state/chassis/vel` | Velocity of the root origin in the base frame `[vx, vy, vtheta]`, in m/s, m/s, rad/s |
| `/action/...` | Executed input with the same layout as the matching part. Hands and arms use `joint/position`, the torso uses `position` |
| `/validity/{state,action}/...` | Validity with the same shape as the matching field, 1 valid, 0 invalid |
| `/observation/cameras/{binocular,wrist_left,wrist_right}/...` | Camera JPEGs rendered offline |
| `/observation/tactile/{left,right}/{little,ring,middle,index,thumb}/...` | Original online six-axis force and deform JPEG of each finger |
| `/steps/{before,action,after,time}` | Low-level encoded arrays and the integer time base |
| `/packets/{data,metadata,index}` | Encoded camera packets with JSON metadata and a byte offset index. Tactile video is not in this group |
| `/simulation/trajectory/demo_0/...` | Full original trajectory: initial state and action, later states and actions, controller outputs and physics observations |
| `/simulation/{snapshot,manifest,export_config}_json` | Snapshot, information on the recorded segment, actual export parameters |

These files hold camera and tactile data only in `/observation/cameras` and `/observation/tactile`. They have no
`/observe` alias and no duplicate data. The camera groups have the attribute `source=rendered_replay`. The tactile
groups have `source=original_online_trajectory` by default. When deform was recomputed, the tactile groups have
`source=mixed`, with `force_source=original_online_trajectory` and `deform_source=regenerated_replay`. The deform group
and the force/torque datasets of each finger are also marked with their own source. The metadata tells the data sources
apart. Each sensor keeps its own sampling rate and timestamps. Some files store the cameras under `/observe/<camera>`.
Read the `/observation` layout first and fall back to this path when it is missing.

The Platform state layout of a recording (`/state`) has 78 axes: 66 body axes and 12 chassis axes. The full
79-dimensional action and the state of the whole scene are in the copy of the original trajectory. The Platform joint
order is in `metadata_json.state_parts`. The original order is in `joint_names` and `action_names` of `snapshot_json`.
Field units are in `state_units` and `action_units`.

The chassis axis order is
`lf_drive lf_steer rf_drive rf_steer rr_drive rr_steer lr_drive lr_steer stretch_a stretch_b stretch_c stretch_d`. It
matches corners 1 to 4 of the model (left front, right front, right rear, left rear). Drive axes use the original angle
and angular velocity. Steering angle and angular velocity are the negated USD joint values. Their units are rad and
rad/s. Telescopic axes are converted with the joint travel of the replay model to a normalized position
`(q-lower)/(upper-lower)` and velocity `dq/(upper-lower)`, in 1 and 1/s. The travel of the current model is 0 to 0.06 m.
`JT16_steer_joint` is not one of these 12 axes. It is only in the copy of the original trajectory.

`chassis/vel` is computed from the original `root_velocity` and the xyzw `root_pose`. The center-of-mass velocity in the
world frame is rotated into the base frame, and `omega × root center-of-mass offset` is subtracted to get the velocity
of the root origin. Chassis action targets are never used in place of feedback. The conversion parameters are in
`chassis_state` of the export's user metadata. Chassis mode, current, voltage and temperature have no original
measurement, so their `/validity` is 0. Some files have no chassis state.

A compatibility field that exists is not always usable. Current, voltage, temperature, joint torque, TCP force and the
hands' hardware `force_info` have no measurement. Read them together with `/validity`. Placeholder zeros or NaN in
invalid fields are not real measurements. For the six-axis force of each finger, use `/observation/tactile`.

### Reading images and tactile data

Each camera group contains `data` (consecutive JPEG bytes, uint8), `len` (cumulative end byte of each frame, uint64),
`time` and `sys_time` (simulation seconds, float64), and `source_step` (original cumulative step number, uint64). The
group attributes are `encoding=jpeg`, `image_size=[width,height]` and `time_clock=simulation`.

By default `binocular` is left eye | right eye, 1280×480. Each wrist view is 480×480. The two eyes are calibrated
separately in `metadata_json.cameras`. Do not use the stitched image as one physical camera. The pose fields
`t_mount_C_m` and `q_mount_C_xyzw` define the transform from camera C to the mount frame.

The tactile group of each finger contains:

| Field | Content |
| --- | --- |
| `time`, `sys_time`, `channel_id`, `data_mask` | Sampling time of the message and its available components |
| `force`, `torque` | Fx/Fy/Fz (N) and Tx/Ty/Tz (Nm) of the valid six-axis force messages, each with shape `(messages,3)` |
| `deform/{data,len}` | Grayscale JPEG of the geometric deformation. `len` is also the cumulative end byte |
| `raw/len` | RAW images are not provided. There may be only a zero-length index |

`data_mask` is a bit mask: F6=1, RAW=2, deform=4. It is 5 when a message has both F6 and deform. Select the times of
`force` and `torque` from the message rows that have the F6 bit. Do not assume that all components have the same number
of rows. Force samples and geometry samples are deduplicated separately and keep their own timestamps.

The global `channel_id` is 0 to 4 for the right little finger to thumb, and 5 to 9 for the left hand. `little` in the H5
file is `pinky` in the robot configuration. The order of the original sensor arrays is in
`snapshot_json.tactile_descriptors`.

The six-axis force is expressed in the calibrated elastomer frame S of each finger. The frame is in
`metadata_json.tactile` and `meta.json.user_metadata.tactile.metadata`. The recordings have `torque_modeled=false`, so
zero torque is a placeholder for a value that is not modeled. The magnitude of the three-axis force is limited to 48 N
(`force_clip_n` in the tactile configuration). Deform is marked `not_force_calibrated=true`, so its gray
level does not directly equal a force.

The full list of collision paths in the tactile metadata is in the H5 dataset `simulation/snapshot_json`, at the JSON
path `tactile.metadata.target_shapes`. The session metadata stores only `target_shape_count` and
`target_shapes_reference`, so that the path list of a large scene does not exceed the native HDF5 attribute size limit.

### Row counts and time alignment

For N executed steps, the Platform sample has N+1 rows. Row 0 holds `initial_state` and `initial_action` at the start
boundary. Row i (i≥1) is `states[i-1]` after `actions[i-1]` was executed. The first row is not an additional step. For
transitions between neighboring rows, take the state of the previous row, the action of the current row and the state of
the current row.

The files use `row_kind=sample` and `before_semantics=snapshot_mirror`. `steps/before` and `steps/after` mirror the same
boundary state. They are not two neighboring steps. The field names, units and validity layout of the encoded arrays are
in `metadata_json`.

The three columns of `steps/time` are `sim_step`, `sim_time_ns` and `host_mono_ns` of the original online host, all
uint64. The Platform `time` and `sys_time` are both simulation seconds. `host_mono_ns` is the host's monotonic clock.
None of them is Unix time.

```text
export_step = source_step + simulation.attrs["source_step_offset"]
simulation_time_s = export_step × snapshot.step_dt_ns / 1e9
```

When the source starts at step 0, the export adds 1 to all steps to satisfy the low-level ABI. Otherwise the offset is
usually 0. `observation/cameras/*/source_step` and the copy of the original trajectory keep the source step number.
`steps/time[:,0]` uses the export step number.

Camera and tactile videos share the start boundary as their playback zero. `PTS × time_base` of each frame is the
sampled simulation time minus the playback start. An initial cached tactile frame that was sampled earlier is shown from
zero, but the H5 file and `SHARPATS` in H264 keep the real sampling time. `SHARPATS` is in simulation microseconds.

The difference between the first and last timestamps in H5 is the span of the samples. The total video duration also
includes the display period of the last frame. The default control step is 33333333ns. Images at a lower rate use their
own display period. Match streams by step number or time. Do not join them by row number.

Each row of `packets/index` is the data offset, data length, metadata offset and metadata length. The metadata is UTF-8
JSON with `camera_id`, `sim_step`, `pts`, `time_base` and `video_file`. Stitched packets also have `source_camera_ids`
and `grid_rows`. Timestamps inside a packet use the encoder time base. For playback, convert them with the actual
`time_base` of the video.

### Minimal reading example

Set `session` to the target session folder and run this in the project's Python environment. The example needs the
binocular camera and the tactile data of the left index finger.

```python
from pathlib import Path
import io
import json

import h5py
import numpy as np
from PIL import Image

session = Path("<recording folder>")
path = session / "recording.hdf5"


def jpeg_at(group, index):
    end = int(group["len"][index])
    begin = 0 if index == 0 else int(group["len"][index - 1])
    assert end > begin, "This row has no image bytes"
    return Image.open(io.BytesIO(group["data"][begin:end].tobytes())).copy()


with h5py.File(path, "r") as data:
    assert data.attrs["complete"] == 1
    metadata = json.loads(data.attrs["metadata_json"])
    snapshot = json.loads(data["simulation/snapshot_json"][()])
    steps = data["steps/time"][:]

    position = data["state/left_arm/joint/position"][:]
    valid = data["validity/state/left_arm/joint/position"][:].astype(bool)
    position = np.where(valid, position, np.nan)

    cameras = data["observation/cameras"] if "observation/cameras" in data else data["observe"]
    binocular = jpeg_at(cameras["binocular"], 0)
    left_eye = binocular.crop((0, 0, binocular.width // 2, binocular.height))
    tactile = data["observation/tactile/left/index"]
    deform = jpeg_at(tactile["deform"], 0)
    force_times = tactile["time"][:][(tactile["data_mask"][:] & 1) != 0]
    force = tactile["force"][:]
    assert len(force_times) == len(force)
    print(path, steps.shape, position.shape, binocular.size, deform.size)
```

`simulation/trajectory/demo_0` keeps the online data, including uncompressed tactile images, distances and masks.
External USD and material files are not in the H5 file. Rebuilding the environment from the snapshot still needs those
assets.
