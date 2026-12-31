# D01 tactile

Geometric tactile sensing for D01 with Newton and MuJoCo Warp. It provides deform maps and contact forces for ten
fingers. Material parameters are written to the Newton model in memory. The robot USD is not changed.

`D01EnvironmentCfg.aggregate_tactile_forces=True` (single environment only) sums the contact forces with the target
objects per fingertip. By default, the force matrix between each fingertip and each collision shape is kept. `force6d`
uses the same fingertip frame and field format in both modes.

`D01EnvironmentCfg.no_deform=True` turns off the online deform computation and preview and keeps the contact force
samples. `tactile_manager.data` then contains only `force6d` and `force_time_s`, and `deform`, `deform3` and
`geometry_step` returned by `get_tactile()` are None. Do not use `enable_tactile=False` for this. It turns off all
tactile sensing.

Tactile sensing uses Arena's base simulation dependencies. The shared D01 startup code loads the CUDA compiler library
that matches PyTorch. To check it on its own, run `.venv/bin/python -m sharpa_d01.diagnostics`. This starts no network
or video service.

## Usage

```bash
# Turn on tactile sensing for ten fingers; can be combined with --enable_cameras
.venv/bin/python -m sharpa_d01.examples.demo --enable_tactile
# Sample without a window
.venv/bin/python -m sharpa_d01.examples.demo --enable_tactile --viz none
# Use a custom configuration
.venv/bin/python -m sharpa_d01.examples.demo --enable_tactile --tactile_config /path/to/tactile.json
```

The GUI shows the ten-finger window by default. You can close it and open it again from Tactile in the sidebar. Showing
or hiding it does not affect sampling. The environment selection only affects the display.

## Configuration

The default configuration is [tactile_config.json](tactile_config.json). A custom JSON uses the same full structure.
Calibration paths are relative to the folder of that JSON.

- The defaults are ten fingers, 60×60, 30 Hz and a query limit of 15 mm.
- `force_clip_n` limits the magnitude of each fingertip's three-axis force and keeps its direction and the torque. The
  default is 48 N. `null` turns the limit off. The simulation, replay and exported data apply it in the same way.
- `calibrated_profiles` stores the `deform3` gains fitted with the full finger pad collision body.
  `sites[name].map_kind` selects `4F` for the four fingers or `TH` for the thumb. The calibration uses 60×60 samples.
  `normal_gain` scales the normal displacement. Under `plate_projection`, `patch_gain` scales the tangential
  displacement from slip of the contact area, and `geometry_gain` scales the tangential displacement from the geometry
  of the contact surface. Their sum is limited to 0.5 mm. Configurations and snapshots may also use the keys `deform3`
  and `tangential_gains`. New snapshots always write `plate_projection`.
- `resolution_step` must be a positive integer that divides 240. The sampling rate cannot exceed the control rate.
- By default, the ten finger pads use the contact material in the robot asset, with the same parameters whether tactile
  sampling is on or off. List the fingertips whose material should be overridden in `compliance.sites`.
- `compliance.target_force_space=false` keeps the material mode of the target. Stiffness and damping are then not
  guaranteed to act in N/m and N·s/m.
- With `true`, the target also uses force-space and keeps its parameter values, but the contact response between targets
  changes. Do not assume that the two modes are numerically equivalent.
- `compliance.sites=[]` overrides no material. Geometric tactile data and contact forces are still output. Restart the
  simulation after changing the material configuration.

## Data interface

```python
obs, *_ = env.step(actions)
obs["tactile"]["deform3"]               # uint8 [N, K, H, W, 3], XYZ deformation in the finger pad frame S
obs["tactile"]["image"]                 # uint8 [N, K, H, W]
obs["tactile"]["normal_distance_m"]     # float32 [N, K, H, W], meters
obs["tactile"]["surface_contact_mask"]  # bool [N, K, H, W]
obs["tactile"]["force6d"]               # float32 [N, K, 6], the last three are zero
obs["tactile"]["geometry_time_s"]       # float64 [N, 1]
obs["tactile"]["force_time_s"]          # float64 [N, 1]

tactile_manager = env.unwrapped.d01_tactile_manager
thumb = tactile_manager.get_fingertip(obs, "right_thumb")
thumb["deform3"][0]                     # uint8 [60, 60, 3] by default
```

K is the number of enabled fingertips, 10 by default. Forces are expressed in the calibrated finger pad frame S. They
include normal force and friction. Torque is not modeled. The images come from the exit distance of a virtual surface
layer and are not calibrated to force.

With the default configuration, `deform3` and the grayscale `image` share one geometry sample and `geometry_time_s`. The
relative pose of each fingertip and contact object is recorded at first contact. During contact, the XYZ displacement is
computed from the exit distance, the contact surface normal and the relative motion. The reference pose is cleared after
separation or a reset. The channels are encoded by the TacMap convention. With the displacement in mm,
`sign(d) * sqrt(abs(d) / 0.00022)` is rounded, `[128, 128, 64]` is added per channel, and the result is clipped to the
uint8 range. Without contact the value is `[128, 128, 64]`. A configuration without `calibrated_profiles` provides only
the grayscale geometry image with its distances and mask.

A policy on the tactile track declares in the handshake which fingertip inputs it reads. It then reads the deformation
of one finger from `frame["tactile_deform3"]["right_thumb"]`, the grayscale image from
`frame["tactile_image"]["right_thumb"]`, and the original six-axis force and torque from
`frame["tactile"]["right_thumb"]`. In the simulator interface, the frame returned by
`simulator.get_tactile()[0]["right_thumb"]` gives the same deformation image as `.deform3`. The recording field
`.deform` holds the grayscale image.

The manager is created explicitly in the startup phase. It calls `TactileSensor.sample_maps(active)` at the configured
rate to sample the fingertip maps, and `read_force6d()` at every control step to update the forces. Several observations
in the same step share one cache. A partial reset clears only the matching environments. The data stays on the
simulation device. A timestamp of -1 means that there is no valid sample yet.

Live sampling uses [`TactileMaps.compute(body_q, active)`](sensor.py). The same function can recompute the maps from the
poses of a replayed trajectory. Each call generates rays from the given poses and intersects them only once.
[`NormalDistance`](normal_distance.py) produces the depth, mask and grayscale image. [`Deform3`](deform3.py) computes
XYZ from the same hits. For a replay, a separate `TactileMaps` reuses the calibrated finger pads and collision targets
and keeps the first contact state of its own trajectory, so resetting the physics environment at every step does not
clear the slip history.

`tactile_manager.data` is the latest cache, `.frame` is the geometry frame in the reference format, and `.metadata`
records the frames, geometry sources and material configuration. Do not modify published tensors in place. To save
history, keep the specific tensor or frame, not the mutable `.data` dictionary.

## Torque

Torque is not modeled. The torque components of `force6d` are zero, and `TactileDescriptor.torque_modeled=False`. This
is different from a real sensor that measures zero torque.

## Thumb press and video

```bash
# GUI + images + video
.venv/bin/python -m sharpa_d01.examples.tactile_thumb_press
# Record without a window, and check separation, contact and release
.venv/bin/python -m sharpa_d01.examples.tactile_thumb_press --viz none --check
# Run only physics and sampling
.venv/bin/python -m sharpa_d01.examples.tactile_thumb_press --viz none --no_video --check
```

By default, a dynamic block completes a press cycle of 6 seconds. The results go to `outputs/sharpa_d01/thumb_press/`.
Use `--output_dir` to change the folder. The video is 1600×900 at 30 FPS by default. The left side shows the scene. The
right side shows the grayscale image, exit distance, contact mask, three-axis force with curves, and sampling time. The
command also writes a preview image, a peak heat map, a scene image, `trace.csv` and `summary.json`.

## Sources

The algorithm is based on Bench2Dex (MIT). Its license is kept in [LICENSE.reference.txt](LICENSE.reference.txt).

The points and normals of the calibration maps are taken unchanged from Sharpa's public
[sharpa-tactile-sensor-assets](https://github.com/sharpa-robotics/sharpa-tactile-sensor-assets) (`W01/`). The gap maps
are computed from the fingertip meshes in [sharpa-urdf-usd-xml](https://github.com/sharpa-robotics/sharpa-urdf-usd-xml).
Both are Apache-2.0, Copyright 2025 Sharpa Group. Sources and hashes are in `calibration/calibration.json`.
