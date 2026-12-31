# D01 Test Snapshot and Output Protocol

Protocol version: `1`. This protocol defines the record format and the meaning of metrics. It does not constrain test
parameters or measurement methods.

## Parameter snapshot

The result of every run contains its own effective parameters. In a sweep, record each configuration separately. Saving
only the sweep range is not enough. When a parameter changes during a run, record the steps or time range in which each
value applied. Do not describe the whole test with one static value.

| Category | What to record (when applicable and available) |
| --- | --- |
| Run mode and scene | Mode such as policy inference, evaluation or scripted motion test; the exact scene or task, action source, enabled components and measured scope |
| Execution | Entry point, full command and configuration overrides, working directory, time and time zone, run number |
| Code and environment | Git commit, uncommitted changes, versions of relevant dependencies, native or container runtime, GPU/CPU/memory, driver and CUDA |
| Robot and scene | D01 asset, scene, configuration files with versions or content hashes, collision representation, initial state |
| Physics and control | Backend, device, physics dt, substeps, decimation, control dt, solver, control processing and protection switches |
| Workload | Environment count and spacing, motion or policy, seed, motion parameters, reset behavior, and any extra parameters from the user |
| Sensors | Switches, names, counts, resolutions, data types, sampling rates and their time base for cameras, tactile and other sensors |
| Rendering and data | Camera renderer, preview window, image quality, GPU/CPU delivery, copies, encoding, recording, screenshots and diagnostic output |
| Measurement | Requested and completed steps or duration, warmup, repeat number, timing method, synchronization points, checks and other work inside the timed interval |

Record the actual configuration values, not only file names. Configuration paths and content hashes help identify the
source, but they do not replace the parameter values. The test conditions table of the report must have a separate row
for each of these two settings:

- `Configured env.step rate (Hz)`: `1 / control_dt`. Also state the actual `control_dt` (seconds).
- `Configured physics rate (Hz)`: `1 / physics_dt`. Also state the actual `physics_dt` (seconds).

Both are configured rates in simulation time, not throughput measured in wall-clock time. The configured physics rate is
not multiplied by the solver's `substeps`. When the actual time step is missing, keep the row and write "not recorded".
Do not derive it from the measured FPS. When the time step changes, describe each phase separately.

A large configuration may be saved as a copy and linked to the result. The report must still show the main parameters
that affect performance. Keep the original configuration path and the base folder for relative asset paths. Do not use
the hash of a path string as the hash of the asset content.

For a new test, collect the snapshot at the time of the test. For existing results, write parameters, code changes and
environment information that were not recorded as unknown. Do not fill them in from the current machine or
configuration. Do not collect unrelated environment variables or credentials.

`viz=none` only means that there is no preview window. It does not show whether the robot cameras are off.
Screenshots, recording, concurrent jobs and diagnostics are all allowed. Record whether they are enabled, when they run
and whether they are inside the timing.

## Run mode and test scene

Every result must have `snapshot.context`. It states the use case under test, not only the machine it ran on.
Record the fields below. Write `null` for an unknown field and give the reason:

| Field | Content |
| --- | --- |
| `mode` | Purpose of this run, for example policy inference, evaluation or scripted motion performance test. Custom descriptions and combined modes are allowed |
| `scene` | Name or configuration of the actual simulation scene and the source of its assets |
| `task` | Identifier of the actual task or evaluation experiment. State explicitly when there is no task |
| `action_source` | Whether actions come from model inference, a scripted trajectory, recording replay or another source. Record the exact input source or policy identity |
| `active_components` | Components that were actually enabled: input devices or services, control, simulation, image capture, encoding, network, display, recording, evaluation and so on |
| `measured_scope` | Which components this timing covers and which it does not, consistent with the timing boundaries in `timing` |

Add the background each mode needs. For inference, record the model or checkpoint, the inference device, whether the
service is local or remote, and the batch settings. For evaluation, record the experiment or task, the policy, the
episodes and resets, and the evaluation statistics settings. These are items to record. The user does not have to enable
the corresponding features. The exact entry point and full command stay in the snapshot.

Modes may overlap, for example "evaluation, with actions from remote policy inference". Do not treat modes as mutually
exclusive. Do not conclude that model inference ran only from a file name or an object named policy. Label scripted
motions and test policies that average images as what they are. When only part of the pipeline is measured, state the
scope and do not call the result the performance of the whole pipeline.

Before the results table, the report states the mode, the scene or task, and the measured scope. Group rows with
different modes or scenes, or add mode and scene columns next to the eight metrics. "D01", "headless" or the hardware
alone cannot replace this information.

## Timing definitions and metrics

Record the actual start and end points of the timing, the clock or event mechanism, and the CPU/GPU synchronization
method. State whether the timing includes initialization, warmup, the policy, control, physics, cameras, resets, health
checks, encoding and file writes. Mark unknown boundaries explicitly. Do not add synchronization points or change the
user's measurement procedure to satisfy this protocol.

Let `T` be the wall-clock seconds of the stated interval, `S` the number of batch control steps completed in it, `N` the
number of environments, and `dt` the simulation seconds each control step advances. The formulas apply only when every
environment advances at every step and the parameters are fixed. Otherwise compute from the actual counts and explain
the method. When the timing includes warmup or startup, say so and do not label it as pure steady-state throughput.

| Metric | Unit | Meaning |
| --- | --- | --- |
| `wall_time_s` | s | Wall-clock time of the stated interval |
| `batch_steps_per_second` | batch-step/s | `S / T` |
| `env_steps_per_second` | env-step/s | `N * S / T` |
| `single_env_real_time_factor` | ratio | `S * dt / T` |
| `aggregate_real_time_factor` | ratio | Sum of the simulation time advanced by all environments / `T`; `N * S * dt / T` when all environments advance together |
| `camera_fps_per_env_per_camera` | images/wall-s | New images completed by one camera of one environment in the interval / `T` |
| `camera_sample_rate_sim_hz` | captures/sim-s | New capture batches / simulation seconds of the same interval |
| `control_step_latency_ms` | ms | Time of a batch control step with stated start and end points, with available statistics such as mean/p50/p95 |
| `camera_capture_latency_ms` | ms | Camera capture time with stated start and end points. State whether it is per batch or per image, and CPU call or GPU completion |
| `startup_time_s` | s | Startup time, recorded when it was measured separately |
| `sampled_process_vram_peak_mib` | MiB | Sampled peak of the process's VRAM. State the sampling interval |

Do not use an undefined label such as "overall FPS". State whether FPS counts control steps, camera images, encoded
frames or displayed frames. List the configured camera rate separately from the measured frame rate. Reading a cached
image again does not produce a new image. When new frames cannot be counted, state this limit. FPS per environment per
camera is the number of new images completed by one camera in one environment in a wall-clock interval, divided by the
seconds of that interval. Do not put the sum over cameras or environments in this column, and do not present an average
over cameras as the rate of one camera. Use a common value only when every camera in every environment has the same
frame count in the same interval and there is evidence for it. Otherwise list the values by environment and camera name
in this column, or link to the per-camera details.

For metrics in ms, also state the statistic and the number of samples available. Leave mean/p50/p95 empty when they were
not collected, and explain why. No extra sampling is required. `1000 * T / S` may only be called
`amortized_batch_step_ms` (amortized batch step time). Do not present it as measured per-step latency. Do not add up the
p95 of phases, and do not treat batch latency divided by N as the latency of one environment. Label CPU submission time,
GPU event time and end-to-end completion latency separately. They are not interchangeable.

Metrics specific to the current test may be added, such as tactile, encoding or file write time. Use the same rules for
units, definitions and sources.

## Required columns of the results table

Every results table has at least the eight columns below, in the same order. A run ID, changing parameters, the timing
mode and other metrics may be added. Headers may also show units and statistics. When a value was not measured, is
unknown or does not apply, keep the column and write the status and reason.

| Column | Standard field or source | Definition |
| --- | --- | --- |
| Environments | `snapshot.parameters.num_envs` | Actual number of parallel environments in this run |
| FPS per environment per camera | `camera_fps_per_env_per_camera` | New images per camera per environment / wall-clock seconds, not the configured sampling rate in Hz |
| VRAM (GiB) | `sampled_process_vram_peak_gib` | Sampled process peak by default. Divide raw MiB by 1024, or bytes by 2^30 |
| Real-time factor per environment | `single_env_real_time_factor` | Simulation time advanced by each environment / wall-clock time, shown as × |
| Aggregate real-time factor | `aggregate_real_time_factor` | Sum of the simulation time advanced by all environments / wall-clock time, shown as × |
| Camera capture time | `amortized_camera_capture_ms` | Accumulated camera capture time in the timed interval / completed batch control steps, in ms/control step |
| Other pipeline time | `amortized_other_pipeline_ms` | Accumulated time outside camera capture in the same timed interval / completed batch control steps, in ms/control step |
| Total time | `amortized_batch_step_ms` | `1000 * T / S`, in ms/control step. It includes all work inside the timed interval |

All three time columns are amortized per batch control step. They are not measured per-step latency and are not divided
by the number of environments. This is only a conversion for the output and does not require a change to the test. Other
metrics, such as the mean/p95 of each capture or the control step latency, may be listed separately. Do not subtract the
mean time per capture directly from the time per control step, and do not use p95 in place of a mean.

Compute `other pipeline time = total time - camera capture time`, and mark it `derived`, only when the camera capture
timing belongs to the same wall-clock interval, covers it completely and has no overlapping segments.
The accumulated camera time may be the sum of all samples of the interval, or the confirmed sample count times the mean
capture time. GPU event intervals, asynchronous submission times, overlapping pipelines and incomplete samples cannot be
used directly for this split. Without a basis, mark the camera and other columns as not measured and explain why. The
total time can still be computed from the completed steps and the wall-clock time.
Do not clip a negative remainder to zero. When the values are inconsistent, describe the problem with the timing
boundaries or the data.

With cameras off, show "not applicable" for the FPS per environment per camera and the camera capture time. Once it is
confirmed that there is no camera capture, the other pipeline time may equal the total time. State that all timed work
belongs to the other pipeline time. When the rates of single cameras or the real-time factors of single environments
differ, list them by camera or environment in the column, or link to the details. Do not make up a common value.
The aggregate real-time factor is accumulated simulation throughput. It does not mean that one environment runs at that
speed.

For VRAM, state the sampled period and the sampling interval. If only the usage of the whole card, allocator statistics
or a reading at one moment is available, that value may be shown. State what it is in the column name or right next to
the table, and save the metric under a matching name. Do not present it as a sampled process peak. Save the converted
metrics of these required columns in `metrics` as well, with the raw values, conversion formulas and sources.

## Output format

Keep the raw output of every run and add one standardized result with a parameter snapshot. A readable report may cover
one or several runs:

```text
<output location chosen by the user>/
  result.json          # Parameter snapshot and standardized results of each run
  raw-result.json      # Raw output of the tool; the original file name may be kept
  run.log              # Link it when a log exists; say so when it is missing
  report.md           # Conditions, metrics, status and sources
  config/             # Optional: copies of large configurations
  samples/            # Optional: existing raw timing samples
  evidence/           # Optional: existing screenshots or example frames
```

Several runs may use subfolders or different file names, linked by `run_id`. Keep the user's folders and do not
overwrite existing evidence. Extra screenshots, CSV files, raw samples or a separate manifest are not required. Generate
a summary table from the standardized results when one is needed.

`result.json` uses these fields:

| Field | Content |
| --- | --- |
| `protocol_version` | `1` |
| `run_id` | Unique identifier of this run |
| `snapshot` | `context` (run mode, scene or task, action source and pipeline scope), `command` (argument array), `cwd`, `timestamp`, `code`, `hardware`, `software`, `parameters` (effective values), `config_sources` |
| `timing` | Actual mode, start and end points, clock and synchronization method, included and excluded work |
| `counts` | Existing counts such as requested and completed steps, warmup, environments and images. Do not use the requested amount as the completed amount after a failure |
| `metrics` | Metrics with their values, units, definitions, status and sources |
| `run_status` | `ok`, `failed`, `timeout` or `unknown`, with the exit code and reason |
| `checks` | Results of the tool's existing physics health, frame count or coverage checks. State when a check was not run |
| `missing_information` | Missing parameters, environment information or metrics, with reasons |
| `artifacts` | Paths of the raw results, configuration, logs and available samples or images |

The parameter snapshot keeps all effective test parameters. The categories in the table are not a whitelist of allowed
parameters. When a requested value differs from the actual value and is on record, add `requested_parameters` and state
the difference. Use `null` for unknown values in the snapshot, and give the field path and reason in
`missing_information`.

Each metric has `value`, `unit`, `scope`, `status`, `source` and `reason`.
`status` is `measured`, `derived` (computed from counts or similar), `not_measured` or `not_applicable`. Measured and
derived values must have a source. Derived values also state the formula.
When a metric was not measured or does not apply, `value` is `null` with a reason. Do not write zero.
The `value` of a latency may be an object with `count`, `mean`, `p50` and `p95`. Unknown statistics are `null`.

With cameras off, camera metrics are not applicable. When latency was not measured, latency metrics are not measured.
Keep the status of these common metrics even when they have no value, so that readers can see what was not measured.
Missing data is not a reason to change parameters, measure again or refuse to write the report.

## Final checks

- Every result can be traced to its own parameters, command and raw evidence.
- Every result states the run mode, scene or task, action source and measured scope. The stated mode matches the
  components that were actually enabled.
- The numbers in the report match their sources. Check the formulas when counts and times are available. Say so when
  they cannot be checked.
- Different parameters may be compared side by side, with the main differences shown in the results table. When there
  are many differences, do not attribute a change to a single factor.
- Repeats under the same conditions may be summarized. Keep the single records, the actual number of repeats and the
  statistical method. Do not average results from different conditions.
- Report failures, timeouts, physics anomalies, stale frames and unknown check states as they are. Do not treat an
  abnormal result as a reliable performance gain.
- A finished report does not mean that every metric was measured. End with the missing information and the limits of the
  interpretation.
