# D01 Performance Test Report

Write the report in English unless the user asks for another language. Base it on the raw results. State missing values
as "not recorded", "not measured" or "not applicable". Delete the template hints and leave no empty placeholders. Use
this template for single and repeated tests.

## Test conditions

| Item | Actual value in this test |
| --- | --- |
| Run mode (policy inference, evaluation, scripted test and so on, may be combined) | |
| Simulation scene, task or evaluation experiment | |
| Action source (model or checkpoint, script or recording replay) | |
| Enabled components, and which of them this measurement covers and does not cover | |
| Run ID, time, code version and uncommitted changes | |
| Entry point, full command, configuration sources | |
| GPU, CPU, memory, driver and versions of the main dependencies | |
| D01 asset, scene, physics backend and parameters | |
| Configured env.step rate (Hz) | Fill in from the actual `1 / control_dt` and state `control_dt` (seconds) |
| Configured physics rate (Hz) | Fill in from the actual `1 / physics_dt` and state `physics_dt` (seconds) |
| Environments, motion or policy, and control processing | |
| Camera switch, count, resolution, sampling rate and time base | |
| Camera renderer, preview window, image delivery location | |
| Other sensors, encoding, recording, screenshots, diagnostics and concurrent jobs | |
| Warmup, requested and completed steps or duration, actual number of repeats | |
| Actual timing method, synchronization points, included and excluded work | |
| Other test parameters, or differences from the requested values | |

Do not treat a configured rate as a measured rate.

## Results

Before the table, state the run mode, the exact scene or task and the measured scope in one sentence. For example:
"Evaluation mode on the specified task, with actions from remote policy inference; the times include inference
communication and environment stepping." The example only shows the wording. Replace it with the actual situation. Group
results from different modes or scenes, or add "Run mode" and "Scene/task" columns next to the eight metrics below.

The eight columns below are required, in this order. Do not delete a column when its value is missing. Fill in the
status and explain it below the table. All three time columns are amortized per batch control step over the same
interval. Do not call them measured per-step latency.

| Environments | FPS per environment per camera | VRAM (GiB) | Real-time factor per environment | Aggregate real-time factor | Camera capture time (ms/control step) | Other pipeline time (ms/control step) | Total time (ms/control step) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| | | | | | | | |

Below the table, state the following:

- FPS per environment per camera = new images completed by one camera in one environment / wall-clock seconds. It is not
  the sum over all cameras or environments, and not the configured sampling rate in Hz. When rates differ, list them by
  environment and camera name. Do not present a total, an average or any single camera as a common rate. Show a common
  value only when all rates are equal and there is evidence for it.
- For VRAM, what was counted, the sampled period and the sampling interval.
- For the times, the timing boundaries, the calculation, and the reason when they cannot be split. Subtract the camera
  time from the total to get the other pipeline time only when the camera timing covers the same interval, is complete
  and does not overlap.
- The field mapping, unit conversion and special cases of each column are in the
  [output protocol](../references/protocol.md).

For every run, show the run ID, main parameters, timing definition, throughput or frame rate, times in ms, VRAM and run
status. A table with several parameter sets must also show the parameters that change, such as environment count, camera
switch, resolution, sampling rate and timing mode. Fixed parameters may go in the shared conditions table. The full
parameters stay in `snapshot.parameters` of each `result.json`.

For FPS, state what is counted and the time base. For times, state whether they are per batch or per image, the start
and end points, the number of samples and the statistics that are available. Keep common metrics that were not measured
or do not apply, and explain why. Repeated runs may be summarized. State the grouping conditions, the number of runs and
the calculation, and do not mix results with different parameters.

## Status and notes

Record failures, timeouts, results of existing health and frame count checks, and missing parameters or metrics.
Interpret the results together with the actual test conditions. Different conditions may be compared, but state the
differences and do not attribute a change to a single factor without evidence.

## Source material

Link the standardized results, raw output, existing logs, configuration, and available samples or images.
For images, state the source and whether they were captured inside the timed interval. If there are no images or raw
timing samples, say so. No extra capture is required.
