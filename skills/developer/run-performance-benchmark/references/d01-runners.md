# Output Fields of the Existing D01 Tools

This file helps interpret existing D01 output. It does not define default presets or test parameters.
The user's test task decides which entry point and parameters to use. Check the descriptions below against the current
implementation.

## `sharpa_d01/benchmarks/run.py`

| Raw field | How to record it |
| --- | --- |
| `num_envs`, `physics_dt`, `control_dt`, `decimation`, solver fields | Put in the snapshot of effective parameters |
| `motion`, `control_processing`, `control_backend`, `control_command_guard` | Motion and control parameters |
| `robot_config`, `scene_config`, `robot_usd` | Configuration sources. Also record the actual content or a content identifier |
| `camera_shapes`, `camera_count`, `camera_output_device`, `camera_backend` | Actual camera configuration, separate from the preview's `render_backend` |
| `camera_fps_requested` | Configured sampling rate in simulation time, not the measured wall-clock FPS |
| `steps`, `warmup_steps`, `rollout_seconds` | Counts and timing. Treat `steps` as completed steps only with sufficient evidence that the run finished |
| `batch_steps_per_second`, `env_steps_per_second`, `single_env_real_time_factor` | Keep the metrics under the same names with their raw source |
| `camera_fps_per_env_per_camera`, `camera_sample_rate_sim_hz` | Keep the metrics under the same names. Separate wall-clock time from simulation time |
| `camera_capture_mean_ms`, `camera_capture_p95_ms` | Available statistics of camera capture latency. They cover the whole batch of four cameras in all environments |
| `control_step_p95_ms` | Available statistic of control step latency |
| `startup_seconds` | `startup_time_s`. State its boundaries as implemented |
| `sampled_process_vram_peak_mib`, `vram_sampling_period_seconds` | Sampled peak and sampling interval. Do not call it an exact instantaneous peak |
| `timing_mode_requested`, `timing_mode` | Record the requested and the actual timing mode separately |
| `health`, `motion_cycle_covered_all_envs`, `camera_frame_counts_verified` | Results of existing checks. No extra checks are required |
| `diagnostic_trace`, `viewport_snapshots`, `window_enabled` | Whether each is enabled and whether it falls inside the timed interval |

Details of the current implementation:

- The motion trajectory policy in `run.py`, and the test policy in camera mode that averages states and images, are not
  neural network inference. Record the run mode by its actual purpose, for example as a scripted motion performance
  test. Do not label it policy inference or evaluation only because the code uses a policy.
- With cameras and `synchronized`, the tool records camera capture and control step times and synchronizes at every
  step.
- `throughput` synchronizes only at the boundaries of the measured interval and gives no per-step latency samples.
- Without cameras, the tool does not record per-step control latency even when `synchronized` is requested. Record what
  it actually did.
- The total time includes periodic health checks. Each control step sample ends before the health check that follows it.
- Only some latency statistics are exported. Do not make up a mean, p50 or raw samples that were not exported.

Additional conversions for the eight-column results table:

- Aggregate real-time factor: when all environments advance together, compute
  `num_envs * single_env_real_time_factor`.
- VRAM in GiB: compute `sampled_process_vram_peak_mib / 1024`. It is still a sampled process peak.
- Total time: once the steps are confirmed as completed, compute `1000 * rollout_seconds / steps`. Label it as amortized
  time in ms/control step. It is not `control_step_p95_ms`.
- Camera capture time: compute `camera_capture_mean_ms * camera_capture_batches / steps` only when the samples of
  `camera_capture_mean_ms` are confirmed to cover exactly all `camera_capture_batches` of the same measured interval, as
  wall-clock intervals that do not overlap.
- Other pipeline time: under the same conditions, subtract the camera capture time from the total time. Throughput mode
  has no camera timing samples, so mark both the camera time and the other time as not measured. Do not substitute the
  inverse of camera FPS or the capture p95. With cameras off, show "not applicable" as the protocol says. The other
  pipeline time may then equal the total time.

## Sweep and head stereo encoding entry points

`sharpa_d01/benchmarks/sweep.py`: link each result to its own environment count, actual parameters, log and status.
This entry point has no `--timing_mode` argument. Do not guess the timing mode of the child process from the parent
command.

`sharpa_d01/benchmarks/stereo_camera_timing.py`: keep its existing capture and control samples, resolution and encoding
configuration. Separate the boundaries of CPU calls, GPU events, image delivery and encoding completion. Label the GPU
wait diagnostic segment separately from the normal measurement. These results do not include network latency or headset
display latency.

Other D01 test entry points can also use this protocol. Map their actual fields and measured scope. They do not have to
move to the entry points above. When the raw results lack code, hardware or effective configuration information, add it
from evidence of that time. Mark it as unknown when it cannot be obtained.
