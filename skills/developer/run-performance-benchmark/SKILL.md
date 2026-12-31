---
name: run-performance-benchmark
description: Record the run mode (policy inference, evaluation, scripted motion and so on), the actual parameters, and a snapshot of code and runtime for D01 performance tests, and report FPS, timing and results in one standard format. Use to record D01 performance test results, or to organize and compare existing ones. It does not prescribe test parameters, default presets or an execution strategy. Do not use for other robots or generic Arena tests.
---

# Recording and Reporting D01 Performance Tests

This skill only records the actual conditions of a D01 test and standardizes its output. Users may choose different
parameters, entry points and measurement methods. Each result must state which parameters were used, what was measured,
and what each metric means.

## Scope

- When the user asks for a D01 performance test, run it the way the user planned it and record the results with this
  skill.
- When the user only asks to organize or compare existing results, work from the existing evidence. Do not rerun a test
  just to fill in missing fields.
- There is no default test set. This skill does not prescribe camera switches, resolution, environment count, seed,
  warmup, steps, repeats, synchronization, concurrency, timeout or screenshot timing. It does not require measuring both
  throughput and latency.
- For a parameter the user did not specify, keep the actual default of the chosen entry point and record the effective
  value. Ask the user only when a key intention is unclear. Do not change test parameters, add measured segments or
  change the execution strategy to fit this skill.

## Recording Steps

1. Read the [output protocol](references/protocol.md). To interpret the output of the existing D01 tools, also read the
   [D01 field notes](references/d01-runners.md). The current code takes precedence over the notes.
2. State the run mode (policy inference, evaluation, scripted motion test and so on), the exact scene or task, and the
   action source. Record which components were enabled and which of them the measurement covers. Save the full command,
   the effective parameters, the configuration sources, the code version, and the hardware and software information.
   Parameters include both defaults and overrides, not only the command-line arguments the user typed. Keep requested
   values separate from effective values.
3. Record the actual timing boundaries and method. State whether warmup, initialization, GPU synchronization, cameras,
   the policy, screenshots and recording are included. Keep the original measurement method. If only the CPU submission
   time can be confirmed, label it as such. Do not call it GPU completion latency.
4. Keep the raw results and existing logs. Write a `result.json` with a parameter snapshot as the protocol describes,
   and a readable report from the [report template](assets/report-template.md). Existing folders and file names may
   stay. Link them by path.
5. Check that the numbers in the report match the raw results and that the parameters in the report match the snapshot.
   Record existing health checks, frame count checks, exit codes and failure reasons. Mark checks that were not run as
   unknown. Do not add tests on your own.
6. When comparing several results, show the parameters and differences of each one. Different configurations may share a
   table. Do not hide differences in conditions, and do not attribute the effect of several changes to one of them.

## Output Rules

- In the test conditions, give `Configured env.step rate (Hz)` and `Configured physics rate (Hz)` a separate row each.
  Compute them from the actual `control_dt` and `physics_dt`, and state the time step. Do not mix them with rates
  measured in wall-clock time.
- Every result must state its run mode and its scene or task. "D01", "no window" or a GPU model alone does not describe
  the test. When a report covers different modes, group the results or add mode and scene columns. Do not force a
  combination such as "evaluation with policy inference" into a single category.
- The results table has at least eight columns: environments, FPS per environment per camera, VRAM (GiB), real-time
  factor per environment, aggregate real-time factor, camera capture time, other pipeline time, and total time. Label
  units and definitions as the output protocol says. Do not drop a column when its value is missing.
- For FPS, state what is counted and the time base. For ms, state the measured interval and the statistic.
- FPS per environment per camera is the number of new images from one camera in one environment divided by wall-clock
  seconds. It is neither the total frame rate nor the configured sampling rate in Hz. When rates differ between
  environments or cameras, list them separately.
- Mark values that were not measured, do not apply or cannot be determined as such. Do not invent data, and do not infer
  past parameters from current defaults.
- Keep failures, timeouts, anomalies and partial results, and label their status. Recording a status does not change the
  rest of the user's test plan.
- The number of repeats is not limited. Keep the record of every repeat. In a summary, state the grouping conditions and
  the calculation.
- This skill provides a recording format and checking steps. The runners do not write these files automatically, and
  there is no schema validator. Add only information that can be verified, and explain what is missing.
