---
name: evaluate-d01-rua
description: Run Direct-RUA on D01 Grimo24 with live model calls and a per-episode time budget. The simulation pauses during model calls by default and can optionally keep running. Use for direct visual or tactile evaluation. RAX and ASPIRE use the frozen agent workflow.
---

# Evaluate Direct-RUA

Use the [RUA runtime guide](../../../sharpa_policy_zoo/rua/README.md) for Arena assets, policy dependencies, account setup and the separate-host client. Run from the repository root. Use the same revision on both hosts. Keep credentials and model traces private.

1. Select the requested tasks, conditions and layouts. The default track is `mobile_stereo`. For `mobile_stereo_tactile`, verify the live force and deform3 profiles. Default to one environment per GPU. Use `--num-envs N` for up to N isolated Arena processes on one GPU. Each episode has a fresh policy, conversation and budget. Local requests can overlap. A single external `--stdio` client serializes requests. Record concurrency alongside latency. Use the packaged reset pose or the same `--robot-config` JSON as RAX and ASPIRE. Direct-RUA uses raw observations, calibration and complete 69-value action frames. Skip exploration and tool setup. Do not enable SAM3, FastStereo, interpolation or action completion.
2. Match the requested scope in the plan and execution commands. Use comma-separated `--tasks` and `--conditions` lists. Omitted selections default to all 24 tasks, all three conditions and 50 layouts each (3,600 episodes). A keeps the recorded scene, B varies lighting, and C varies the background and materials. For a short run of 72 episodes (24 tasks × 3 layouts) use `--conditions A --layouts 3`.
   - Use `--layouts N` for the first N layouts per task and condition. N can be any integer from 1 to 50. Grimo generates complete variant groups and RUA executes each layout separately.
   - Use `--layout-index K` instead for a specific zero-based layout. Preserve the original placement seed, visual variant, material bindings and physics.
   - C needs Python USD bindings, which Arena's `.venv` has, and the HDR and floor textures on the evaluation host. Download them (about 100 MB) and include both paths even during planning:

     ```bash
     uvx hf download Sharpa-Robotics/GrimoArena-assets --repo-type dataset --include "evaluation/*" --local-dir "$DOWNLOADS"
     HDR=$DOWNLOADS/evaluation/hdr FLOORS=$DOWNLOADS/evaluation/floors
     ```

3. Generate a plan in a fresh directory. Check `runs.json` for one run per requested task, condition and layout, with `dynamic_latency: false` and `rua.paused_budget_s: 3600` for the paused version, or `dynamic_latency: true` for the unpaused one. Verify the requested concurrency in `runs.json` under `num_envs`. Each process in `plan.yaml` still has one environment and one episode. This example plans 15 episodes. Execute the requested scope on an authorized GPU with a fresh output directory. The reference model is `gpt-6.3-astra` with `xhigh` effort.

```bash
.venv/bin/python -m sharpa_policy_zoo.rua.evaluate --tasks T21 --conditions A,B,C --layouts 5 \
  --hdr_dir "$HDR" --floor_dir "$FLOORS" --dry-run --out outputs/rua-plan
.venv/bin/python -m sharpa_policy_zoo.rua.evaluate --tasks T21 --conditions A,B,C --layouts 5 \
  --hdr_dir "$HDR" --floor_dir "$FLOORS" --out outputs/rua-eval
```

4. Choose how model time counts. Use the paused version unless the user asks for a running simulation. Do not ask.

   | | Paused (default) | Unpaused (optional) |
   | --- | --- | --- |
   | Flag | none | `--dynamic-latency` |
   | During a model call | The simulation stops. | The simulation runs on for the measured time. The robot holds its joint targets with the base stopped. |
   | Episode limit | Model request seconds, including the first turn and retries, plus executed steps divided by 30 stay strictly below 3,600 seconds. | 3,600 seconds of simulation, waiting included |
   | Success rate to report | All successes | `Unpaused Task Limit` in `success_by_budget`: success within 3 times the longest recording, waiting included |

   In the paused version the remaining budget bounds each request. Initialization and elapsed wall time for executing steps are excluded. Use a separate `--out` for each version. For a comparison, keep the tasks, conditions and layouts of the paused run.
5. Verify each expected task, condition and seed combination has one scored episode in `episodes.json`. Check `budget_seconds`, `model_seconds`, `simulation_seconds` and `budget_exhausted` for the default mode. Preserve scored failures. Identify missing Arena results separately and retry only authorized interrupted episodes in fresh directories.
6. State whether the simulation was paused or unpaused, and never merge the two. Report counts and success rates by condition, by layout and overall from `summary.json` and `report.md`. Label task-limit and 5/10/30/60-minute breakdowns as simulation time. Distinguish episode budget exhaustion, control faults and model request timeouts. Use the client traces for predicted chunk lengths and model durations. Keep wall time separate. State the model and effort from `rua` in `runs.json`, or from the client log with a separate client.
7. Report tokens and estimated cost by condition and overall, each as a total and a mean per episode.
   - **Tokens (M):** sum `usage` over the decisions in each episode's `turns.jsonl`. With a separate `--stdio` client, use its `--log` file. That file mixes all episodes and does not name them, so run one condition per client command to get totals by condition. Report uncached input (`inputTokens` minus `cachedInputTokens`), cached input and output (`outputTokens`) separately.
   - **Cost (USD):** multiply the three sums by the model's current API prices per million tokens and add them before rounding. State the prices with the result. The Grimo24 reference results use `gpt-6.3-astra` at $8 for uncached input, $0.40 for cached input and $40 for output.
   - Requests that failed, timed out or were cancelled at the budget have no `usage`. Count the rows of the sibling `.requests.jsonl` whose `status` is not `ok`, plus decisions with a null `usage`, and report them as missing. Never treat them as zero. The token and cost totals are then lower bounds.
