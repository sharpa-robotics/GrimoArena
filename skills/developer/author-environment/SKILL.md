---
name: author-environment
description: Create or modify Isaac Lab-Arena environments, scenes, tasks, success conditions, placement constraints and randomization. Turn reconstructed D01 scenes into runnable task JSON and open Task Preview after authoring. Use run-experiment to execute an existing evaluation.
---

# Author an Arena environment

Produce the smallest environment definition that expresses the request and follows a maintained
Arena example. Prefer configuration, then composition, then a small extension for a demonstrated gap.

## D01 scene and task output

For a D01 project, start with the supplied scene JSON and its assets. If the request includes
reconstruction from real images or missing physical parts, follow
[real2sim-reconstruction](../../user/real2sim-reconstruction/SKILL.md) for that work first.
Return here with the scene, asset and joint names, limits, units, workspace and tested contact
surfaces. Reuse finished assets. When both steps are requested, open one preview of the final result.

1. Deliver a loadable scene JSON. For a new task on a shared scene, put the complete configuration
   in `projects/<project>/scenes/<id>_<action>.json`. Reuse its USD references and prim paths.
   Preserve the base scene and existing task IDs. Adjust only relevant assets, `robot` and `viewer`.
   For a scene-only request keep it unscored. See the [scene loader](../../../scene_builder/config.py)
   and [Grimo T01 example](../../../projects/grimo/scenes/T01_return_desk_stationery.json).
2. For a task, write `task.id`, `name`, `instruction`, `episode_length_s` and `success`. Use
   [Arena criteria](../../../isaaclab_arena/tasks/task_success.py). Name ordered `milestones`,
   set `required` explicitly on each, and specify `hold_s` and `all_of` for stages and the final
   condition. Optional milestones can score without blocking success. Include `settled` and
   `max_speed_mps` where appropriate. Check prismatic positions in metres and revolute positions
   in radians. An initially released button needs a prior press before release can count.
3. Describe requested reset variation in `randomization` with enabled state, seed, placement mode
   and per-target ranges. Use the loader's coordinate conventions, relations and pose groups.
   Check support, reachability and collisions across resets. Keep permanent changes in the source
   JSON. Task Preview edits affect only the running session.
4. Validate with `load_scene_config`, check referenced names in the running scene and test a
   successful sequence, a near miss, broken holds and reset. Use the shared `TaskSuccessWindow`
   for a single trajectory. Report what was exercised by a robot, by external forces or by tests.

After creating or changing a D01 scene, task, success condition or randomization, **launch
[preview-d01-tasks](../../user/preview-d01-tasks/SKILL.md) by default** on the delivered JSON.
For example, preview Grimo T01 with the following command.

```bash
.venv/bin/python -m sharpa_d01.preview.task_preview --scene_config projects/grimo/scenes/T01_return_desk_stationery.json
```

Open the web panel and leave the desktop OVRTX window with D01 at Home. Verify the loaded file,
instruction, live stage counters, final rule and sampling bounds against the definition.
Task Preview has no episode deadline. Retain `task.episode_length_s` for evaluation and replay,
and verify stage holds in both modes. Keep custom actions out of the shared preview controls.
After testing, restore source settings and reset to a fresh trial. Hand off the JSON, checks, URL and
controls. Respect requests for files only or headless execution. If the desktop is unavailable,
report the limitation and exact launch command. Other embodiments keep their own validation path.
A reconstructed D01 scene may first get more furniture and object layouts from
[rearrange-scene](../../user/rearrange-scene/SKILL.md), before tasks are written; it explains how tasks written
afterwards reach every layout.

## Discover before extending

Use `rg --files` to find relevant concepts under `docs/pages/concepts/`, examples under
`isaaclab_arena_environments/` and `isaaclab_arena_examples/`, and implementations in
`isaaclab_arena/` or the relevant first-party extension. Inspect the checked-out source when docs
and examples differ; Arena's APIs are evolving.

Use any relevant Arena feature, including untagged classes and Python APIs outside registries.
`@agent_ready` filters the built-in environment generator's prompt catalogues; it does not restrict
coding agents. The references below are starting points, not an exhaustive feature inventory.
Inspect the [registries](../../../isaaclab_arena/assets/registries.py) for registered components.
Load registries only in the supported runtime after SimulationApp startup; imports can require USD.

Identify reusable components for each requirement before implementing. Check constructors and their
inheritance chains before adding capabilities. If reuse cannot express a requirement, name the
missing capability and add the smallest extension. Do not duplicate solvers, predicates, temporal
counters, reset loops, progress tracking, or variation systems that Arena already provides.

## Assemble from maintained sources

Read only the references relevant to the requested behavior:

- **Authoring surface:** start from a matching existing environment. For Python, follow the
  [maintained Maple-table factory](../../../isaaclab_arena_environments/pick_and_place_maple_table_environment.py)
  and [factory contract](../../../isaaclab_arena/environments/arena_environment_factory.py).
  Reuse [builder configuration](../../../isaaclab_arena/environments/arena_env_builder_cfg.py) for
  existing build and reset controls; keep environment configuration focused on the scene and task.
  For graph YAML, inspect the [schema](../../../isaaclab_arena/environment_spec/arena_env_graph_types.py)
  and [task conversion](../../../isaaclab_arena/environment_spec/arena_env_graph_task_conversion_utils.py)
  alongside `isaaclab_arena_environments/robolab/` examples. Choose Python when the graph cannot
  express the required semantics; a field parsing successfully does not prove it is consumed.
- **Assets and layout:** follow the example's ownership and scene composition. Use the existing
  [relations](../../../docs/pages/concepts/object_placement/relations.rst),
  [placement pools](../../../docs/pages/concepts/object_placement/pooled_placement.rst), and
  [validation workflow](../../../docs/pages/concepts/object_placement/validation.rst).
  Check asset identity, collision handling, reachability, physical support, and reset requirements.
- **Task semantics:** read [task composition](../../../docs/pages/concepts/task/concept_composite_tasks_design.rst)
  and [predicates and progress](../../../docs/pages/concepts/task/concept_progress_tracking_design.rst)
  for ordered milestones, current final conditions, simultaneous truth, temporal holds, and reporting.
  Reuse existing tasks and preserve their sensors and failure conditions.
- **Variations:** read the [variation concepts](../../../docs/pages/concepts/variations/variations.rst)
  and inspect asset constructors, including [object base classes](../../../isaaclab_arena/assets/object_base.py),
  for existing attachments before adding one. Verify names, units, and sampling timing against the
  relevant implementation in `isaaclab_arena/variations/`.
- **Companion Experiments:** follow the [Experiment concepts](../../../docs/pages/concepts/concept_arena_experiments.rst)
  and [variation example](../../../isaaclab_arena_environments/experiment_configs/droid_pnp_variations_experiment.yaml).
  Check effective defaults across every supplied Run and constraints in the
  [Run configuration](../../../isaaclab_arena/evaluation/arena_run.py). Keep variations opt-in and
  cameras optional unless requested. Keep execution settings separate from task semantics.

## Validate and hand off

Use the checkout's native `.venv/bin/python` or [dev-container](../dev-container/SKILL.md) as the host user,
[setup-arena](../../user/setup-arena/SKILL.md) for requested runtime preparation, and
[run-tests](../run-tests/SKILL.md) for pytest. Run lint and source inspection on the host.
If no runtime is ready, complete static review and report the limit; do not install dependencies
or claim runtime success. Authoring alone does not require policy rollouts or policy servers.

Check Python/YAML syntax, referenced constructors, registration, schema conversion, defaults, and
feature reuse without importing Arena on the host. In a ready runtime, build and reset the
environment, then use bounded direct steps for inspection. Use existing focused tests to check
changed success logic, temporal interruptions, and reset isolation across parallel environments.
Parsing or passive stepping alone does not establish task solvability.

For variation inspection, use the `--list_variations` path through
[run-experiment](../../user/run-experiment/SKILL.md). Check the
[Environment Runner](../../../isaaclab_arena/scripts/environment_runner.py) requirements before
using it for interactive inspection; do not assume it supports headless validation.

Finish with the reference example, reused features, any extension rationale, definition/configuration
paths, checks actually run, and remaining simulation validation. Keep this in the handoff; no extra
design document is required.
