---
name: run-tests
description: Runs the GrimoArena unit tests and the Isaac Lab-Arena pytest suite across its three required phases (no-cameras, with-cameras, with-subprocess), in the native .venv or inside the running isaaclab_arena Docker container. Use when the user asks to run the tests, test their changes, verify the test suite passes, check whether a change broke anything (e.g. "did I break anything", "do the tests still pass", "is everything still working"), run only one specific phase (e.g. "run Phase 1", "run only the no-camera tests", "skip the camera and subprocess tests"), or run coverage for a specific module.
argument-hint: "[grimo|phase1|phase2|phase3]"
allowed-tools: Bash(docker exec *) Bash(docker ps *) Bash(.venv/bin/python -m pytest *)
---

# Run Tests

**Default (no argument):** run the GrimoArena tests, then all three phases in order.
**`grimo`:** GrimoArena's own tests only.
**`phase1`:** no-cameras, no-subprocess only.
**`phase2`:** with-cameras only.
**`phase3`:** with-subprocess only.

The three phases run mutually exclusive sets of tests (selected via different pytest marker filters) and must be invoked separately. For a full pre-PR run, every phase must pass before moving on to the next.

## Choose the runtime

Use the native `.venv` when it exists, or the running Docker container. The phase commands below are written for Docker. For the native runtime, run the same pytest arguments from the repository root:

```bash
OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y .venv/bin/python -m pytest -sv \
  -m 'not with_cameras and not with_subprocess' isaaclab_arena/tests
```

The Docker commands run inside the already-running container via `docker exec`. Each clone of the repo on the host system has its own container, so at the start of a session resolve the one mounting this clone into `ARENA_CONTAINER` (empty = none running — use the `dev-container` skill first):

```bash
ARENA_CONTAINER=$(docker ps --filter "volume=$(git rev-parse --show-toplevel)" --format '{{.Names}}' | head -1)
```

Run the phase commands below in that same shell so `$ARENA_CONTAINER` stays set (or substitute the literal name).

## GrimoArena tests

These tests cover the D01 robot, the Grimo tasks, the policy interface and the evaluation. They start no simulator but need a CUDA GPU, and take one to two minutes. Run them after a change in any of these folders:

```bash
.venv/bin/python -m pytest -q sharpa_d01/tests sharpa_d01/evaluation/tests \
  sharpa_bench/tests sharpa_bench/agents/tests \
  projects/grimo/tests projects/grimo/evaluation/tests sharpa_policy_protocol/tests
```

In Docker, pass the same folders to `isaaclab.sh -p -m pytest`, as in the phases below. The tests in `sharpa_policy_zoo/` need the environment of their policy, see [sharpa_policy_zoo/README.md](../../../sharpa_policy_zoo/README.md).

## Phase 1 — no cameras, no subprocess

The fastest of the three. Useful on its own when iterating on changes that don't touch rendering or subprocess paths.

```bash
docker exec "$ARENA_CONTAINER" su $(id -un) -c \
  "cd /workspaces/isaaclab_arena && \
   isaaclab.sh -p -m pytest -sv \
   -m 'not with_cameras and not with_subprocess' isaaclab_arena/tests"
```

## Phase 2 — with cameras

```bash
docker exec "$ARENA_CONTAINER" su $(id -un) -c \
  "cd /workspaces/isaaclab_arena && \
   isaaclab.sh -p -m pytest -sv \
   -m 'with_cameras and not with_subprocess' isaaclab_arena/tests"
```

## Phase 3 — with subprocess

```bash
docker exec "$ARENA_CONTAINER" su $(id -un) -c \
  "cd /workspaces/isaaclab_arena && \
   isaaclab.sh -p -m pytest -sv \
   -m 'with_subprocess' isaaclab_arena/tests"
```

## Run a single test file or function

```bash
# single file
docker exec "$ARENA_CONTAINER" su $(id -un) -c \
  "cd /workspaces/isaaclab_arena && \
   isaaclab.sh -p -m pytest isaaclab_arena/tests/test_asset_registry.py"

# single function
docker exec "$ARENA_CONTAINER" su $(id -un) -c \
  "cd /workspaces/isaaclab_arena && \
   isaaclab.sh -p -m pytest isaaclab_arena/tests/test_asset_registry.py::test_default_assets_registered"
```

## On failure

1. Report the failing group or phase and the first failing test (file, function, and one-line error).
2. Stop. Do not run later phases until the failure is investigated.
3. If the failure looks unrelated to recent changes, run the same test in isolation to confirm.

A run is "all green" only when the GrimoArena tests and all three phases pass with no failures or errors.
