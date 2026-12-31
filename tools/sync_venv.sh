#!/usr/bin/env bash
# Copyright (c) 2026, The Isaac Lab Arena Project Developers.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
printf 'Environment: %s/.venv\n' "$PWD"
if [[ -x .venv/bin/python ]]; then
    .venv/bin/python - <<'PY'
import json
import platform
from importlib.metadata import PackageNotFoundError, distribution

print(f"Python {platform.python_version()}")
for name in ("newton", "mujoco", "mujoco-warp", "ovrtx"):
    try:
        package = distribution(name)
    except PackageNotFoundError:
        print(f"{name} is not installed")
        continue

    version = package.version
    if name == "newton":
        source = json.loads(package.read_text("direct_url.json") or "{}")
        commit = source.get("vcs_info", {}).get("commit_id")
        if commit:
            version += f" (commit {commit})"
    print(f"{name} {version}")
PY
else
    echo "No .venv/bin/python found."
fi

printf 'Sync .venv with uv.lock of this checkout? [y/N] '
if IFS= read -r answer && [[ "$answer" == [yY] ]]; then
    UV_PROJECT_ENVIRONMENT="$PWD/.venv" exec uv sync --locked --extra dev
fi
echo "Nothing was changed."
