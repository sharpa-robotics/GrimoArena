#!/usr/bin/env bash
# Copyright (c) 2026, The Isaac Lab Arena Project Developers.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Launch the full Isaac Sim GUI using this checkout's native environment.
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
python_bin="$repo_root/.venv/bin/python"

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
    echo "Usage: $0 [Isaac Sim arguments...]"
    echo "Start Isaac Sim in the background using this checkout's .venv."
    echo "Logs are saved under \${XDG_STATE_HOME:-\$HOME/.local/state}/isaac-sim/."
    exit 0
fi

if [[ "$EUID" -eq 0 ]]; then
    echo "Run this script as your normal user, without sudo." >&2
    exit 1
fi
if [[ ! -x "$python_bin" ]]; then
    echo "Missing Python environment: $python_bin" >&2
    echo "Follow docs/pages/quickstart/installation.rst to set up the native runtime." >&2
    exit 1
fi
if [[ -z "${DISPLAY:-}" && -z "${WAYLAND_DISPLAY:-}" ]]; then
    echo "No desktop display found. Run this script from a desktop session." >&2
    exit 1
fi

log_dir="${XDG_STATE_HOME:-$HOME/.local/state}/isaac-sim"
mkdir -p -- "$log_dir"
log_path="$(mktemp "$log_dir/launch-$(date +%Y%m%d-%H%M%S)-XXXXXX.log")"

cd -- "$repo_root"
export OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y
# Use the interpreter directly because generated entry points can contain stale paths.
nohup "$python_bin" -u -c 'from isaacsim import main; main()' "$@" \
    >"$log_path" 2>&1 </dev/null &
sim_pid=$!

echo "Starting Isaac Sim (PID: $sim_pid). The window may take a moment to load."
echo "Log: $log_path"
sleep 2
if ! kill -0 "$sim_pid" 2>/dev/null; then
    echo "Isaac Sim exited during startup. Check the log:" >&2
    tail -n 30 -- "$log_path" >&2
    exit 1
fi
