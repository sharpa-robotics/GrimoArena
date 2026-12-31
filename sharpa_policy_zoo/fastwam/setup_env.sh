#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
task_uv="${UV_BIN:-uv}"
task_source=.upstream
task_commit=7faa71108368fbb3b6885649f112af607427a2d4
export GIT_LFS_SKIP_SMUDGE=1 DS_BUILD_OPS=0 MAX_JOBS=2
if [[ ! -d "$task_source/.git" ]]; then
    git clone --filter=blob:none --no-checkout "${FASTWAM_SOURCE_URL:-https://github.com/yuantianyuan01/FastWAM.git}" "$task_source"
fi
if ! git -C "$task_source" cat-file -e "$task_commit^{commit}" 2>/dev/null; then
    git -C "$task_source" fetch --depth 1 origin "$task_commit"
fi
git -C "$task_source" checkout --detach "$task_commit"
test "$(git -C "$task_source" rev-parse HEAD)" = "$task_commit"
"$task_uv" sync --frozen --no-install-project --python "${FASTWAM_PYTHON:-3.12}"
"$task_uv" pip install --python .venv/bin/python --no-deps --no-build-isolation -e "$task_source"
