#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
uv sync --frozen --python 3.12
fetch_method() {
    local name="$1" url="$2" revision="$3"
    local folder=".upstream/$name"
    mkdir -p "$folder"
    git -C "$folder" init -q
    if ! git -C "$folder" cat-file -e "$revision^{commit}" 2>/dev/null; then
        git -C "$folder" fetch --depth=1 "$url" "$revision"
    fi
    git -C "$folder" checkout --detach "$revision"
}
fetch_method rax https://github.com/robot-agent-exploration/rax.git 4b577aa2ba0039ad01707ede236be9913274180e
fetch_method aspire https://github.com/NVlabs/ASPIRE.git fa00f0ef2bc1d91d594b9aa502c22133c9f538f7
