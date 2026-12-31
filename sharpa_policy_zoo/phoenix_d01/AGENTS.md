# Phoenix D01

This is a standalone training package inside Sharpa Arena. Its Python package is
`src/phoenix_d01`; install and test it from this directory with the pinned upstream
checkout prepared by `scripts/bootstrap_upstream.py`.

Run CPU checks with CUDA hidden and bytecode disabled. Keep GPU tests, training,
cloud resource controls and remote messages outside ordinary code/test tasks.
Do not add cluster-specific orchestration (job ids, hosts, personal storage paths)
to this package; pass artifact paths as arguments.

Do not commit weights, data, feature caches, credentials, execution logs or local
virtual environments. Do not edit the external upstream checkout. Preserve the
source archive and SHA256 manifest under `provenance/`; source hashes are part of
cache/recipe/checkpoint identity, so formatting is a new code version even when
numerical behavior is unchanged.

The data contract (v3mix) is mobile69, three views, 32-step action windows for every row t < rows - 4 after the
manifest end_rows cut (tail actions and frames repeat the last row and are masked), arm/hand labels relative to
the current measured state with torso/base absolute, and train-only q01/q99 statistics of those labels mapped to
[-5, 5]. Public policy responses contain absolute targets.
