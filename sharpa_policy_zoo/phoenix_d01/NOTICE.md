# Source attribution

The adapter code was written for this repository. The standalone public D01
protocol was copied from `sharpa_policy_protocol` in this repository.
Original Apache-2.0 notices remain in the source files.

`configs/source_registry.json` is a copy of the Phoenix-MWA embodiment registry
`configs/embodiment_registry/local_robot37_arm18_capacity28_v1.json`, as it is stored
in the official pretrained checkpoint (MIT License, copyright (c) 2026 OpenPhoenix team,
copyright (c) 2026 Anyverse Dynamics). Only its `decision_document` text differs from the
file at the commit below.

Phoenix-MWA is an external dependency pinned by `UPSTREAM.lock.json` at
`ceaa5712419f5ff5d6f5baadac7192b24cc88fdd`. Its LICENSE, NOTICE and third-party
licenses accompany the checkout obtained by `scripts/bootstrap_upstream.py`.
Weights and datasets are separate inputs subject to their own licenses.

The source-only archive in `provenance/` preserves the exact 33 model/adapter
source files used by the training run. It contains no upstream checkout, model
weights, numeric trajectories, image data or credentials.
