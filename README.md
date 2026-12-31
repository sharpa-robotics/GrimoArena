<div align="center">

# GrimoArena

### Robot-Use Agents or Imitation Learning?<br>A Benchmark Suite for Mobile Dexterous Manipulation

[![IsaacSim](https://img.shields.io/badge/IsaacSim-6.2.0-silver.svg)](https://docs.isaacsim.omniverse.nvidia.com/latest/index.html)
[![IsaacLab](https://img.shields.io/badge/IsaacLab-3.0.0-silver.svg)](https://github.com/isaac-sim/IsaacLab)
[![Python](https://img.shields.io/badge/python-3.12-blue.svg)](https://docs.python.org/3/whatsnew/3.12.html)
[![Linux](https://img.shields.io/badge/platform-linux--64-orange.svg)](https://releases.ubuntu.com/22.04/)
[![License](https://img.shields.io/badge/license-Apache--2.0-yellow.svg)](LICENSE.md)

[Tutorial](https://sharpa-robotics.github.io/grimo-arena/tutorial.html) ·
[Tasks](https://sharpa-robotics.github.io/grimo-arena/#tasks) ·
[Leaderboard](https://sharpa-robotics.github.io/grimo-arena/leaderboard.html) ·
[Dataset](https://huggingface.co/datasets/Sharpa-Robotics/GrimoArena) ·
[Checkpoints](https://huggingface.co/Sharpa-Robotics/GrimoArena-checkpoints)

<img src="docs/images/grimo_arena_room.jpg" alt="The simulated home of GrimoArena, with the Sharpa Droid D01 shown at eleven tasks in one composite image" width="800">

</div>

GrimoArena puts the Sharpa Droid D01, a wheeled robot with two five-finger hands and tactile fingertips, into a
simulated home and asks it to do 24 household tasks. It runs on NVIDIA Isaac Lab and extends
[Isaac Lab-Arena](https://github.com/isaac-sim/IsaacLab-Arena). One interface serves both robot-use agents and imitation
learning, so their results are directly comparable.

| | |
|---|---|
| **Robot** | 66 joints: two 7-DoF arms, two 22-DoF hands, torso and neck, on a wheeled base |
| **Sensors** | Stereo head camera, two wrist cameras, force and deformation on all ten fingertips |
| **Tasks** | 24 tasks: rearrangement, articulation, assembly, tool use and whole-body coordination |
| **Dataset** | [2,400 teleoperated demonstrations](https://huggingface.co/datasets/Sharpa-Robotics/GrimoArena), 100 per task, in HDF5 |
| **Evaluation** | 50 layouts per task under three public conditions: A baseline, B lighting, C scene |
| **Imitation learning** | ACT, DP, π0, π0.5, GR00T N1.7, DM0.5, LingBot-VLA, MolmoAct2, FTP-1, FastWAM, TouchWAM, OpenWAM, InternW0-Δ, Phoenix-MWA |
| **Checkpoints** | [Trained weights](https://huggingface.co/Sharpa-Robotics/GrimoArena-checkpoints) of all 14 imitation learning policies |
| **Robot-use agents** | RAX and ASPIRE write a program for a task; Direct-RUA acts through live model calls |

## Skills

GrimoArena is meant to be used through a coding agent such as Claude Code or Codex. The skills are in the repository, so
there is nothing to install. Clone it and start the agent in its folder:

```bash
git clone https://github.com/sharpa-robotics/GrimoArena.git grimo-arena && cd grimo-arena
claude   # or: codex
```

Type `/` (`$` in Codex) to list the skills, and start with this one:

```text
/setup-arena Set up GrimoArena and verify the simulator.
```

### Get started

| Skill | What it does |
|---|---|
| [`/setup-arena`](skills/user/setup-arena/SKILL.md) | Installs GrimoArena with uv or Docker and checks that the simulator runs |

### Scenes and tasks

| Skill | What it does |
|---|---|
| [`/preview-d01-tasks`](skills/user/preview-d01-tasks/SKILL.md) | Opens any scene or task with D01 and a live task page, for interactive testing |
| [`/real2sim-reconstruction`](skills/user/real2sim-reconstruction/SKILL.md) | Rebuilds a room or object from photos, with joints, colliders and physics |
| [`/author-environment`](skills/developer/author-environment/SKILL.md) | Writes or changes scenes and tasks: success stages, time limit and randomization |
| [`/rearrange-scene`](skills/user/rearrange-scene/SKILL.md) | Draws new layouts of any scene: furniture moved in groups, objects onto free surfaces |

### Data

| Skill | What it does |
|---|---|
| [`/visualize-d01-recording`](skills/user/visualize-d01-recording/SKILL.md) | Opens one demonstration in rerun: 3D, joints, tactile signals and cameras |
| [`/agentic-trajectory-gen`](skills/user/agentic-trajectory-gen/SKILL.md) | Plans and runs manipulation through the D01 agent and keeps the runs that work |

### Policies

| Skill | What it does |
|---|---|
| [`/explore-d01-agent-policy`](skills/user/explore-d01-agent-policy/SKILL.md) | Lets RAX or ASPIRE explore one task within a budget and freezes the program it picks |
| [`/evaluate-d01-agent-policy`](skills/user/evaluate-d01-agent-policy/SKILL.md) | Scores a frozen RAX or ASPIRE program under conditions A, B and C |
| [`/evaluate-d01-rua`](skills/user/evaluate-d01-rua/SKILL.md) | Runs Direct-RUA with live model calls on the Grimo tasks and scores it |
| [`/train-d01-policy`](skills/user/train-d01-policy/SKILL.md) | Trains an imitation learning policy on the demonstrations and starts its policy server |
| [`/visualize-d01-policy-vs-gt`](skills/user/visualize-d01-policy-vs-gt/SKILL.md) | Plays a policy's action chunks against the recording in rerun |
| [`/evaluate-d01-policy`](skills/user/evaluate-d01-policy/SKILL.md) | Scores a policy in closed loop on the Grimo tasks under conditions A, B and C |

The public evaluation has conditions A, B and C. The leaderboard uses its own layouts, lightings and scenes and also
includes a fourth condition, D (hard). These are not published, so scores under the public setting do not compare with it.

To run the commands yourself, see [imitation learning policies](sharpa_policy_zoo/README.md),
[RAX and ASPIRE](sharpa_bench/agents/README.md), [Direct-RUA](sharpa_policy_zoo/rua/README.md) and
[adding your own policy](sharpa_policy_protocol/README.md).

### Checks and reports

| Skill | What it does |
|---|---|
| [`/report-scene-layout-acceptance`](skills/user/report-scene-layout-acceptance/SKILL.md) | Compares a rebuilt scene with the real photos and reports each difference |
| [`/report-randomization-acceptance`](skills/user/report-randomization-acceptance/SKILL.md) | Resets a task many times and checks every draw against its random ranges |

### For contributors

| Skill | What it does |
|---|---|
| [`/commit-and-pr`](skills/developer/commit-and-pr/SKILL.md) | Commits and opens pull requests by the repository's rules |
| [`/draft-pr-review`](skills/developer/draft-pr-review/SKILL.md) | Turns review findings into a pending pull request review |

## Installation

`/setup-arena` runs these steps for you. Requires 64-bit Linux (Ubuntu 22.04 or later), an NVIDIA RTX GPU,
[uv](https://docs.astral.sh/uv/) and [Git LFS](https://git-lfs.com). We use an RTX 4090 with driver 580.

```bash
git clone https://github.com/sharpa-robotics/GrimoArena.git grimo-arena
cd grimo-arena

# Robot, room and object models (about 1 GB), then Isaac Lab
git lfs install
git lfs pull
git submodule update --init --recursive

# Locked environment with Isaac Sim, Isaac Lab and Newton
uv sync --extra dev
export OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y

# Check the installation
.venv/bin/python -m sharpa_d01.diagnostics
```

Docker is also supported; see the [setup skill](skills/user/setup-arena/SKILL.md).

## Dataset, checkpoints and assets

| Hugging Face repository | Contents | Size |
|---|---|---|
| [GrimoArena](https://huggingface.co/datasets/Sharpa-Robotics/GrimoArena) | The 2,400 demonstrations, one folder per task | 878 GB |
| [GrimoArena-checkpoints](https://huggingface.co/Sharpa-Robotics/GrimoArena-checkpoints) | Weights of the 14 imitation learning policies, one folder each | 228 GB |
| [GrimoArena-assets](https://huggingface.co/datasets/Sharpa-Robotics/GrimoArena-assets) | Backgrounds and floors for condition C, RAX and ASPIRE programs, evaluation videos | 8 GB |

Download only what you need:

```bash
# Demonstrations of one task
uvx hf download Sharpa-Robotics/GrimoArena --repo-type dataset --include "T01_*/*" --local-dir ~/grimo_data

# Weights of one policy
uvx hf download Sharpa-Robotics/GrimoArena-checkpoints --include "pi0/*" --local-dir ~/grimo_checkpoints

# Backgrounds and floors for condition C, in the folder where the evaluation looks for them
uvx hf download Sharpa-Robotics/GrimoArena-assets --repo-type dataset --include "evaluation/*" --local-dir ~/sharpa_bench
ln -s evaluation ~/sharpa_bench/assets_open
```

## Preview a task

```bash
.venv/bin/python -m sharpa_d01.preview.task_preview --scene T10_plate_to_rack.json
```

A window shows D01 in the room, and the page at `http://127.0.0.1:8790` shows the instruction, the stages reached and the
randomization. Hold `Ctrl` and drag with the right mouse button to pull an object.

## How policies connect

Every policy is evaluated through one interface: the imitation learning policies, RAX, ASPIRE and Direct-RUA all run
behind a `PolicyServer` in their own process and environment.

```mermaid
flowchart LR
    policy["Your policy<br/>PolicyModel"] --- server["PolicyServer"]
    server <-- "observations and actions<br/>over websocket" --> runner["Experiment runner<br/>tasks, scoring, report"]
    runner --- env["D01 in simulation<br/>many environments at once"]
```

To add a policy, implement `PolicyModel` from the [policy interface](sharpa_policy_protocol/README.md); no simulator code
changes. To drive a single simulation step by step from your own Python code instead, use
[`open_agent`](sharpa_d01/interface/README.md). It is not used for evaluation.

## Repository layout

| Path | Contents |
|---|---|
| `projects/grimo/` | The 24 task scenes, evaluation settings and reports |
| [`sharpa_d01/`](sharpa_d01/README.md) | D01 robot, cameras, tactile sensing, control, task preview and experiment runner |
| `scene_builder/` | Scene files, randomization and placement |
| [`sharpa_policy_protocol/`](sharpa_policy_protocol/README.md) | Interface between policies and the simulator |
| `sharpa_policy_zoo/` | Policies and agents, each with its own environment |
| `sharpa_bench/` | Training launcher, offline evaluation and agent programs |
| `skills/` | Agent skills |
| `tools/` | Maintenance scripts |

`isaaclab_arena*/`, `docs/`, `docker/` and `submodules/` come from Isaac Lab-Arena, the framework this repository extends.

## License

The code is released under the [Apache 2.0 License](LICENSE.md).

The robot, room and object models and the task scenes are for non-commercial use under
[CC BY-NC 4.0](sharpa_d01/assets/LICENSE.md). So are the dataset, the checkpoints, the RAX and ASPIRE programs and the
floor textures; the HDR maps are CC0 from Poly Haven. Brand names and logos on the objects belong to their owners and are
not covered by the license.

The four control libraries of the simulated D01 and their parameters are for non-commercial use under
[PolyForm Noncommercial 1.0.0](sharpa_d01/control/native_sdk/LICENSE.md).

Checkpoints also follow the terms of the weights they were fine-tuned from. Isaac Sim includes components under
[NVIDIA's own terms](https://docs.isaacsim.omniverse.nvidia.com/latest/common/NVIDIA_Omniverse_License_Agreement.html),
and the pretrained weights of each policy keep the license of their authors; see the
[list of weights](sharpa_policy_zoo/README.md#pretrained-weights).

## Citation

```bibtex
@techreport{sharpa2026grimoarena,
  title       = {GrimoArena: Robot-Use Agents or Imitation Learning? A Benchmark Suite for Mobile Dexterous Manipulation},
  author      = {{Sharpa Robotics}},
  institution = {Sharpa Robotics},
  year        = {2026}
}
```

## Acknowledgements

GrimoArena extends [Isaac Lab-Arena](https://github.com/isaac-sim/IsaacLab-Arena) and builds on
[Isaac Lab](https://github.com/isaac-sim/IsaacLab), [Isaac Sim](https://developer.nvidia.com/isaac/sim) and
[Newton](https://github.com/newton-physics/newton). We thank their authors and the authors of the policies and agents
included here.
