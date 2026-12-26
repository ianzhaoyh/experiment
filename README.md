# PEGS

PEGS is a simulated tabletop benchmark for precision peg and connector insertion. A Franka Panda starts with an empty gripper and the part resting on the table. An episode begins before grasping and covers pickup, transport, alignment and insertion. The mating geometry and per-side clearance specify the difficulty of the fit. Clearance describes the parts.

PEGS uses the Panda tabletop simulation and perception setup from FINEST, with PEGS-specific tabletop resets, task profiles, and collision assets generated or adapted with mjfit. The checked-in MJCF and asset metadata define the instances shipped here. The external projects document the simulator and geometry generator. [FINEST](https://awilekong.github.io/FINEST/) · [mjfit](https://github.com/younghyopark/mjfit)

The clone includes the simulator snapshot, the PEGS assets and the fixed seed splits. To install the simulator and download the two pinned baseline checkouts on a Linux host, run the following after installing Python 3.11, Git, uv and Node 22 (at least 22.19).

```bash
git clone https://github.com/ianzhaoyh/experiment.git
cd experiment
bash scripts/setup.sh
bash scripts/pegs_python.sh verify-layouts splits/main_test.tsv --one-per-setting
```

Follow the [two-baseline operator handoff](docs/start-here.md) for camera checks, model login and assigned episodes.

![PEGS scene and a complete tabletop-to-insertion episode](docs/pegs-overview.png)

## Current runs

The runs of our method and of the five baselines for the paper (which tasks, seeds, models and reasoning effort, how to start them and which results to return) are in [`docs/our-runs.md`](docs/our-runs.md) (Chinese), with the same plan for scripts in [`experiments.json`](experiments.json) and the seeds in [`splits/main_test.tsv`](splits/main_test.tsv).

## Tasks

| Part family | Loose clearance per side (µm) | Tight clearance per side (µm) | Evaluation status |
|---|---:|---:|---|
| Round peg | 100 | 20 | Main suite |
| Square peg | 100 | 20 | Main suite |
| Triangular peg | 100 | 50 | Main suite |
| Pentagonal peg | 100 | 50 | Main suite |
| Octagonal peg | 100 | 50 | Main suite |
| USB-A | 100 | 50 | Main suite |
| USB-C | 50 | 40 | Main suite |
| HDMI | 80 | 40 | Main suite |
| RJ45 | 100 | 50 | Asset available, main evaluation paused |

The main suite has **8 part families and 16 clearance settings**. RJ45 is supplied as an extension. The USB-C and HDMI settings preserve the dimensions of the actual evaluated assets. The benchmark version should be changed if the fixture, reset or contact model changes.

## Evaluation

The common comparison uses one tabletop episode per fixed test seed. The goal is a stable full insertion within **1,800 control steps** at **20 ms per control step**. The common VLM configuration is GPT-6 Astra high with no limit on model replies and measured wall-clock time. Each method uses its declared observation and tool interface. Ground-truth geometry and the success checker are accessible to the evaluator alone.

A success is recorded the first time the part satisfies the task-specific insertion checks for **30 consecutive control steps** within the budget. For keyed parts, the evaluator checks orientation as well as seating. A historical acceleration or contact anomaly is recorded separately from the success flag. Invalid or unavailable evidence is recorded with its reason. Task budgets and cutoffs apply identically to all methods in the same experiment.

For comparison, record success, first confirmed success step, actual control steps, model replies, end-to-end wall time, action execution time and executor token use. End-to-end wall time includes model inference. Tool actions count toward the same simulation budget.

## Seed splits

- [`splits/main_test.tsv`](splits/main_test.tsv) contains the paper's test: 10 fixed layouts per main setting, 160 in total, consecutive seeds chosen before any result, with hard contact.
- [`splits/paired_test.tsv`](splits/paired_test.tsv) is the previous round's test, no longer run. Its state hashes, and those of `ablation.tsv`, belong to the contact settings and the machine of that round. The cohort was selected using historical results from our framework. It supports a paired comparison on those layouts and should be labeled as a selected cohort in any report.
- [`splits/hexashell_learning.tsv`](splits/hexashell_learning.tsv) contains 3 reset-verified learning layouts per setting, 48 in total. For each family, both clearances are excluded when checking overlap with the paired test split.
- [`splits/ablation.tsv`](splits/ablation.tsv) contains the existing 10 matched layouts for each of the 8 tight settings. The four variants use the same initial-state hashes. The small seed differences from the main split are intentional and documented in the experiment plan.

## Repository contents

- [`simulator/`](simulator/) contains the bundled source snapshot and the tabletop station.
- `assets/` contains the exact part and fixture MJCF and metadata staged from the experiment checkout.
- [`benchmark.json`](benchmark.json) maps task settings to assets and records the benchmark controls.
- `evaluation/` contains the shared stable-insertion evaluator.
- `adapters/` contains the PEGS integrations for HexaShell, ORA and the existing framework.
- [The operator handoff](docs/start-here.md) assigns the fixed splits and explains the shared setup and result format, including [Codex CLI and HTTP API transport](docs/model-transport.md).
- [`scripts/run_baseline.py`](scripts/run_baseline.py) runs and resumes the two baselines from the committed split files.
- [`docs/hexashell-handoff.md`](docs/hexashell-handoff.md) gives the launch, resume, and result-return instructions for the HexaShell operator.
- [`docs/ora-handoff.md`](docs/ora-handoff.md) gives ORA setup and the local Codex or remote simulator worker instructions.
- [`docs/experiments.md`](docs/experiments.md) tracks the experiments, how to run them and how to report them.
- [`docs/reproduction.md`](docs/reproduction.md) records dependency versions, the existing simulator integration and the remaining migration work for a standalone release.

Check the staged assets, metadata and split consistency with `python3 scripts/validate_bundle.py`. Run the simulator and camera checks before starting model calls. The reproduction guide records the source revisions and operating setup.
