# Reproduction and repository migration

## Source versions used in the experiments

| Component | Recorded revision | Role |
|---|---|---|
| Agent_Robo | `000abd2e25c7f0849910fec5ce7373b5464190d0` plus the experiment checkout modifications | PEGS scene, geometry generation, FINEST station, Astra tools and experiment scripts |
| FINEST | `bbdb5e2bd195f8e58ed43138a3cea207394fc19c` | Franka Panda tabletop station and MuJoCo infrastructure |
| mjfit | `5833f465896e1e06bc4be4f003be847f5183a4db` | Convex collision geometry generator |
| HexaShell | `11d48444ca8a09413cb03fe9d6e2521d3e1e8fa3` plus local adapter and runtime changes | Coding-agent baseline |
| ORA | `ccd1801ebec262ad5764af163519c14260c943a4` | ORA Pi agent and public robot tool contracts |
| MuJoCo | `3.4.0` | Physics and offscreen rendering |

References and upstream licenses accompany any redistributed upstream files. [FINEST repository and documentation](https://awilekong.github.io/FINEST/) · [mjfit repository](https://github.com/younghyopark/mjfit) · [HexaShell repository](https://github.com/HexaFuture/HexaShell)

## Assets and initial states

The recorded assets are XML and YAML pairs. Their original content and per-side clearances are listed in `benchmark.json`. Keep the socket collision geometry, peg profile, handle geometry, contact settings and names when migrating. The peg and connector generators in the experiment checkout are `tools/mjfit_astra_direct.py` and `tools/mjfit_connectors.py`. The connector generator adapts MJCF and handles for the tabletop scene. In particular, the USB-C grasp handle is an experimental modeling choice, so the paired test asset and its metadata govern reproduction.

A seed specifies the reset procedure. The fixture and simulator configuration also determine its result. The runner compares the SHA-256 of the concatenated initial `qpos`, `qvel`, position reference and yaw reference with the frozen TSV, then checks for an empty gripper and zero control steps. The same seed can produce a different hash if the checkout, assets, numeric environment or simulator differs. Stop the run at a mismatch and match the recorded setup. A matched hash verifies the initial state. Later trajectory and model choices can vary across runs.

## Simulator environment

The repository bundles the runtime subset extracted from Agent_Robo under `simulator/station/`, the frozen peg and connector assets, and exact FINEST and mjfit source snapshots in `simulator/finest-mjfit.tar.gz`. Upstream source notices are included. The clone can construct and reset the simulator using these sources.

On Linux, install Python 3.11 with venv support, Git, uv and Node 22.19 or later in the Node 22 line. Setup verifies the source archive, extracts it under `.pegs-deps/`, downloads HexaShell and ORA at the revisions above, and installs each interpreter environment. Use `bash scripts/setup.sh --sim-only` to prepare the simulator and HexaShell without installing ORA.

```bash
bash scripts/setup.sh
source scripts/pegs_env.sh
bash scripts/pegs_python.sh verify-layouts splits/main_test.tsv splits/hexashell_learning.tsv
bash scripts/pegs_python.sh verify splits/main_test.tsv
```

The first check validates all 208 formal and learning initial states with no renderer. Add `--one-per-setting` for a quicker check. The second check exercises both RGB-D cameras and a control step in each setting. It requires a working MuJoCo renderer. For GPU rendering, use the site's allocation and EGL configuration. The setup step also checks the shipped assets and seed splits.

Operators who already have the pinned baseline checkouts can set `HEXASHELL_ROOT` and `PEGS_ORA_SOURCE` before running setup. Existing simulator installations can supply `PEGS_SIM_PYTHON`, `PEGS_SIM_PATH`, `FINEST_ROOT`, and `MJFIT_ROOT` explicitly. On a separate ORA simulator host use the same repository and follow the [worker instructions](ora-handoff.md#remote-simulator).

Use the allocated GPU and the site's booking and thread rules. Send temporary files and results to the approved data volume. The historic UMN1 runner is still in `results/hexashell_pegs_circle20_20261220/` under Agent_Robo.

The archive figures describe their recorded protocol. The PEGS formal comparison uses 1,800 control steps, no limit on model replies, and one hour of wall time that only stops an episode that hangs. Historical peg results at 1,100 steps and runs with an older reply allowance require explicit labeling when reused.
