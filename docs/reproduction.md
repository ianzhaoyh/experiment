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

The tested integration uses the experiment owner's Agent_Robo station snapshot plus the pinned FINEST and mjfit checkouts. Request access to this snapshot for a new installation. The recorded Agent_Robo Git revision alone may be missing the local tabletop modifications. The needed scene modules are `tools/mjfit_astra_direct.py`, `tools/mjfit_contact_bc.py`, `tools/mjfit_connectors.py` and their imports from `geodirect_finest` and FINEST. Use the recorded asset generation environment and check the initial states before testing.

Set these paths in the simulator shell. Apply the HexaShell patch and install the prompt using the [HexaShell guide](hexashell-handoff.md#setup-and-offline-checks). Install MuJoCo 3.4.0 and the simulator dependencies in the station interpreter, including SciPy, NumPy and OpenCV. The existing UMN1 installation already has the station interpreter and dependencies.

```bash
export PEGS_SIM_PYTHON=/path/to/pegs-venv/bin/python
export AGENT_ROBO=/path/to/Agent_Robo
export FINEST_ROOT=/path/to/FINEST
export MJFIT_ROOT=/path/to/mjfit
export HEXASHELL_ROOT=/path/to/HexaShell
export PEGS_SIM_PATH="$AGENT_ROBO/tools:$AGENT_ROBO:$FINEST_ROOT:$HEXASHELL_ROOT"
export MUJOCO_GL=egl FINEST_PHYSICS=finest FINEST_NOVISIT=0 FINEST_SAMPLE_T=0
bash scripts/pegs_python.sh verify splits/paired_test.tsv
```

Use the allocated GPU and the site's booking and thread rules. Send temporary files and results to the approved data volume. For an already deployed experiment, the original UMN1 run directory is `results/hexashell_pegs_circle20_20261220/` under Agent_Robo. Its `run_learning_complete.sh` and `run_roster.sh` remain available for HexaShell. The public scripts should use the same station and frozen split. On a separate ORA simulator host set `PEGS_ORA_SOURCE` to the pinned ORA checkout and follow the [worker instructions](ora-handoff.md#remote-simulator).

The bundle checks the exact saved asset bytes and split relationships. The cross-machine smoke test checks one fixed initial state per setting with the actual station. After that, the launcher still checks the stored initial state for every episode. The complete simulator dependency environment is supplied separately through Agent_Robo.

The archive figures describe their recorded protocol. The PEGS formal comparison targets 1,800 control steps and at most 40 model replies with no evaluation wall cap. Historical peg results at 1,100 steps and runs with an older reply allowance require explicit labeling when reused.
