# Reproduction and repository migration

## Source versions used in the experiments

| Component | Recorded revision | Role |
|---|---|---|
| Agent_Robo | `000abd2e25c7f0849910fec5ce7373b5464190d0` plus the experiment checkout modifications | PEGS scene, geometry generation, FINEST station, Astra tools and experiment scripts |
| FINEST | `bbdb5e2bd195f8e58ed43138a3cea207394fc19c` | Franka Panda tabletop station and MuJoCo infrastructure |
| mjfit | `5833f465896e1e06bc4be4f003be847f5183a4db` | Convex collision geometry generator |
| HexaShell | `11d48444ca8a09413cb03fe9d6e2521d3e1e8fa3` plus local adapter and runtime changes | Coding-agent baseline |
| MuJoCo | `3.4.0` | Physics and offscreen rendering |

References and upstream licenses accompany any redistributed upstream files. [FINEST repository and documentation](https://awilekong.github.io/FINEST/) · [mjfit repository](https://github.com/younghyopark/mjfit) · [HexaShell repository](https://github.com/HexaFuture/HexaShell)

## Assets and initial states

The recorded assets are XML and YAML pairs. Their original content and per-side clearances are listed in `benchmark.json`. Keep the socket collision geometry, peg profile, handle geometry, contact settings and names when migrating. The peg and connector generators in the experiment checkout are `tools/mjfit_astra_direct.py` and `tools/mjfit_connectors.py`. The connector generator adapts MJCF and handles for the tabletop scene. In particular, the USB-C grasp handle is an experimental modeling choice, so the paired test asset and its metadata govern reproduction.

A seed is paired by the verifier's SHA-256 digest of the concatenated initial `qpos`, `qvel`, position reference and yaw reference. Load the frozen asset and reset the scene before applying an action. Verify the digest, empty gripper and zero executed control steps. A mismatch means the methods started from different states. Validate the complete suite using the saved digests before a public standalone evaluation release.

## Existing entry points

The tested server integration currently lives in `results/hexashell_pegs_circle20_20261220/` under the Agent_Robo workspace.

- `run_learning_complete.sh` runs the authorized HexaShell learning manifest with the project environment and allocation checks. Formal testing uses `run_roster.sh` and requires the frozen per-setting skills and their metadata.
- `tabletop_ablation_stable_v1.py` starts the full framework or one of the three Astra ablations with the common stable-insertion evaluator.
- Adapters in this draft preserve the experiment code. They import the FINEST integration and PEGS scene factories from the experiment checkout. Keep derived outputs, private runner configuration, credentials and raw model logs outside the release.

The repository draft includes the original assets, split files and scorer. All 18 fixture XML files compiled on UMN1 with MuJoCo 3.4.0, and the bundle verifier checks their hashes and the split relationships. The standalone release still needs the tabletop station and tools extracted from Agent_Robo, dependency packaging, and a fresh-checkout smoke test. The experiment environment includes local changes beyond the Agent_Robo commit above. During migration, retain the checked-out sources or make a scoped patch for the needed scene, controller, reset and perception code. Start by matching the scene hashes for all main settings, then verify both normal success and a run where insertion succeeds after a logged acceleration spike. Finally, check that replay and timing output agree with the original runner.

The archive figures describe their recorded protocol. The PEGS formal comparison targets 1,800 control steps and at most 40 model replies with no evaluation wall cap. Historical peg results at 1,100 steps and runs with an older reply allowance require explicit labeling when reused.
