# Operator handoff for the two PEGS baselines

> The list of runs for the paper is [`our-runs.md`](our-runs.md) (Chinese).

Run **HexaShell** and **ORA (Open Robot-Use Agents)**. Both are agent baselines. GPT-6 Astra high sees observations and chooses the robot's next actions from tabletop pickup through insertion.

| Method | What the agent uses | Preparation | Paired tests |
|---|---|---|---:|
| [HexaShell](hexashell-handoff.md) | Front and wrist RGB-D, camera calibration, robot state and HexaShell's Python robot interface | None: it runs without skills. (48 learning episodes and frozen skills are optional.) | 160 |
| [ORA](ora-handoff.md) | ORA's official Pi agent loop, robot manual, RGB-D geometry and view tools, and explicit Cartesian pose and gripper commands | Start each episode with fresh context and the released ORA tool surface. | 160 |

Both use the same 16 settings and ten test layouts per setting from [the fixed test split](../splits/main_test.tsv). RJ45 is outside this round. Follow [the simulator setup](reproduction.md) and [choose Codex CLI or an HTTP API](model-transport.md) first. The clone includes the verified tabletop station, FINEST and mjfit snapshots, the assets, and both baseline adapters. Run `bash scripts/setup.sh` from the repository root to extract the simulator and download the pinned HexaShell and ORA checkouts.

## Before spending model quota

1. From the repository root run `bash scripts/setup.sh` and `bash scripts/pegs_python.sh verify-layouts splits/main_test.tsv --one-per-setting`. Both are offline with respect to model calls. Setup downloads the two baseline repositories and dependencies.
2. On the simulator host, run `bash scripts/pegs_python.sh verify splits/main_test.tsv` with the station environment loaded. It opens one test seed for each setting, verifies both RGB-D streams and the initial-state SHA-256, and checks an actual simulator control step without inference.
3. Run the first assigned episode for each method. Confirm that it receives Astra replies and produces a complete result. A completed episode can score failure.
4. After the smoke tests, run only the assigned tasks or run the full split if assigned. The same command resumes from the existing completion files. Use a distinct output root per operator when splitting work across hosts.

## Shared evaluation

Every episode starts with the part on the table and the gripper empty. Both methods get 1,800 control steps at 20 ms, with no limit on model replies. One hour of wall time only stops an episode that hangs. Wall time starts with the episode and includes model inference. The evaluator latches the first insertion that meets the task geometry for 30 consecutive steps. Keep physics flags alongside the verdict.

The TSV binds each part, clearance and seed to the initial state hash. Record mismatches as setup failures and resolve the simulator or asset differences before scoring. The model can end with a failed insertion or run out of control steps. Classify provider interruptions, bad resets and broken renderers as infrastructure events. Keep these logs and resume the same seed.

## Return to the experiment owner

Provide the run output directories or an archive, with the method and stage named. Keep each `metrics.json`, the underlying result and model/tool trace, and the replay trajectory when available. Include the frozen HexaShell skills and provenance JSON. Return the software revisions, model/model effort, adapter checkout revision and any infrastructure interruptions. The experiment owner will update the existing PEGS main workbook.

For each episode the metrics include the paired seed and hash, success, first verified insertion step if any, executed steps, model replies, wall time, action execution time, motion command count, physics flags, total tokens including cache hits, and uncached input plus output. Model providers account for tokens under their own delivery interfaces. Include the transport and API provider, if used, when returning results.
