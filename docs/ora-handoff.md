# ORA on PEGS

> **Previous round.** The paper's runs now use other seeds (`splits/main_test.tsv`), hard contact and two agent models, and HexaShell runs without skills. See section 5 of [`our-runs.md`](our-runs.md) before starting anything.

This baseline uses the official ORA Pi tool loop from [fast-rua/ORA](https://github.com/fast-rua/ORA/tree/ccd1801ebec262ad5764af163519c14260c943a4), revision `ccd1801ebec262ad5764af163519c14260c943a4`. The adapter publishes calibrated front and wrist RGB-D and visible Panda proprioception. It maps ORA's pose and gripper actions to the PEGS simulator controller. The agent can use ORA's camera and geometry tools. Only the evaluator reads the insertion predicate. No task-specific fitting or insertion skill is supplied to the agent.

## Model host setup

This host needs Git, [uv](https://docs.astral.sh/uv/), and the Node 22.24.0 installation used in the pilot. Choose a [signed-in Codex CLI or OpenAI-compatible API](model-transport.md) with GPT-6 Astra access. The models are selected by the runner. The local Codex bridge listens only on loopback and runs read-only ephemeral Codex requests. ORA keeps the episode context and executes any valid robot tool calls. The model receives simulation observations and the task. Keep account files out of the repository.

From the experiment checkout, install the pinned sources and model host environment.

```bash
bash scripts/setup.sh
source scripts/pegs_env.sh
```

The ORA checkout is installed under `.pegs-deps/ORA`. Set `PEGS_ORA_SOURCE` to reuse your own checkout at the same revision. The runner uses Node from PATH or from `PEGS_NODE`.

For a one-machine run, load [the simulator environment](reproduction.md#simulator-environment) in the same shell. For separate model and simulator hosts, clone the same `experiment` revision on both. Follow the [worker setup](#remote-simulator). Use a valid allocation for GPU rendering.

## Run

Use the round peg pilot's seed first. The pilot counts as an ordinary tabletop test only if its recorded settings and adapter match the formal protocol. The recorded pilot used 1,053 steps and all 40 replies, with a failed insertion. It demonstrated pickup, transport, measurement and attempted insertion.

```bash
python3 scripts/run_baseline.py ora test \
  --family circle --clearance 100 --seed 744101 --out /path/to/pegs-results
```

To run the 160 paired episodes, omit the three filters. Keep `--out` fixed when resuming. Add `--dry-run` to list rows without launching episodes. ORA has no learning split. A freeze or infrastructure stop retains the attempt, then the same command can retry the same seed. Inspect `worker.log` and `runner.log` for setup faults. Provider interruptions must be reported separately from unsuccessful insertions. The ORA engine has a one-hour watchdog for unrecoverable stalls. A watchdog termination is an operator interruption for PEGS reporting.

Return `metrics.json`, the ORA episode's `result.json`, `events.jsonl`, `agent-events.jsonl`, any `codex-turns.jsonl`, and the simulator's `official-verdict.json` and `trajectory.npz`. The copied provider token counts include the overhead of the CLI transport and the context that ORA sends on every reply.

## Remote simulator

Use the remote setup when the simulation and Codex client cannot fit within the same host's limits. The operator supplies an executable worker launcher with access to an already authorized simulator host and GPU allocation. The runner calls it with five arguments in this order.

```text
worker_output family clearance_um seed initial_state_sha256
```

The launcher opens one authenticated SSH session and invokes `bash /path/to/experiment/scripts/pegs_python.sh ora` followed by those arguments. The simulator environment variables from [setup](reproduction.md#simulator-environment) and an ORA source checkout on that host must be present. The worker needs only ORA's source contracts. Keep standard output for the worker protocol and direct launch diagnostics to standard error. Use a separate path for each attempt on the simulator host. Pass the launcher as `--worker-command /path/to/launch-worker` and a writable remote parent as `--remote-result-root /path/to/remote-results`. The launcher receives only the episode parameters. The SSH session exchanges simulation observations, validated robot commands, and evaluator records. Configure the chosen transport on the model host.
