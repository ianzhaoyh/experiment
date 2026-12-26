# HexaShell on PEGS

> The list of runs for the paper is [`our-runs.md`](our-runs.md) (Chinese).

Run [HexaShell](https://github.com/HexaFuture/HexaShell) at revision `11d48444ca8a09413cb03fe9d6e2521d3e1e8fa3` with the supplied budget and thread patch. The agent uses GPT-6 Astra high and HexaShell's Python interface to inspect the two calibrated RGB-D views, move the Panda, and operate the gripper. The system prompt describes the equipment and available commands. With `--skills`, the formal test prompt adds the frozen skill for the selected part and clearance.

## Setup and offline checks

Prepare [the simulator environment](reproduction.md#simulator-environment). Choose [Codex CLI or an OpenAI-compatible API](model-transport.md). For Codex CLI, sign in on the same host as the HexaShell process. Set `HEXA_CODEX_BIN` to the executable and `HEXA_CODEX_LOGIN` to the auth file for the operator's own authorized Codex login. Set `HEXA_CODEX_STATE_ROOT` to a private directory on the permitted data disk, with mode 700. The Codex adapter creates an ephemeral per-episode workspace and uses that login in place. The native HTTP route uses the API environment variables and supports the same learning, skill and paired-test stages.

```bash
bash scripts/setup.sh --sim-only
source scripts/pegs_env.sh
bash scripts/pegs_python.sh verify splits/main_test.tsv
```

Setup downloads HexaShell, applies the budget and thread patch, and installs the PEGS prompt. The patched checkout also supplies the shared simulator interface used by the ORA worker.

## Learning and skill freeze (optional)

The paper's main table runs HexaShell without skills: skip this section and leave `--skills` out of the formal test.

Run one learning seed first, then remove the filters for all 48. Each of the 16 settings has exactly three learning seeds. Reuse existing episodes after checking seed, initial hash, shared scorer, 1,800 steps and clean completion. Replay with the same seed after a model or simulator interruption.

```bash
export PEGS_RESULTS=/path/to/pegs-results
python3 scripts/run_baseline.py hexashell learn --family circle --clearance 20 \
  --seed 990101 --out "$PEGS_RESULTS"
python3 scripts/run_baseline.py hexashell learn --out "$PEGS_RESULTS"
```

For each setting, use the three completed episode directories from `"$PEGS_RESULTS/hexashell/learn/"`. The per-attempt `metrics.json` includes `episode_path`, relative to the attempt directory. Draft the skill with the provided command. Review the draft against the traces and confirm that it contains no seed-specific positions, test observations or privileged signals. Archive the finished Markdown and its JSON manifest. If you edit the draft, recompute the manifest's `skill_sha256` for the approved file.

```bash
bash scripts/pegs_python.sh distill "$PEGS_RESULTS/skills/circle_20um.md" \
  /path/to/learning-episode-1 /path/to/learning-episode-2 /path/to/learning-episode-3
```

The output names follow `<family>_<clearance>um.md` and `<family>_<clearance>um.json`. Formal runs verify the file hash and exact learning seeds from the released roster before opening the scene.

## Formal test

```bash
python3 scripts/run_baseline.py hexashell test --out "$PEGS_RESULTS"                                     # without skills
python3 scripts/run_baseline.py hexashell test --skills "$PEGS_RESULTS/skills" --out "$PEGS_RESULTS_SKILLS"   # optional, in its own folder
```

Add `--family`, `--clearance`, and/or `--seed` to select assigned rows. Add `--dry-run` to print the selection. The full command runs 160 paired trials and skips validated completed records. Return `metrics.json`, `result.json`, `events.jsonl`, `cells.jsonl`, and `trajectory.npz` with the frozen skills and manifests. Keep interruption logs. The [operator handoff](start-here.md) gives the common reporting rules.
