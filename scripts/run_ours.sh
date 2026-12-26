#!/usr/bin/env bash
# Our method on PEGS (docs/our-runs.md). The code is a private repository: you need access to it.
#   bash scripts/run_ours.sh setup                 fetch the code at the pinned version, install, self-check (no model call)
#   bash scripts/run_ours.sh MODEL [options]       the main experiment, or MODEL ablation [options]
#   bash scripts/run_ours.sh summary MODEL         tables of what is done so far
set -euo pipefail
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
code=${PEGS_OURS_ROOT:-"$repo/.pegs-deps/Agent_Robo"}
url=${PEGS_OURS_URL:-https://github.com/ianzhaoyh/Agent_Robo.git}
revision=f0d9c93590470fd5d4ca22ae8b6446d1429a735b

case "${1:?setup, summary MODEL, or a model such as gpt-6-astra or claude-opus-5-6}" in
    setup)
        if [[ ! -e "$code/.git" ]]; then
            git clone --branch decouple-insert "$url" "$code" || {
                printf 'Could not fetch the code: ask the owner of %s for access.\n' "$url" >&2; exit 1; }
        fi
        git -C "$code" fetch --quiet origin decouple-insert
        git -C "$code" checkout --quiet --detach "$revision"
        cmp <(python3 "$repo/scripts/main_seeds.py" "$repo/splits/main_test.tsv") <(python3 "$repo/scripts/main_seeds.py" "$code/configs/pegs/seeds_main.json") ||
            { printf 'The seeds of the code and of this repository differ.\n' >&2; exit 1; }
        exec bash "$code/scripts/pegs/setup.sh" ;;
    summary) cd "$code"; exec .venv/bin/python scripts/pegs/summary.py "results/pegs_paper/${2:?a model}" ;;
esac
[[ -x "$code/.venv/bin/python" ]] || { printf 'Run bash scripts/run_ours.sh setup first.\n' >&2; exit 1; }
[[ "$(git -C "$code" rev-parse HEAD)" == "$revision" ]] || { printf 'The code is not at the pinned version: run setup again.\n' >&2; exit 1; }
exec bash "$code/scripts/pegs/main.sh" "$@"
