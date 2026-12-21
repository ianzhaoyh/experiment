#!/usr/bin/env bash
set -euo pipefail
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
source "$repo/scripts/pegs_env.sh"
deps="$repo/.pegs-deps"
python=${PEGS_SETUP_PYTHON:-python3.11}
hexa_rev=11d48444ca8a09413cb03fe9d6e2521d3e1e8fa3
ora_rev=ccd1801ebec262ad5764af163519c14260c943a4

case "${1:-}" in
    "") sim_only=false ;;
    --sim-only) sim_only=true ;;
    *) printf 'Usage: bash scripts/setup.sh [--sim-only]\n' >&2; exit 2 ;;
esac

"$python" -c 'import sys; sys.exit("Python 3.11 is required") if sys.version_info[:2] != (3, 11) else None'
command -v git >/dev/null
if [[ "$sim_only" == false ]]; then
    command -v uv >/dev/null || { printf 'Install uv for the ORA environment.\n' >&2; exit 1; }
    node_bin=${PEGS_NODE:-$(command -v node || true)}
    [[ -x "$node_bin" ]] || { printf 'Install Node 22.19 or newer in the Node 22 line.\n' >&2; exit 1; }
    "$node_bin" -e 'const [major, minor] = process.versions.node.split(".").map(Number); if (major !== 22 || minor < 19) process.exit(1)'
    export PATH="$(dirname "$node_bin"):$PATH"
    command -v npm >/dev/null
fi
mkdir -p "$deps"

# Install the exact physics sources from the clone. Keep operator-managed paths intact.
if [[ "$FINEST_ROOT" == "$deps/FINEST" && "$MJFIT_ROOT" == "$deps/mjfit" ]]; then
    (cd "$repo" && shasum -a 256 -c simulator/sources.sha256)
    if ! cmp -s "$repo/simulator/sources.sha256" "$deps/.physics-source" ||
       [[ ! -f "$FINEST_ROOT/envs/rl/sb3/environment.py" || ! -f "$MJFIT_ROOT/pyproject.toml" ]]; then
        unpack=$(mktemp -d "$deps/.physics-unpack.XXXXXXXX")
        tar -xzf "$repo/simulator/finest-mjfit.tar.gz" -C "$unpack"
        for name in FINEST mjfit; do
            if [[ -e "$deps/$name" ]]; then
                mv "$deps/$name" "$(mktemp -d "$deps/.previous.XXXXXXXX")/$name"
            fi
            mv "$unpack/$name" "$deps/$name"
        done
        rmdir "$unpack"
        cp "$repo/simulator/sources.sha256" "$deps/.physics-source"
    fi
fi
[[ -f "$FINEST_ROOT/envs/rl/sb3/environment.py" && -f "$MJFIT_ROOT/pyproject.toml" ]] ||
    { printf 'The FINEST or mjfit source path is missing.\n' >&2; exit 1; }

checkout() {
    local url="$1" revision="$2" dest="$3"
    if [[ ! -e "$dest/.git" ]]; then
        mkdir -p "$dest"
        git -C "$dest" init -q
        git -C "$dest" remote add origin "$url"
    fi
    if ! git -C "$dest" cat-file -e "$revision^{commit}" 2>/dev/null; then
        git -C "$dest" -c pack.threads=1 -c index.threads=1 fetch --depth 1 "$url" "$revision"
    fi
    if [[ "$(git -C "$dest" rev-parse --verify HEAD 2>/dev/null || true)" != "$revision" ]]; then
        git -C "$dest" checkout --detach "$revision"
    fi
}

checkout https://github.com/HexaFuture/HexaShell.git "$hexa_rev" "$HEXASHELL_ROOT"
patch="$repo/adapters/hexashell/hexashell-step-only.patch"
if ! git -C "$HEXASHELL_ROOT" apply --check --reverse "$patch" 2>/dev/null; then
    git -C "$HEXASHELL_ROOT" apply "$patch"
fi
mkdir -p "$HEXASHELL_ROOT/prompts/pegs_learn"
cp "$repo/adapters/hexashell/environment.md" "$HEXASHELL_ROOT/prompts/pegs_learn/01_environment.md"

if [[ ! -x "$PEGS_SIM_PYTHON" ]]; then
    if [[ "$PEGS_SIM_PYTHON" != "$deps/simulator/bin/python" ]]; then
        printf 'The configured PEGS_SIM_PYTHON is missing: %s\n' "$PEGS_SIM_PYTHON" >&2
        exit 1
    fi
    "$python" -m venv "$deps/simulator"
fi
"$PEGS_SIM_PYTHON" -m pip install -r "$repo/simulator/requirements.txt"
"$PEGS_SIM_PYTHON" -m pip check

if [[ "$sim_only" == false ]]; then
    checkout https://github.com/fast-rua/ORA.git "$ora_rev" "$PEGS_ORA_SOURCE"
    (cd "$PEGS_ORA_SOURCE" && uv sync --locked && npm ci --prefix ora-pi)
fi
python3 "$repo/scripts/validate_bundle.py"
printf 'Setup ready. Run source scripts/pegs_env.sh before using the baseline commands.\n'
