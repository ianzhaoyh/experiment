#!/usr/bin/env bash
set -euo pipefail
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
source "$repo/scripts/pegs_env.sh"
mode=${1:?Choose ora, hexashell, distill, verify, verify-layouts or replay}
shift
[[ -x "$PEGS_SIM_PYTHON" ]] || { printf 'Run bash scripts/setup.sh to install the simulator.\n' >&2; exit 1; }
export PYTHONPATH="$repo/adapters/hexashell:$repo/evaluation:$PEGS_SIM_PATH"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MUJOCO_GL=${MUJOCO_GL:-egl}
case "$mode" in
    ora)
        : "${PEGS_ORA_SOURCE:?Set PEGS_ORA_SOURCE to the pinned ORA source checkout on the simulator host}"
        export PYTHONPATH="$PEGS_ORA_SOURCE:$PYTHONPATH"
        script="$repo/adapters/ora/stdio_worker.py"
        ;;
    hexashell) script="$repo/adapters/hexashell/pegs_session.py" ;;
    distill) script="$repo/adapters/hexashell/distill_learning_skill.py" ;;
    verify) script="$repo/adapters/hexashell/check_adapter.py" ;;
    verify-layouts) export MUJOCO_GL=disable
        script="$repo/simulator/verify_layouts.py" ;;
    replay) script="$repo/adapters/hexashell/render_replay.py" ;;
    *) printf 'Unknown mode %s\n' "$mode" >&2; exit 2 ;;
esac
exec "$PEGS_SIM_PYTHON" -u "$script" "$@"
