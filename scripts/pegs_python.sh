#!/usr/bin/env bash
set -euo pipefail
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
mode=${1:?Choose ora, hexashell, distill, verify or replay}
shift
: "${PEGS_SIM_PYTHON:?Set PEGS_SIM_PYTHON to the PEGS simulator interpreter}"
: "${PEGS_SIM_PATH:?Set PEGS_SIM_PATH to the experiment station, FINEST and pinned HexaShell sources}"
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
    replay) script="$repo/adapters/hexashell/render_replay.py" ;;
    *) printf 'Unknown mode %s\n' "$mode" >&2; exit 2 ;;
esac
exec "$PEGS_SIM_PYTHON" -u "$script" "$@"
