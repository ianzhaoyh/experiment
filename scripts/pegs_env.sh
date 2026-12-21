#!/usr/bin/env bash
# Source from Bash or Zsh. Explicit operator paths override the local setup.
if [ -n "${BASH_VERSION:-}" ]; then
    pegs_env_file=${BASH_SOURCE[0]}
else
    pegs_env_file=${(%):-%N}
fi
pegs_repo=$(cd "$(dirname "$pegs_env_file")/.." && pwd)
pegs_deps="$pegs_repo/.pegs-deps"
export PEGS_SIM_PYTHON=${PEGS_SIM_PYTHON:-"$pegs_deps/simulator/bin/python"}
export HEXASHELL_ROOT=${HEXASHELL_ROOT:-"$pegs_deps/HexaShell"}
export PEGS_ORA_SOURCE=${PEGS_ORA_SOURCE:-"$pegs_deps/ORA"}
export FINEST_ROOT=${FINEST_ROOT:-"$pegs_deps/FINEST"}
export MJFIT_ROOT=${MJFIT_ROOT:-"$pegs_deps/mjfit"}
export PEGS_SIM_PATH=${PEGS_SIM_PATH:-"$pegs_repo/simulator/station/tools:$pegs_repo/simulator/station:$FINEST_ROOT:$HEXASHELL_ROOT"}
export MUJOCO_GL=${MUJOCO_GL:-egl}
export FINEST_PHYSICS=${FINEST_PHYSICS:-finest}
export FINEST_NOVISIT=${FINEST_NOVISIT:-0}
export FINEST_SAMPLE_T=${FINEST_SAMPLE_T:-0}
unset pegs_env_file pegs_repo pegs_deps
