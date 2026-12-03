#!/usr/bin/env bash
set -euo pipefail
PHASE1="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd -- "$PHASE1/.." && pwd)"
python="${RIND_PYTHON:-}"
if [[ -z "$python" ]]; then
  for candidate in "$ROOT/.venv/bin/python" "$PHASE1/.venv/bin/python"; do
    if [[ -x "$candidate" ]]; then python="$candidate"; break; fi
  done
fi
if [[ -z "$python" || ! -x "$python" ]]; then
  echo 'Missing Python environment: run setup.sh in the installation root, or set RIND_PYTHON=/absolute/path/to/python.' >&2
  exit 1
fi
export PYTHONPATH="$PHASE1/src${PYTHONPATH:+:$PYTHONPATH}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-${TMPDIR:-/tmp}/rind-active-mpl}"
export NUMBA_CACHE_DIR="${NUMBA_CACHE_DIR:-${TMPDIR:-/tmp}/rind-active-numba}"
export PYTHONFAULTHANDLER=1
export TORCH_DISABLE_ADDR2LINE=1
exec "$python" -u "$PHASE1/scripts/active_chain.py" "$@"
