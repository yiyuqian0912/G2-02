#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ ! -d "$ROOT/Phase1_Single_Source_Single_Intensity" ]]; then
  ROOT="$(cd -- "$ROOT/../.." && pwd)"
fi
SCRIPT="$ROOT/Phase1_Single_Source_Single_Intensity/scripts/export_server_sample.py"
[[ -f "$SCRIPT" ]] || { echo "Missing export script: $SCRIPT" >&2; exit 1; }
export MPLCONFIGDIR="${MPLCONFIGDIR:-${TMPDIR:-/tmp}/rind-export-matplotlib}"
export NUMBA_CACHE_DIR="${NUMBA_CACHE_DIR:-${TMPDIR:-/tmp}/rind-export-numba}"
mkdir -p "$MPLCONFIGDIR" "$NUMBA_CACHE_DIR"
PY="${RIND_PYTHON:-}"
if [[ -z "$PY" ]]; then
  for candidate in "$ROOT/Phase1_Single_Source_Single_Intensity/.venv/bin/python" "$ROOT/.venv/bin/python" "${VIRTUAL_ENV:-/nonexistent}/bin/python"; do
    if [[ -x "$candidate" ]]; then PY="$candidate"; break; fi
  done
fi
[[ -n "$PY" ]] || { echo 'Set RIND_PYTHON=/absolute/path/to/the/training/python' >&2; exit 1; }
"$PY" -c 'import torch, numpy, PIL, matplotlib, numba' || {
  echo "Export dependencies are missing in $PY. Set RIND_PYTHON to the existing training environment with Pillow/matplotlib/numba." >&2
  exit 1
}
echo "Python: $PY"
exec "$PY" -u "$SCRIPT" "$@"
