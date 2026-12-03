#!/usr/bin/env bash
set -euo pipefail
PHASE4_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
VIEWER_PYTHON="$PHASE4_DIR/.viewer-venv/bin/python"
if [[ -n "${RIND_VIEWER_PYTHON:-}" ]]; then
  VIEWER_PYTHON=$RIND_VIEWER_PYTHON
elif [[ ! -x "$VIEWER_PYTHON" ]]; then
  python3 -m venv "$PHASE4_DIR/.viewer-venv"
fi
if ! "$VIEWER_PYTHON" -c 'import numpy, scipy, zstandard' >/dev/null 2>&1; then
  "$VIEWER_PYTHON" -m pip install -r "$PHASE4_DIR/tools/viewer-requirements.txt"
fi
exec "$VIEWER_PYTHON" "$PHASE4_DIR/tools/browser_100k.py" "$@"
