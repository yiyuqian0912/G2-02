#!/usr/bin/env bash
set -euo pipefail
R3D_SERVER_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
exec python3 "$R3D_SERVER_DIR/pipeline_100k.py" "$@"
