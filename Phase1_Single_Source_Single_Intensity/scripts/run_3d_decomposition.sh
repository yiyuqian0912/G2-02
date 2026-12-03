#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
export R3D_LOCATOR_EXPERIMENT=decomposition
exec bash "$here/run_3d_locator.sh" "$@"
