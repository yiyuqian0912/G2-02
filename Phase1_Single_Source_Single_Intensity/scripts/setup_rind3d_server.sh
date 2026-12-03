#!/usr/bin/env bash
# First-time Linux setup wrapper; the original release installer builds the engine.
set -euo pipefail
R3D_SERVER_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
cd "$R3D_SERVER_DIR"
export NPY_DISABLE_CPU_FEATURES=X86_V4,AVX512_ICL,AVX512_SPR OPENBLAS_CORETYPE=Haswell
if [[ $(uname -s) != Linux ]]; then
  echo 'The generator requires the Linux CUDA server. Use run_browser_100k.sh for local Mac visualization.' >&2
  exit 2
fi
APT_HINT='sudo apt-get update && sudo apt-get install -y build-essential libgmp-dev libmpfr-dev libzstd-dev libboost-dev curl xz-utils libarchive-tools git'
for tool in curl git g++; do
  if ! command -v "$tool" >/dev/null; then
    echo "Missing system tool: $tool. Run: $APT_HINT" >&2
    exit 2
  fi
done
# Keep a supplied compiler; otherwise locate an installed compiler with C++20 support.
R3D_CXX=''
for candidate in "${CXX:-g++}" g++-14 g++-13 g++-12 g++-11; do
  if command -v "$candidate" >/dev/null; then
    version=$("$candidate" -dumpfullversion -dumpversion)
    if [[ ${version%%.*} =~ ^[0-9]+$ ]] && (( ${version%%.*} >= 11 )); then
      R3D_CXX=$(command -v "$candidate"); break
    fi
  fi
done
if [[ -z "$R3D_CXX" ]]; then
  echo 'Need g++ >= 11. Install a compatible compiler for your Ubuntu version, then rerun setup.sh.' >&2
  exit 2
fi
export CXX="$R3D_CXX"
if ! printf '#include <gmp.h>\n#include <mpfr.h>\n#include <zstd.h>\n#include <boost/version.hpp>\n' | "$CXX" -E -x c++ - >/dev/null; then
  echo "Missing development headers. Run: $APT_HINT" >&2
  exit 2
fi
if ! command -v nvidia-smi >/dev/null; then
  echo 'NVIDIA driver/nvidia-smi is missing. Run this setup on the H20 server.' >&2
  exit 2
fi
export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
uv python install 3.12
R3D_BOOTSTRAP_PY=$(uv python find 3.12)
"$R3D_BOOTSTRAP_PY" verify_package.py
if ! "$R3D_BOOTSTRAP_PY" - <<'PY'
import re, subprocess, sys
try:
    text = subprocess.check_output(['cmake', '--version'], text=True)
    version = tuple(map(int, re.search(r'cmake version (\d+)\.(\d+)', text).groups()))
except (OSError, subprocess.CalledProcessError, AttributeError):
    sys.exit(1)
sys.exit(0 if version >= (3, 24) else 1)
PY
then
  uv tool install --python 3.12 --force 'cmake>=3.24,<5'
fi
echo "[setup] compiler=$CXX | Python=$R3D_BOOTSTRAP_PY"
R3D_PYTHON=3.12 bash RIND3D_Dataset100K/handoff/env/setup_env.sh
printf '\nexport NPY_DISABLE_CPU_FEATURES=X86_V4,AVX512_ICL,AVX512_SPR\nexport OPENBLAS_CORETYPE=Haswell\n' >> r3d_env.sh
echo '[setup] Complete. Next: source r3d_env.sh'
