#!/usr/bin/env bash
# Inventory-specific, offline installation. Existing Python/CUDA environments remain unchanged.
set -euo pipefail
R3D_SERVER_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
cd "$R3D_SERVER_DIR"
export NPY_DISABLE_CPU_FEATURES=X86_V4,AVX512_ICL,AVX512_SPR OPENBLAS_CORETYPE=Haswell
if [[ $(uname -s) != Linux || $(uname -m) != x86_64 ]]; then echo 'Requires Linux x86_64' >&2; exit 2; fi
if [[ ! -f offline/SERVER_REUSE.json || ! -x offline/bin/micromamba ]]; then
  echo 'Missing inventory-specific offline bundle. Nothing will be downloaded.' >&2; exit 2
fi
export PIP_NO_INDEX=1 PIP_DISABLE_PIP_VERSION_CHECK=1 UV_OFFLINE=1 MAMBA_OFFLINE=true
export PYTHONNOUSERSITE=1
export XDG_CACHE_HOME="$R3D_SERVER_DIR/.cache" PIP_CACHE_DIR="$R3D_SERVER_DIR/.cache/pip"
export CUDA_CACHE_PATH="$R3D_SERVER_DIR/.cache/cuda" TMPDIR="$R3D_SERVER_DIR/.tmp"
mkdir -p "$PIP_CACHE_DIR" "$CUDA_CACHE_PATH" "$TMPDIR"
unset PYTHONPATH PYTHONHOME CFLAGS CXXFLAGS CPPFLAGS LDFLAGS CMAKE_ARGS
sha256sum -c offline/bootstrap.sha256
R3D_SOURCE_PY=$(python3 reuse_server_deps.py source-python)
R3D_CUDA_ROOT=$(python3 reuse_server_deps.py cuda-root)
R3D_CUDA_LIBDIR=$(python3 reuse_server_deps.py cuda-libdir)
"$R3D_SOURCE_PY" -I -c 'import platform,sys; assert sys.version_info[:2]==(3,12) and platform.machine()=="x86_64", "Audited Python 3.12 is no longer available"'
R3D_URI_DIR=${R3D_SERVER_DIR// /%20}
printf '@EXPLICIT\n' > offline/explicit-local.txt
while IFS=$'\t' read -r filename digest; do
  printf 'file://%s/offline/conda/%s#%s\n' "$R3D_URI_DIR" "$filename" "$digest" >> offline/explicit-local.txt
done < offline/conda-explicit.tsv
R3D_TOOLCHAIN="$R3D_SERVER_DIR/.toolchain"
R3D_ACTION=create
if [[ -f "$R3D_TOOLCHAIN/conda-meta/history" ]]; then R3D_ACTION=install; fi
offline/bin/micromamba --no-rc --root-prefix "$R3D_SERVER_DIR/.offline-mamba" \
  "$R3D_ACTION" --offline --yes --prefix "$R3D_TOOLCHAIN" --file offline/explicit-local.txt
export PATH="$R3D_TOOLCHAIN/bin:$PATH"
export LD_LIBRARY_PATH="$R3D_CUDA_LIBDIR:$R3D_TOOLCHAIN/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export CUDA_PATH="$R3D_CUDA_ROOT" CUDA_HOME="$R3D_CUDA_ROOT"
export CONDA_PREFIX="$R3D_TOOLCHAIN"
set +u
for activation in "$R3D_TOOLCHAIN"/etc/conda/activate.d/*.sh; do
  if [[ -f "$activation" ]]; then source "$activation"; fi
done
set -u
export CC="$R3D_TOOLCHAIN/bin/x86_64-conda-linux-gnu-cc" CXX="$R3D_TOOLCHAIN/bin/x86_64-conda-linux-gnu-c++"
export CMAKE_PREFIX_PATH="$R3D_TOOLCHAIN${CMAKE_PREFIX_PATH:+:$CMAKE_PREFIX_PATH}"
R3D_RUNTIME="$R3D_SERVER_DIR/.runtime_reuse"
if [[ ! -x "$R3D_RUNTIME/bin/python" ]]; then "$R3D_SOURCE_PY" -m venv --copies "$R3D_RUNTIME"; fi
R3D_PY="$R3D_RUNTIME/bin/python"
"$R3D_PY" -I -c 'import sys; assert sys.version_info[:2]==(3,12), "Private venv must use Python 3.12"'
"$R3D_PY" verify_package.py
"$R3D_PY" reuse_server_deps.py validate-cuda
"$R3D_PY" reuse_server_deps.py copy-python
"$R3D_PY" -m pip install --no-index --no-deps --require-hashes --find-links "$R3D_SERVER_DIR/offline/wheels" -r offline/requirements.txt
"$R3D_PY" -m pip install --no-index --no-deps --no-build-isolation -e "$R3D_SERVER_DIR/RIND3D_Generator/vendor/canonical_geometry"
"$R3D_PY" -m pip install --no-index --no-deps --no-build-isolation "$R3D_SERVER_DIR/RIND3D_Generator/reader"
R3D_GEOM_DEPS="$R3D_SERVER_DIR/.build/offline-geometry-deps"
mkdir -p "$R3D_GEOM_DEPS/boost-package"
if [[ ! -f "$R3D_GEOM_DEPS/CGAL-6.2.1/CGALConfig.cmake" ]]; then tar -xf offline/deps/CGAL-6.2.1.tar.xz -C "$R3D_GEOM_DEPS"; fi
if [[ ! -f "$R3D_GEOM_DEPS/boost-package/usr/lib/cmake/Boost-1.92.0/BoostConfig.cmake" ]]; then
  "$R3D_TOOLCHAIN/bin/bsdtar" -xf offline/deps/boost-1.92.0-1-x86_64.pkg.tar.zst -C "$R3D_GEOM_DEPS/boost-package"
fi
export RIND_CGAL_DIR="$R3D_GEOM_DEPS/CGAL-6.2.1" RIND_BOOST_PREFIX="$R3D_GEOM_DEPS/boost-package/usr"
RIND_PYTHON="$R3D_PY" bash RIND3D_Generator/vendor/canonical_geometry/scripts/build_native.sh
"$R3D_PY" -m pip install --no-index --no-deps --no-build-isolation \
  --config-settings="build-dir=$R3D_SERVER_DIR/.build/reused-cuda-generator" -e "$R3D_SERVER_DIR/RIND3D_Generator"
"$R3D_PY" -m pip check
"$R3D_PY" reuse_server_deps.py environment
source r3d_env.sh
python -c 'import rind._exact2d,rind._exact3d,rind3d._native,rind3d._convex,rind3d._research,numba,cupy; print("[reuse] native imports OK",numba.__version__,cupy.__version__)'
echo '[reuse] Offline setup complete. Existing Python/CUDA were reused read-only; run the GPU smoke next.'
