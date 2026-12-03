#!/usr/bin/env bash
# Linux-only installation from bundled files. No apt, curl, package index or sudo.
set -euo pipefail
R3D_SERVER_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
cd "$R3D_SERVER_DIR"
export NPY_DISABLE_CPU_FEATURES=X86_V4,AVX512_ICL,AVX512_SPR OPENBLAS_CORETYPE=Haswell
if [[ $(uname -s) != Linux || $(uname -m) != x86_64 ]]; then
  echo 'This offline package targets Linux x86_64 (Ubuntu 20.04 or compatible), not macOS.' >&2
  exit 2
fi
if [[ ! -f offline/COMPLETE.json || ! -x offline/bin/micromamba ]]; then
  echo 'Offline dependencies are missing. Upload the complete RIND3D_Update.tar.gz; nothing will be downloaded.' >&2
  exit 2
fi
if ! command -v nvidia-smi >/dev/null; then
  echo 'The existing NVIDIA driver/nvidia-smi must be available on the server.' >&2
  exit 2
fi
export PIP_NO_INDEX=1 PIP_DISABLE_PIP_VERSION_CHECK=1 UV_OFFLINE=1 MAMBA_OFFLINE=true
export XDG_CACHE_HOME="$R3D_SERVER_DIR/.cache" PIP_CACHE_DIR="$R3D_SERVER_DIR/.cache/pip"
export CUDA_CACHE_PATH="$R3D_SERVER_DIR/.cache/cuda" TMPDIR="$R3D_SERVER_DIR/.tmp"
mkdir -p "$PIP_CACHE_DIR" "$CUDA_CACHE_PATH" "$TMPDIR"
echo '[offline] Verify bootstrap and local environment archives'
sha256sum -c offline/bootstrap.sha256

# Explicit file URLs bypass solving and remote repositories; MD5 values are from
# conda-forge metadata, with additional SHA256 checks above and in PACKAGE_MANIFEST.
R3D_URI_DIR=${R3D_SERVER_DIR// /%20}
printf '@EXPLICIT\n' > offline/explicit-local.txt
while IFS=$'\t' read -r filename digest; do
  printf 'file://%s/offline/conda/%s#%s\n' "$R3D_URI_DIR" "$filename" "$digest" >> offline/explicit-local.txt
done < offline/conda-explicit.tsv
R3D_ENV="$R3D_SERVER_DIR/.runtime"
R3D_ACTION=create
if [[ -f "$R3D_ENV/conda-meta/history" ]]; then R3D_ACTION=install; fi
offline/bin/micromamba --no-rc --root-prefix "$R3D_SERVER_DIR/.offline-mamba" \
  "$R3D_ACTION" --offline --yes --prefix "$R3D_ENV" --file offline/explicit-local.txt
export PATH="$R3D_ENV/bin:$PATH"
export LD_LIBRARY_PATH="$R3D_ENV/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export CONDA_PREFIX="$R3D_ENV"
# Apply the compiler/sysroot activation shipped with these exact conda packages.
set +u
for activation in "$R3D_ENV"/etc/conda/activate.d/*.sh; do
  if [[ -f "$activation" ]]; then source "$activation"; fi
done
set -u
export CC="$R3D_ENV/bin/x86_64-conda-linux-gnu-cc"
export CXX="$R3D_ENV/bin/x86_64-conda-linux-gnu-c++"
export CMAKE_PREFIX_PATH="$R3D_ENV${CMAKE_PREFIX_PATH:+:$CMAKE_PREFIX_PATH}"
R3D_PY="$R3D_ENV/bin/python"
"$R3D_PY" verify_package.py
"$R3D_PY" - <<'PY'
import ctypes, platform
version=tuple(map(int,platform.libc_ver()[1].split('.')[:2]))
if version < (2,31):raise SystemExit('This lock targets glibc >= 2.31')
cuda=ctypes.CDLL('libcuda.so.1');value=ctypes.c_int()
if cuda.cuDriverGetVersion(ctypes.byref(value))!=0 or value.value < 12040:
    raise SystemExit('Need driver CUDA API >= 12.4 for the bundled NVRTC 12.4')
print('[offline] Python',platform.python_version(),'| glibc',platform.libc_ver()[1],'| driver CUDA API',value.value)
PY

echo '[offline] Install the verified Python/CUDA wheels from the local wheelhouse'
"$R3D_PY" -m pip install --no-index --no-deps --require-hashes \
  --find-links "$R3D_SERVER_DIR/offline/wheels" -r offline/requirements.txt
"$R3D_PY" -m pip install --no-index --no-deps --no-build-isolation \
  -e "$R3D_SERVER_DIR/RIND3D_Generator/vendor/canonical_geometry"
"$R3D_PY" -m pip install --no-index --no-deps --no-build-isolation \
  "$R3D_SERVER_DIR/RIND3D_Generator/reader"

echo '[offline] Prepare pinned CGAL/Boost headers (system Boost 1.71 is not used)'
R3D_GEOM_DEPS="$R3D_SERVER_DIR/.build/offline-geometry-deps"
mkdir -p "$R3D_GEOM_DEPS/boost-package"
if [[ ! -f "$R3D_GEOM_DEPS/CGAL-6.2.1/CGALConfig.cmake" ]]; then
  tar -xf offline/deps/CGAL-6.2.1.tar.xz -C "$R3D_GEOM_DEPS"
fi
if [[ ! -f "$R3D_GEOM_DEPS/boost-package/usr/lib/cmake/Boost-1.92.0/BoostConfig.cmake" ]]; then
  "$R3D_ENV/bin/bsdtar" -xf offline/deps/boost-1.92.0-1-x86_64.pkg.tar.zst -C "$R3D_GEOM_DEPS/boost-package"
fi
export RIND_CGAL_DIR="$R3D_GEOM_DEPS/CGAL-6.2.1"
export RIND_BOOST_PREFIX="$R3D_GEOM_DEPS/boost-package/usr"
echo '[offline] Compile the unchanged geometry extensions on this Linux server'
RIND_PYTHON="$R3D_PY" bash RIND3D_Generator/vendor/canonical_geometry/scripts/build_native.sh
"$R3D_PY" -m pip install --no-index --no-deps --no-build-isolation \
  --config-settings="build-dir=$R3D_SERVER_DIR/.build/offline-generator" \
  -e "$R3D_SERVER_DIR/RIND3D_Generator"
"$R3D_PY" -m pip check

"$R3D_PY" - <<'PY'
import os
from pathlib import Path
root=Path.cwd();prefix=root/'.runtime'
paths=list(prefix.glob('lib/python*/site-packages/nvidia/cuda_nvrtc/lib/libnvrtc.so*'))
if not paths:raise SystemExit('Bundled NVRTC library was not installed')
nvrtc=sorted(paths)[0]
import shlex
quote=shlex.quote
paths=[root/'RIND3D_Dataset100K',root/'RIND3D_Dataset1K',root/'RIND3D_Posterior/src',
       root/'RIND3D_Generator/curved',root/'RIND3D_Generator/src',root/'RIND3D_Generator/vendor/canonical_geometry/src']
env=['# Source before every run; all runtime dependencies are private to this project.',
     'export R3D_REPO='+quote(str(root)),
     'export R3D_WORK_ROOT="${R3D_WORK_ROOT:-/home/qq/yiyu}"',
     'export NPY_DISABLE_CPU_FEATURES=X86_V4,AVX512_ICL,AVX512_SPR',
     'export OPENBLAS_CORETYPE=Haswell',
     'export PATH='+quote(str(prefix/'bin'))+':"$PATH"',
     'export LD_LIBRARY_PATH='+quote(str(prefix/'lib'))+'${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}',
     'export RIND_NVRTC_LIBRARY='+quote(str(nvrtc)),
     'export PYTHONPATH='+quote(os.pathsep.join(map(str,paths)))+'${PYTHONPATH:+:$PYTHONPATH}',
     'export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1',
     'export PIP_NO_INDEX=1 PIP_DISABLE_PIP_VERSION_CHECK=1 UV_OFFLINE=1']
for key,relative in [('XDG_CACHE_HOME','.cache'),('PIP_CACHE_DIR','.cache/pip'),
                     ('CUDA_CACHE_PATH','.cache/cuda'),('CUPY_CACHE_DIR','.cache/cupy'),
                     ('NUMBA_CACHE_DIR','.cache/numba'),('TMPDIR','.tmp')]:
    directory=root/relative;directory.mkdir(parents=True,exist_ok=True)
    env.append('export '+key+'='+quote(str(directory)))
(root/'r3d_env.sh').write_text('\n'.join(env)+'\n')
PY
source r3d_env.sh
python -c 'import rind._exact2d, rind._exact3d, rind3d._native, rind3d._convex, rind3d._research, numba, cupy; print("[offline] native imports OK", numba.__version__, cupy.__version__)'
echo '[offline] Installation complete. Next: source r3d_env.sh and run smoke_test.py.'
