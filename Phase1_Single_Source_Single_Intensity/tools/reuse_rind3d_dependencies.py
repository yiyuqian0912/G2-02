#!/usr/bin/env python3
"""Server-side, offline reuse checks. Existing environments are read-only."""
import argparse
import base64
import ctypes
import hashlib
import importlib.metadata
import json
from pathlib import Path, PurePosixPath
import shlex
import shutil
import subprocess
import sys
import sysconfig

EXPORT = r'''
import importlib.metadata as md
import json, pathlib, sys
out=[]
for item in json.loads(sys.argv[1]):
    dist=md.distribution(item['name'])
    if dist.version != item['version']:raise RuntimeError('Source version changed: '+item['name'])
    tags=[line[5:].strip() for line in (dist.read_text('WHEEL') or '').splitlines() if line.startswith('Tag: ')]
    if not tags or any(tag not in ('py3-none-any','py2-none-any','py2.py3-none-any') for tag in tags):
        raise RuntimeError('Reuse copy only accepts pure Python wheels: '+item['name'])
    files=[]
    for file in dist.files or []:
        path=pathlib.PurePosixPath(str(file))
        if path.is_absolute() or '..' in path.parts:raise RuntimeError('Non-site-package RECORD path')
        if '__pycache__' in path.parts or path.suffix=='.pyc':continue
        h=file.hash
        files.append(dict(relative=str(path),source=str(file.locate()),hash_mode=h.mode if h else None,hash_value=h.value if h else None))
    if not files:raise RuntimeError('No file RECORD: '+item['name'])
    out.append(dict(name=item['name'],version=dist.version,files=files))
print(json.dumps(out))
'''


def copy_packages(plan, destination):
    wanted=plan['copy_python_packages']
    needed=[]
    for item in wanted:
        try:version=importlib.metadata.version(item['name'])
        except importlib.metadata.PackageNotFoundError:version=None
        if version==item['version']:continue
        if version is not None:
            raise RuntimeError('Private environment has a different version of '+item['name'])
        needed.append(item)
    if not needed:return []
    result=subprocess.run([plan['source_python'],'-I','-c',EXPORT,json.dumps(needed)],capture_output=True,text=True,check=True)
    exported=json.loads(result.stdout)
    for item in exported:
        for row in item['files']:
            relative=PurePosixPath(row['relative'])
            if relative.is_absolute() or '..' in relative.parts:raise RuntimeError('Unsafe copied distribution path')
            source=Path(row['source'])
            if row['hash_mode']:
                h=hashlib.new(row['hash_mode']);h.update(source.read_bytes())
                value=base64.urlsafe_b64encode(h.digest()).rstrip(b'=').decode()
                if value!=row['hash_value']:raise RuntimeError('Installed file differs from RECORD: '+str(source))
    # Verify everything before changing the private destination. Sources are never modified.
    for item in exported:
        for row in item['files']:
            target=destination/row['relative'];target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(row['source'],target)
    return [dict(name=item['name'],version=item['version']) for item in exported]


def validate_cuda(plan):
    root=Path(plan['cuda_root'])
    if not any((root/relative).is_file() for relative in ['include/vector_types.h','targets/x86_64-linux/include/vector_types.h']):
        raise RuntimeError('CUDA 12.4 runtime headers missing under '+str(root))
    libraries=plan['cuda_libraries']
    handles={}
    for key in ['nvjitlink','builtins','nvrtc','cudart','cublaslt','cublas','cufft','curand','cusparse','cusolver']:
        path=Path(libraries[key])
        if not path.is_file():raise RuntimeError('Installed CUDA library missing: '+str(path))
        handles[key]=ctypes.CDLL(str(path),mode=ctypes.RTLD_GLOBAL)
    major=ctypes.c_int();minor=ctypes.c_int()
    result=handles['nvrtc'].nvrtcVersion(ctypes.byref(major),ctypes.byref(minor))
    if result or (major.value,minor.value)!=(12,4):raise RuntimeError('Expected system NVRTC 12.4')
    version=ctypes.c_int()
    if handles['cudart'].cudaRuntimeGetVersion(ctypes.byref(version)) or version.value!=12040:
        raise RuntimeError('Expected installed CUDA runtime 12.4')
    driver=ctypes.CDLL('libcuda.so.1');driver_version=ctypes.c_int()
    if driver.cuDriverGetVersion(ctypes.byref(driver_version)) or driver_version.value<12040:
        raise RuntimeError('Driver CUDA API must be >=12.4')
    return dict(cuda_root=str(root),libraries=libraries,nvrtc=[major.value,minor.value],
                runtime_api=version.value,driver_api=driver_version.value)


def environment(root, plan):
    runtime=root/'.runtime_reuse';toolchain=root/'.toolchain'
    cuda=Path(plan['cuda_root']);libdirs=list(dict.fromkeys(str(Path(p).parent) for p in plan['cuda_libraries'].values()))
    modules=[root/'RIND3D_Dataset100K',root/'RIND3D_Dataset1K',root/'RIND3D_Posterior/src',
             root/'RIND3D_Generator/curved',root/'RIND3D_Generator/src',root/'RIND3D_Generator/vendor/canonical_geometry/src']
    quote=shlex.quote
    lines=['# Reuse the audited server CUDA; Python packages live in a separate venv.',
           'export R3D_REPO='+quote(str(root)),
           'export R3D_WORK_ROOT="${R3D_WORK_ROOT:-/home/qq/yiyu}"',
           'export NPY_DISABLE_CPU_FEATURES=X86_V4,AVX512_ICL,AVX512_SPR',
           'export OPENBLAS_CORETYPE=Haswell',
           'export PATH='+quote(':'.join([str(runtime/'bin'),str(toolchain/'bin'),str(cuda/'bin')]))+':"$PATH"',
           'export LD_LIBRARY_PATH='+quote(':'.join(libdirs+[str(toolchain/'lib')]))+'${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}',
           'export CUDA_PATH='+quote(str(cuda)), 'export CUDA_HOME='+quote(str(cuda)),
           'export RIND_NVRTC_LIBRARY='+quote(plan['cuda_libraries']['nvrtc']),
           'export PYTHONPATH='+quote(':'.join(map(str,modules))),
           'unset CONDA_PREFIX CONDA_DEFAULT_ENV',
           'export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1',
           'export PIP_NO_INDEX=1 PIP_DISABLE_PIP_VERSION_CHECK=1 UV_OFFLINE=1']
    for key,relative in [('XDG_CACHE_HOME','.cache'),('PIP_CACHE_DIR','.cache/pip'),
                         ('CUDA_CACHE_PATH','.cache/cuda'),('CUPY_CACHE_DIR','.cache/cupy'),
                         ('NUMBA_CACHE_DIR','.cache/numba'),('TMPDIR','.tmp')]:
        directory=root/relative;directory.mkdir(parents=True,exist_ok=True)
        lines.append('export '+key+'='+quote(str(directory)))
    (root/'r3d_env.sh').write_text('\n'.join(lines)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['source-python','cuda-root','cuda-libdir','validate-cuda','copy-python','environment'])
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parent)
    args=parser.parse_args();root=args.root.resolve()
    plan=json.loads((root/'offline/SERVER_REUSE.json').read_text())
    if args.action=='source-python':print(plan['source_python'])
    elif args.action=='cuda-root':print(plan['cuda_root'])
    elif args.action=='cuda-libdir':print(str(Path(plan['cuda_libraries']['nvrtc']).parent))
    elif args.action=='validate-cuda':
        report=validate_cuda(plan);(root/'CUDA_REUSE_CHECK.json').write_text(json.dumps(report,indent=2)+'\n')
        print('[reuse] Installed CUDA 12.4 libraries validated')
    elif args.action=='copy-python':
        copied=copy_packages(plan,Path(sysconfig.get_paths()['purelib']))
        (root/'PYTHON_REUSE_CHECK.json').write_text(json.dumps(dict(source=plan['source_python'],copied=copied),indent=2)+'\n')
        print('[reuse] Pure Python packages copied locally:',copied)
    else:environment(root,plan)


if __name__=='__main__':main()
