#!/usr/bin/env python3
"""Prepare Linux x86_64/Python 3.12 assets locally; never execute Linux binaries on Mac."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import time
import zipfile

import requests
from packaging.markers import default_environment
from packaging.requirements import Requirement
from packaging.tags import compatible_tags, cpython_tags
from packaging.utils import canonicalize_name, parse_wheel_filename

PHASE4 = Path(__file__).resolve().parents[2] / "Phase4_Multi_Source_3D"
SPECS = ['python=3.12', 'pip', 'gcc_linux-64=13', 'gxx_linux-64=13', 'cmake>=3.24,<5',
         'make', 'ninja', 'pkg-config', 'gmp', 'mpfr', 'zstd', 'libarchive']
DEPS = {'CGAL-6.2.1.tar.xz': 'b6be77c60765a8456335de991eeaf6ffec55256984e4a9ecc6a97c37bbfe85bf',
        'boost-1.92.0-1-x86_64.pkg.tar.zst': '0d795c6401c8bfa16012ada7e2e7f34934fb268f9174470edac1b389056f79bb'}


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for part in iter(lambda:stream.read(4*1024*1024),b''):h.update(part)
    return h.hexdigest()


def download(url, destination, digest):
    if destination.exists() and sha(destination)==digest:
        return
    destination.parent.mkdir(parents=True,exist_ok=True)
    temporary=destination.with_name(destination.name+'.part')
    for attempt in range(4):
        try:
            with requests.get(url,stream=True,timeout=(20,120)) as response:
                response.raise_for_status()
                with temporary.open('wb') as output:
                    for part in response.iter_content(1024*1024):output.write(part)
            if sha(temporary)!=digest:raise ValueError('SHA256 mismatch: '+destination.name)
            temporary.replace(destination)
            print(f"downloaded {destination.name} ({destination.stat().st_size/1048576:.1f} MiB)",flush=True)
            return
        except (requests.RequestException,ValueError):
            if attempt==3:raise
            time.sleep(2**attempt)


def conda_assets(base, conda):
    solve=base/'conda-solve.json'
    if not solve.exists():
        env=dict(os.environ,CONDA_PKGS_DIRS=str(base/'solver-cache'),CONDA_OVERRIDE_GLIBC='2.31',
                 CONDA_OVERRIDE_LINUX='5.4',CONDA_OVERRIDE_CUDA='12.4')
        result=subprocess.run([conda,'create','--dry-run','--json','--no-default-packages','--override-channels',
                               '-c','conda-forge','--platform','linux-64','--solver','libmamba',
                               '--prefix',str(base/'solve-only-prefix'),*SPECS],env=env,capture_output=True,text=True,check=True)
        solve.write_text(result.stdout)
    plan=json.loads(solve.read_text())
    if not plan.get('success'):raise ValueError('Conda solve failed')
    fetch={row['name']:row for row in plan['actions']['FETCH']}
    packages=[]
    for link in plan['actions']['LINK']:
        if link['name'] not in fetch:raise ValueError('Solve reused a foreign cache; resolve with a fresh CONDA_PKGS_DIRS')
        row=fetch[link['name']]
        packages.append({k:row[k] for k in ['name','version','fn','url','sha256','md5','size','subdir']})
    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(lambda r:download(r['url'],base/'conda'/r['fn'],r['sha256']),packages))
    (base/'conda-packages.json').write_text(json.dumps(packages,indent=2)+'\n')
    meta_path=base/'micromamba-meta.json'
    if not meta_path.exists():
        response=requests.get('https://api.anaconda.org/package/conda-forge/micromamba',timeout=30)
        response.raise_for_status();meta=response.json()
        row=next(x for x in reversed(meta['files']) if x.get('attrs',{}).get('subdir')=='linux-64' and x['version']==meta['latest_version'])
        data={k:row.get(k) for k in ['basename','download_url','sha256','md5','size']}
        meta_path.write_text(json.dumps(data,indent=2))
    meta=json.loads(meta_path.read_text());url=meta['download_url']
    if url.startswith('//'):url='https:'+url
    archive=base/'bootstrap'/Path(meta['basename']).name
    download(url,archive,meta['sha256'])
    binary=base/'bin/micromamba';binary.parent.mkdir(parents=True,exist_ok=True)
    with tarfile.open(archive) as source:
        binary.write_bytes(source.extractfile('bin/micromamba').read())
    binary.chmod(0o755)
    if binary.read_bytes()[:4]!=b'\x7fELF':raise ValueError('Bootstrap must be the Linux ELF executable')
    for name,digest in DEPS.items():
        destination=base/'deps'/name
        if not destination.exists():
            sources=list((PHASE4/'data/handoffs').glob('*/deps/'+name))
            if not sources:raise ValueError('Missing verified geometry source archive '+name)
            destination.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(sources[0],destination)
        if sha(destination)!=digest:raise ValueError('Geometry source checksum mismatch: '+name)


def wheel_assets(base):
    requirements=base/'requirements.txt'
    if not requirements.exists():
        lines=(PHASE4/'RIND3D_Dataset100K/handoff/env/requirements-lock.txt').read_text().splitlines()
        (base/'requirements.in').write_text('\n'.join(x for x in lines if not x.startswith('nvidia-cuda-nvrtc'))+
            '\nnvidia-cuda-nvrtc-cu12==12.4.*\nhatchling>=1.27,<2\neditables>=0.5,<1\nscikit-build-core>=0.10,<1\nsetuptools>=70\nwheel>=0.45\n')
        subprocess.run(['uv','pip','compile','--python-version','3.12','--python-platform','x86_64-manylinux_2_31',
                        '--generate-hashes',str(base/'requirements.in'),'-o',str(requirements)],check=True)
    command=[sys.executable,'-m','pip','download','--no-cache-dir','--dest',str(base/'wheels'),
             '--only-binary=:all:','--no-deps','--require-hashes','--python-version','3.12','--implementation','cp',
             '--abi','cp312','--abi','abi3']
    for platform in platforms():command+=['--platform',platform]
    subprocess.run(command+['-r',str(requirements)],check=True)


def platforms():
    return [f'manylinux_2_{version}_x86_64' for version in range(31,16,-1)]+['manylinux2014_x86_64','manylinux2010_x86_64','manylinux1_x86_64','linux_x86_64']


def check(base):
    reuse=json.loads((base/'SERVER_REUSE.json').read_text()) if (base/'SERVER_REUSE.json').exists() else None
    providers={item['name']:item['version'] for item in reuse['copy_python_packages']} if reuse else {}
    packages=json.loads((base/'conda-packages.json').read_text())
    for row in packages:
        if sha(base/'conda'/row['fn'])!=row['sha256']:raise ValueError('Corrupt conda package '+row['fn'])
    requirements=(base/'requirements.txt').read_text()
    expected={canonicalize_name(name):version for name,version in re.findall(r'^([\w-]+)==([^\s\\;]+)',requirements,re.M)}
    allowed_hashes=set(re.findall(r'--hash=sha256:([0-9a-f]{64})',requirements))
    tags=set(cpython_tags((3,12),abis=['cp312'],platforms=platforms()))|set(compatible_tags((3,12),interpreter='cp312',platforms=platforms()))
    installed={};metadata={}
    for file in sorted((base/'wheels').glob('*.whl')):
        name,version,_,wheel_tags=parse_wheel_filename(file.name)
        if name not in expected or str(version)!=expected[name]:raise ValueError('Unexpected wheel '+file.name)
        if not (tags & wheel_tags):raise ValueError('Not a target Linux cp312 wheel '+file.name)
        if sha(file) not in allowed_hashes:raise ValueError('Wheel absent from the PyPI hash lock '+file.name)
        installed[name]=str(version)
        with zipfile.ZipFile(file) as source:
            path=next(p for p in source.namelist() if p.endswith('.dist-info/METADATA'))
            from email import message_from_bytes
            metadata[name]=message_from_bytes(source.read(path)).get_all('Requires-Dist',[])
    for name,version in providers.items():
        if name in installed or expected.get(name)!=version:raise ValueError('Invalid server-reuse provider '+name)
    installed.update(providers)
    if set(expected)!=set(installed):raise ValueError('Missing wheels: '+str(set(expected)-set(installed)))
    env=default_environment();env.update(sys_platform='linux',os_name='posix',platform_system='Linux',platform_machine='x86_64',
        python_version='3.12',python_full_version='3.12.16',implementation_name='cpython',implementation_version='3.12.16',extra='')
    for name,dependencies in metadata.items():
        for raw in dependencies:
            dependency=Requirement(raw)
            if dependency.marker is not None and not dependency.marker.evaluate(env):continue
            other=canonicalize_name(dependency.name)
            if other not in installed or installed[other] not in dependency.specifier:
                raise ValueError(f'Incomplete dependency closure: {name} needs {raw}')
    for name,digest in DEPS.items():
        if sha(base/'deps'/name)!=digest:raise ValueError('Corrupt '+name)
    result=dict(platform='linux-64',python='3.12',glibc='2.31',cuda_driver_min='12.4',
                conda_packages=len(packages),wheels=len(installed)-len(providers),
                python_reused=bool(reuse),python_packages_reused=providers,
                nvrtc='system 12.4' if reuse else installed.get('nvidia-cuda-nvrtc-cu12'),
                total_bytes=sum(p.stat().st_size for p in base.rglob('*') if p.is_file() and 'solver-cache' not in p.parts),
                checked_unix=time.time())
    (base/'COMPLETE.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets',type=Path,default=PHASE4/'data/offline_assets')
    parser.add_argument('--conda',default='/opt/anaconda3/bin/conda')
    parser.add_argument('--stage',choices=['conda','wheels','check','all'],default='all')
    args=parser.parse_args();args.assets.mkdir(parents=True,exist_ok=True)
    if args.stage in ['conda','all']:conda_assets(args.assets,args.conda)
    if args.stage in ['wheels','all']:wheel_assets(args.assets)
    if args.stage in ['check','all']:check(args.assets)


if __name__=='__main__':main()
