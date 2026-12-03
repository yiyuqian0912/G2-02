#!/usr/bin/env python3
"""Read-only server inventory (Python >=3.8). Does not install, download or import CUDA packages."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys


PROBE = r'''
import importlib.metadata as md
import json, platform, re, sys, sysconfig
required=set(json.loads(sys.argv[1]))
packages={}
for dist in md.distributions():
    name=re.sub(r'[-_.]+','-',dist.metadata.get('Name','').lower())
    if name not in required:continue
    tags=[line[5:].strip() for line in (dist.read_text('WHEEL') or '').splitlines() if line.startswith('Tag: ')]
    packages[name]=dict(version=dist.version, location=str(dist.locate_file('')),
                        metadata=str(getattr(dist,'_path','')), wheel_tags=tags,
                        requires_python=dist.metadata.get('Requires-Python'))
print(json.dumps(dict(executable=sys.executable,prefix=sys.prefix,version=list(sys.version_info[:3]),
                     machine=platform.machine(),platform=sysconfig.get_platform(),packages=packages)))
'''


def command(argv, timeout=20):
    try:
        result=subprocess.run(argv,capture_output=True,text=True,timeout=timeout)
        return dict(returncode=result.returncode,stdout=result.stdout.strip(),stderr=result.stderr.strip()[:600])
    except (OSError,subprocess.TimeoutExpired) as exc:
        return dict(error=str(exc))


def discover_pythons(project, extra):
    home=Path.home()
    roots=[project,home/'RIND_Phase2_Training_Minimal',home/'G2-02',Path('/home/qq/yiyu')]
    direct=[sys.executable,shutil.which('python3'),shutil.which('python'),*extra]
    if os.environ.get('VIRTUAL_ENV'):direct.append(str(Path(os.environ['VIRTUAL_ENV'])/'bin/python'))
    skip={'data','outputs','results','offline','node_modules','.git','.cache','.build','pkgs','__pycache__','site-packages'}
    for root in roots:
        if not root.is_dir():continue
        for current,dirs,_ in os.walk(str(root)):
            relative=Path(current).relative_to(root)
            if len(relative.parts)>=4:dirs[:]=[];continue
            for name in list(dirs):
                if name in {'.venv','.runtime','venv','env'}:
                    direct.append(str(Path(current)/name/'bin/python'));dirs.remove(name)
                elif name in skip or name.startswith('.'):dirs.remove(name)
    paths=[]
    for name in direct:
        if not name:continue
        # Preserve the venv symlink path: resolving it would collapse distinct environments.
        path=str(Path(name).expanduser().absolute())
        if path not in paths and Path(path).is_file() and os.access(path,os.X_OK):paths.append(path)
    return paths


def digest(path):
    value=hashlib.sha256()
    with path.open('rb') as stream:
        for part in iter(lambda:stream.read(4*1024*1024),b''):value.update(part)
    return value.hexdigest()


def scan_archives(project, artifacts, extra):
    roots=[project/'offline',project/'deps',project/'.build',
           project/'RIND3D_Generator/vendor/canonical_geometry/.build/deps',
           Path.home()/'.cache/pip/wheels',Path.home()/'.conda/pkgs',Path('/opt/conda/pkgs'),*map(Path,extra)]
    lookup={row['filename']:row for row in artifacts}
    matches=[];seen=set()
    for root in roots:
        if not root.is_dir():continue
        for current,dirs,files in os.walk(str(root)):
            if len(Path(current).relative_to(root).parts)>=5:dirs[:]=[]
            for name in files:
                expected=lookup.get(name)
                if expected is None:continue
                path=Path(current)/name
                try:
                    if str(path) in seen or path.stat().st_size!=expected['bytes']:continue
                    seen.add(str(path))
                    actual=digest(path)
                    if actual==expected['sha256']:
                        matches.append(dict(path=str(path),target=expected['target'],sha256=actual,bytes=path.stat().st_size))
                except OSError:continue
    return matches


def cuda_libraries():
    found={}
    for prefix in Path('/usr/local').glob('cuda*'):
        for folder in [prefix/'lib64',prefix/'targets/x86_64-linux/lib']:
            if not folder.is_dir():continue
            for pattern in ['libnvrtc*.so*','libcudart.so*','libcublas*.so*','libcufft.so*',
                            'libcurand.so*','libcusolver.so*','libcusparse.so*','libnvJitLink.so*']:
                for path in folder.glob(pattern):
                    try:
                        actual=path.resolve()
                        if actual.is_file():found[str(actual)]=dict(path=str(actual),bytes=actual.stat().st_size)
                    except OSError:pass
    return list(found.values())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project',type=Path,default=Path('/home/qq/yiyu/RIND3D_Server'))
    parser.add_argument('--target',type=Path,default=Path(__file__).with_name('rind3d_inventory_target.json'))
    parser.add_argument('--output',type=Path,default=Path('/home/qq/yiyu/rind3d_server_inventory.json'))
    parser.add_argument('--python',action='append',default=[])
    parser.add_argument('--cache',action='append',default=[])
    args=parser.parse_args()
    target=json.loads(args.target.read_text());wanted=target['packages']
    environments=[];errors=[];prefixes=set()
    for path in discover_pythons(args.project,args.python):
        probe=command([path,'-I','-c',PROBE,json.dumps(list(wanted))])
        if probe.get('returncode')!=0:
            errors.append(dict(python=path,result=probe));continue
        try:record=json.loads(probe['stdout'])
        except ValueError:
            errors.append(dict(python=path,result=probe));continue
        if record['prefix'] in prefixes:continue
        prefixes.add(record['prefix']);record['requested_executable']=path
        record['exact_version_matches']={name:record['packages'][name] for name,version in wanted.items()
                                        if name in record['packages'] and record['packages'][name]['version']==version}
        record['target_python_compatible']=(record['version'][:2]==[3,12] and record['machine']=='x86_64' and record['platform'].startswith('linux'))
        environments.append(record)
        print('Python {} | {} | exact target versions {}/{}'.format(path,record['version'],len(record['exact_version_matches']),len(wanted)),flush=True)
    archives=scan_archives(args.project,target['artifacts'],args.cache)
    tools={}
    for name,flags in [('g++',['-dumpfullversion','-dumpversion']),('g++-11',['--version']),('g++-12',['--version']),
                       ('g++-13',['--version']),('g++-14',['--version']),('cmake',['--version']),('uv',['--version']),('micromamba',['--version'])]:
        path=shutil.which(name)
        if path:tools[name]=dict(path=path,result=command([path]+flags))
    report=dict(project=str(args.project),target=target['profile'],environments=environments,probe_errors=errors,
                tools=tools,matching_archives=archives,
                system_packages=command(['dpkg-query','-W','-f=${Package}\t${Version}\t${Status}\n',
                    'build-essential','libgmp-dev','libmpfr-dev','libzstd-dev','libboost-dev','curl','git','xz-utils','libarchive-tools',
                    'cuda-toolkit-12-4','cuda-nvrtc-12-4','cuda-cudart-12-4','libcublas-12-4','libcufft-12-4',
                    'libcurand-12-4','libcusolver-12-4','libcusparse-12-4']),
                system_cuda_libraries=cuda_libraries(),
                gpus=command(['nvidia-smi','--query-gpu=index,name,driver_version','--format=csv,noheader']),
                note='Metadata matches are candidates for reuse, not import/ABI verification. Nothing was installed, downloaded or modified in existing environments.')
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(report,indent=2)+'\n')
    unique={row['target']:row['bytes'] for row in archives}
    print('Exact cached archives: {}; {:.1f} MiB can be omitted directly'.format(len(unique),sum(unique.values())/1048576))
    print('Saved: '+str(args.output))


if __name__=='__main__':main()
