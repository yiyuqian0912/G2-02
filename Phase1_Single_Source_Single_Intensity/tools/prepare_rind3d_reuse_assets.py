#!/usr/bin/env python3
"""Trim the offline deployment using a specific, already collected server inventory."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
import shutil

from prepare_rind3d_offline import download, check


def link(source, target):
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():return
    try:os.link(source,target)
    except OSError:shutil.copyfile(source,target)


def make_plan(report, target_versions):
    choices=[e for e in report['environments'] if e.get('target_python_compatible')]
    choices.sort(key=lambda e:('RIND_Phase2_Training_Minimal/.venv/' not in e['requested_executable'],
                               -len(e.get('exact_version_matches',{}))))
    if not choices:raise ValueError('No compatible existing Linux Python 3.12 found')
    env=choices[0]
    libraries={}
    prefixes=dict(nvjitlink='libnvJitLink.so.',builtins='libnvrtc-builtins.so.',nvrtc='libnvrtc.so.',
                  cudart='libcudart.so.',cublaslt='libcublasLt.so.',cublas='libcublas.so.',cufft='libcufft.so.',
                  curand='libcurand.so.',cusparse='libcusparse.so.',cusolver='libcusolver.so.')
    for key,prefix in prefixes.items():
        rows=[row for row in report.get('system_cuda_libraries',[]) if Path(row['path']).name.startswith(prefix)]
        if len(rows)!=1:raise ValueError('Need one audited system CUDA library for '+key)
        libraries[key]=rows[0]['path']
    root=libraries['nvrtc'].split('/targets/')[0]
    if root!='/usr/local/cuda-12.4':raise ValueError('Current slim profile expects audited /usr/local/cuda-12.4')
    copied=[]
    for name in ['packaging','typing-extensions']:
        item=env.get('packages',{}).get(name)
        if item and item['version']==target_versions[name] and item.get('wheel_tags')==['py3-none-any']:
            copied.append(dict(name=name,version=item['version']))
    return dict(source_python=env['requested_executable'],source_python_version=env['version'],
                copy_python_packages=copied,cuda_root=root,cuda_libraries=libraries,
                project=report['project'],note='System CUDA is intentionally used instead of the optional PyPI CUDA component wheels; GPU smoke is mandatory.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inventory',type=Path,required=True)
    parser.add_argument('--base',type=Path,required=True)
    parser.add_argument('--toolchain-solve',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    original=(args.base/'requirements.txt').read_text()
    versions=dict(re.findall(r'^([\w-]+)==([^\s\\;]+)',original,re.M))
    plan=make_plan(json.loads(args.inventory.read_text()),versions)
    plan['inventory_sha256']=hashlib.sha256(args.inventory.read_bytes()).hexdigest()
    (args.out/'SERVER_REUSE.json').write_text(json.dumps(plan,indent=2)+'\n')
    # Preserve the existing hash locks for all retained Python distributions.
    blocks=re.split(r'(?=^[\w-]+==)',original,flags=re.M)
    retained=[];names=set()
    for block in blocks:
        match=re.match(r'^([\w-]+)==',block)
        if match is None:continue
        name=match.group(1)
        if name.startswith('nvidia-') or name=='cuda-toolkit':continue
        retained.append(block);names.add(name)
    (args.out/'requirements.txt').write_text('# Linux Python 3.12; CUDA libraries supplied by audited server installation.\n'+''.join(retained))
    copied={item['name'] for item in plan['copy_python_packages']}
    for source in (args.base/'wheels').glob('*.whl'):
        from packaging.utils import parse_wheel_filename
        name=str(parse_wheel_filename(source.name)[0])
        if name in names and name not in copied:link(source,args.out/'wheels'/source.name)
    solve=json.loads(args.toolchain_solve.read_text())
    fetch={r['name']:r for r in solve['actions']['FETCH']}
    packages=[]
    for row in solve['actions']['LINK']:
        source=fetch[row['name']]
        if row['name']=='python':raise ValueError('Compiler-only lock must not include another Python')
        packages.append({key:source[key] for key in ['name','version','fn','url','sha256','md5','size','subdir']})
    def materialize(row):
        previous=args.base/'conda'/row['fn']
        if previous.exists():link(previous,args.out/'conda'/row['fn'])
        else:download(row['url'],args.out/'conda'/row['fn'],row['sha256'])
    with ThreadPoolExecutor(max_workers=5) as pool:list(pool.map(materialize,packages))
    (args.out/'conda-packages.json').write_text(json.dumps(packages,indent=2)+'\n')
    for folder in ['bin','deps','bootstrap']:
        for source in (args.base/folder).iterdir():
            if source.is_file():link(source,args.out/folder/source.name)
    check(args.out)


if __name__=='__main__':main()
