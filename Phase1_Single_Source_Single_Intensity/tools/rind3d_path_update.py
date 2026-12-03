#!/usr/bin/env python3
"""Apply a small offline path update to the already-uploaded RIND3D package."""
import argparse
import base64
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import tarfile
import time
import zlib

PAYLOAD = ""


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for part in iter(lambda:stream.read(4*1024*1024),b''):h.update(part)
    return h.hexdigest()


def safe_relative(value):
    path=PurePosixPath(value)
    if path.is_absolute() or '..' in path.parts or not path.parts:
        raise RuntimeError('Unsafe package path: '+value)
    return Path(*path.parts)


def idle(root):
    """Do not edit a live installation or start another campaign beside it."""
    state=root/'pipeline_runs/latest.json'
    if state.exists():
        row=json.loads(state.read_text());pid=row.get('pid')
        if pid:
            try:
                cmd=Path('/proc',str(pid),'cmdline').read_bytes()
                if b'pipeline_100k.py' in cmd:raise RuntimeError('Pipeline still running in '+str(root))
            except OSError:pass
    proc=Path('/proc')
    if proc.exists():
        for path in proc.iterdir():
            if not path.name.isdigit():continue
            try:
                cmd=(path/'cmdline').read_bytes()
                if b'run_node.py' not in cmd:continue
                cwd=(path/'cwd').resolve()
                if cwd==root or root in cwd.parents:
                    raise RuntimeError('run_node.py still running in '+str(root))
            except OSError:pass


def place_archive(base, source_home):
    """Move only the verified uploaded tar/checksum, never a venv/toolchain."""
    name='RIND3D_Update.tar.gz'
    sources=[base/name,source_home/name]
    archive=next((p for p in sources if p.is_file()),None)
    if archive is None:return None
    checksum=archive.with_name(name+'.sha256')
    if not checksum.is_file():raise RuntimeError('Missing checksum: '+str(checksum))
    expected=checksum.read_text().split()[0]
    if digest(archive)!=expected:raise RuntimeError('Archive checksum failed: '+str(archive))
    destination=base/name
    if archive!=destination:
        if destination.exists():raise RuntimeError('Destination archive already exists: '+str(destination))
        shutil.move(str(archive),str(destination))
        # The validated digest, rather than stale metadata from another upload.
        (base/(name+'.sha256')).write_text(expected+'  '+name+'\n')
        checksum.unlink()
    return destination


def extract_package(archive, base):
    with tarfile.open(archive,'r|gz') as tar:
        for member in tar:
            relative=safe_relative(member.name)
            if relative.parts[0]!='RIND3D_Server':raise RuntimeError('Unexpected archive prefix')
            if member.isdir():continue
            if not member.isfile():raise RuntimeError('Package contains a link or special file')
            target=base/relative
            if target.is_symlink() or any(p.is_symlink() for p in target.parents if p!=base.parent):
                raise RuntimeError('Symlink in extraction destination: '+str(target))
            target.parent.mkdir(parents=True,exist_ok=True)
            with tar.extractfile(member) as source,target.open('wb') as stream:shutil.copyfileobj(source,stream,4*1024*1024)
            target.chmod(member.mode & 0o777)


def apply(base, payload, source_home=None):
    base=Path(base).expanduser().resolve();project=base/'RIND3D_Server'
    source_home=Path(source_home) if source_home is not None else Path.home()
    for root in {project,source_home/'RIND3D_Server'}:
        if root.exists():idle(root)
    # A fresh target uses the original archive, keeping home-installed environments untouched.
    base.mkdir(parents=True,exist_ok=True)
    archive=place_archive(base,source_home)
    marker=base/'.rind3d_path_extract.json'
    if marker.exists() or not (project/'PACKAGE_MANIFEST.json').is_file():
        if archive is None:raise RuntimeError('No uploaded archive found in '+str(base)+' or '+str(source_home))
        signature=archive.with_name(archive.name+'.sha256').read_text().split()[0]
        if marker.exists() and json.loads(marker.read_text()).get('sha256')!=signature:
            raise RuntimeError('Interrupted extraction belongs to another archive')
        if project.exists() and any(project.iterdir()) and not marker.exists():
            raise RuntimeError('Target is nonempty without a package manifest; refusing to overwrite '+str(project))
        marker.write_text(json.dumps(dict(sha256=signature)))
        extract_package(archive,base)
        marker.unlink()
    files=payload['files'];manifest=json.loads(files['PACKAGE_MANIFEST.json'])
    # Check old source/dep payload BEFORE updating deployment files. No mixed core releases.
    failures=[]
    for name,row in manifest['files'].items():
        relative=safe_relative(name);path=project/relative
        if name in files:
            if hashlib.sha256(files[name].encode()).hexdigest()!=row['sha256']:failures.append(name+' (patch hash)')
        elif not path.is_file() or digest(path)!=row['sha256']:failures.append(name)
    if failures:raise RuntimeError('Base package missing/changed: '+', '.join(failures[:12]))
    backup=project/'path_update_backups'/time.strftime('%Y%m%dT%H%M%SZ',time.gmtime())
    for name,text in files.items():
        path=project/safe_relative(name)
        if path.is_file() and path.read_bytes()!=text.encode():
            saved=backup/safe_relative(name);saved.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,saved)
        path.parent.mkdir(parents=True,exist_ok=True)
        temporary=path.with_name(path.name+'.path-update.tmp');temporary.write_text(text)
        temporary.chmod(0o755 if name.endswith(('.py','.sh')) else 0o644);temporary.replace(path)
    subprocess.run(['python3',str(project/'verify_package.py')],cwd=str(project),check=True)
    runtime=project/'.runtime_reuse/bin/python'
    if runtime.is_file() and (project/'reuse_server_deps.py').is_file():
        # Refresh launch configuration only. Do not rebuild or reinstall an already working environment.
        subprocess.run([str(runtime),str(project/'reuse_server_deps.py'),'environment','--root',str(project)],
                       cwd=str(project),check=True)
    layout=dict(work_root=str(base),code=str(project),logs=str(project/'pipeline_runs'),
                smoke=str(base/'rind3d_smoke_v3'),canary=str(base/'rind3d_v3_benchmark_256'),
                full=str(base/'rind3d_100k_v3'),export=str(base/'rind3d_256_view.tar.gz'))
    (project/'SERVER_PATHS.json').write_text(json.dumps(layout,indent=2)+'\n')
    print(json.dumps(layout,indent=2),flush=True)
    print('Paths updated. Foreground 256 only: cd '+str(project)+' && bash run_all.sh canary --gpus 0-7',flush=True)
    print('After reviewing the canary: bash run_all.sh start --phase full --gpus 0-7',flush=True)
    return layout


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base',type=Path,default=Path('/home/qq/yiyu'))
    args=parser.parse_args()
    if not PAYLOAD:parser.error('Use the generated RIND3D_Path_Update.py containing the deployment patch')
    payload=json.loads(zlib.decompress(base64.b85decode(PAYLOAD.encode())))
    apply(args.base,payload)


if __name__=='__main__':main()
