import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
from types import SimpleNamespace

import pytest

TOOLS=Path(__file__).resolve().parents[1]/'tools'


def load(name):
    spec=importlib.util.spec_from_file_location(name,TOOLS/(name+'.py'))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def fixture_archive(home):
    home.mkdir();core='RIND3D_Dataset100K/rind3d_100k/fixture.py'
    verify='''import hashlib,json
from pathlib import Path
root=Path(__file__).resolve().parent
for name,row in json.loads((root/'PACKAGE_MANIFEST.json').read_text())['files'].items():
    assert hashlib.sha256((root/name).read_bytes()).hexdigest()==row['sha256'],name
'''
    original={core:'# frozen core\n','verify_package.py':verify,'pipeline_100k.py':'# original launcher\n'}
    updated=dict(original,**{'pipeline_100k.py':'# corrected launcher\n'})
    def manifest(files):
        return json.dumps(dict(files={n:dict(sha256=hashlib.sha256(v.encode()).hexdigest(),bytes=len(v.encode())) for n,v in files.items()}))
    archive=home/'RIND3D_Update.tar.gz'
    with tarfile.open(archive,'w:gz') as tar:
        for name,text in dict(original,**{'PACKAGE_MANIFEST.json':manifest(original)}).items():
            info=tarfile.TarInfo('RIND3D_Server/'+name);info.size=len(text.encode());tar.addfile(info,io.BytesIO(text.encode()))
    archive.with_name(archive.name+'.sha256').write_text(hashlib.sha256(archive.read_bytes()).hexdigest()+'  '+archive.name+'\n')
    payload=dict(files={'PACKAGE_MANIFEST.json':manifest(updated),'pipeline_100k.py':updated['pipeline_100k.py'],
                        'verify_package.py':verify})
    return payload,core


def test_existing_upload_moves_and_updates_without_moving_old_environment(tmp_path):
    module=load('rind3d_path_update');home=tmp_path/'home';base=tmp_path/'yiyu'
    payload,core=fixture_archive(home)
    old=home/'RIND3D_Server/.runtime_reuse/bin';old.mkdir(parents=True);(old/'python').write_text('OLD ENVIRONMENT')
    (base/'rind3d_100k_v3').mkdir(parents=True);marker=base/'rind3d_100k_v3/preserved';marker.write_text('cached result')
    result=module.apply(base,payload,home)
    assert (old/'python').read_text()=='OLD ENVIRONMENT'
    assert not (base/'RIND3D_Server/.runtime_reuse').exists()
    assert marker.read_text()=='cached result' and not (home/'RIND3D_Update.tar.gz').exists()
    assert (base/'RIND3D_Update.tar.gz').is_file() and (base/'RIND3D_Update.tar.gz.sha256').is_file()
    assert (base/'RIND3D_Server'/core).read_text()=='# frozen core\n'
    assert result['smoke']==str(base/'rind3d_smoke_v3') and result['export']==str(base/'rind3d_256_view.tar.gz')
    backup=list((base/'RIND3D_Server/path_update_backups').glob('*/pipeline_100k.py'))
    assert backup and backup[0].read_text()=='# original launcher\n'
    assert module.apply(base,payload,home)==result


def test_partial_archive_never_unpacked(tmp_path):
    module=load('rind3d_path_update');home=tmp_path/'home';payload,_=fixture_archive(home)
    (home/'RIND3D_Update.tar.gz').write_bytes(b'partial upload')
    base=tmp_path/'yiyu'
    with pytest.raises(RuntimeError,match='checksum failed'):module.apply(base,payload,home)
    assert not (base/'RIND3D_Server').exists() and (home/'RIND3D_Update.tar.gz').is_file()


def test_interrupted_extraction_can_resume(tmp_path,monkeypatch):
    module=load('rind3d_path_update');home=tmp_path/'home';base=tmp_path/'yiyu';payload,_=fixture_archive(home)
    extract=module.extract_package
    def interrupt(archive,destination):
        partial=destination/'RIND3D_Server/partial';partial.parent.mkdir(parents=True);partial.write_text('interrupted')
        raise InterruptedError('transfer interrupted')
    monkeypatch.setattr(module,'extract_package',interrupt)
    with pytest.raises(InterruptedError):module.apply(base,payload,home)
    assert (base/'.rind3d_path_extract.json').exists()
    monkeypatch.setattr(module,'extract_package',extract)
    module.apply(base,payload,home)
    assert not (base/'.rind3d_path_extract.json').exists() and (base/'RIND3D_Server/SERVER_PATHS.json').is_file()


def test_changed_core_blocks_patch_before_launcher_write(tmp_path):
    module=load('rind3d_path_update');home=tmp_path/'home';base=tmp_path/'yiyu'
    payload,core=fixture_archive(home);module.apply(base,payload,home)
    project=base/'RIND3D_Server';(project/core).write_text('changed core')
    original=(project/'pipeline_100k.py').read_bytes()
    with pytest.raises(RuntimeError,match='Base package missing/changed'):module.apply(base,payload,home)
    assert (project/'pipeline_100k.py').read_bytes()==original


def test_canonical_default_rejects_running_code_from_home(tmp_path):
    root=tmp_path/'home/RIND3D_Server';root.mkdir(parents=True)
    source=root/'pipeline_100k.py';source.write_bytes((TOOLS/'rind3d_pipeline.py').read_bytes())
    env=dict(os.environ);env.pop('R3D_WORK_ROOT',None)
    result=subprocess.run([sys.executable,str(source),'start','--gpus','0'],env=env,capture_output=True,text=True)
    assert result.returncode==2 and '/home/qq/yiyu' in result.stderr
    assert not (root/'pipeline_runs').exists()


def test_pipeline_smoke_and_export_use_work_root(tmp_path,monkeypatch):
    module=load('rind3d_pipeline');root=tmp_path/'yiyu/RIND3D_Server';runs=root/'pipeline_runs';runs.mkdir(parents=True)
    monkeypatch.setattr(module,'ROOT',root);monkeypatch.setattr(module,'RUNS',runs);monkeypatch.setattr(module,'LATEST',runs/'latest.json')
    monkeypatch.setattr(module.signal,'signal',lambda *a:None)
    monkeypatch.setattr(module.subprocess,'check_output',lambda *a,**kw:'/fake/python\n')
    module.LATEST.write_text(json.dumps(dict(log=str(runs/'test.log'))));commands={}
    monkeypatch.setattr(module,'execute',lambda state,stage,command,dataset=None:commands.update({stage:list(map(str,command))}))
    args=SimpleNamespace(gpus='0-7',work_root=str(root.parent),canary_root=str(root.parent/'rind3d_v3_benchmark_256'),
                         full_root=str(root.parent/'rind3d_100k_v3'))
    assert module.worker(args)==0
    assert str(root.parent/'rind3d_smoke_v3') in commands['gpu_smoke']
    assert commands['canary_visualization_package'][-1]==str(root.parent/'rind3d_256_view.tar.gz')
    assert not any(str(Path.home()/'rind3d_') in part for cmd in commands.values() for part in cmd)


def test_export_wrapper_keeps_export_inside_work_root(tmp_path):
    package=load('package_rind3d_server');work=tmp_path/'yiyu';canary=work/'rind3d_v3_benchmark_256'
    (canary/'manifest').mkdir(parents=True);(canary/'manifest/physical.jsonl').write_text('{}\n')
    (canary/'labels/journal').mkdir(parents=True);(canary/'labels/journal/skip').write_text('not for visualization')
    script=tmp_path/'pack_256_view.sh';script.write_text(package.PACK_VIEW)
    env=dict(os.environ,HOME=str(tmp_path/'different_home'),R3D_WORK_ROOT=str(work))
    subprocess.run(['bash',str(script)],env=env,capture_output=True,text=True,check=True)
    export=work/'rind3d_256_view.tar.gz';assert export.is_file()
    with tarfile.open(export) as tar:
        assert any(name.endswith('manifest/physical.jsonl') for name in tar.getnames())
        assert not any('labels/journal' in name for name in tar.getnames())
