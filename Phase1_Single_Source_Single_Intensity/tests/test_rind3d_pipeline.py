import hashlib
import importlib.util
import json
from pathlib import Path
import struct
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

TOOLS=Path(__file__).resolve().parents[1]/'tools'


def load(name):
    spec=importlib.util.spec_from_file_location(name,TOOLS/(name+'.py'))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


checks=load('rind3d_pipeline_checks')


def canary_fixture(root):
    (root/'manifest').mkdir(parents=True);(root/'labels/journal').mkdir(parents=True)
    (root/'scenes/0000').mkdir(parents=True);(root/'plans').mkdir()
    records=[dict(slot=s,status='accepted',k=1,windows=[[64,1,1]]*12) for s in range(256)]
    (root/'manifest/physical.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
    consolidated=[dict(slot=s,statuses=dict(certified_stat=12)) for s in range(256)]
    (root/'labels/consolidated.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in consolidated))
    (root/'VERIFY.json').write_text('{"ok":true}')
    (root/'CODE.json').write_text('{"digest":"same"}')
    (root/'CONTRACT.json').write_text('{"n_scenes":100000}')
    (root/'scenes/0000/000000.npz').write_bytes(b'fixture-container')
    (root/'labels/journal/old.r3lj').write_bytes(b'fixture-journal')
    return root


def test_completed_labels_required_and_seeding_is_independent(tmp_path):
    canary=canary_fixture(tmp_path/'canary');full=tmp_path/'full'
    checks.check(canary,256);checks.seed(canary,full)
    assert (full/'labels/journal/old.r3lj').read_bytes()==b'fixture-journal'
    original=(canary/'manifest/physical.jsonl').read_bytes()
    with (full/'manifest/physical.jsonl').open('a') as stream:stream.write('NEW FULL RECORD\n')
    checks.seed(canary,full)
    assert (full/'manifest/physical.jsonl').read_text().endswith('NEW FULL RECORD\n')
    assert (canary/'manifest/physical.jsonl').read_bytes()==original
    assert not (full/'VERIFY.json').exists()


def test_incomplete_canary_labels_stop_gate(tmp_path):
    root=canary_fixture(tmp_path/'canary')
    records=[dict(slot=s,statuses=dict(certified_stat=12)) for s in range(256)]
    records[0]['statuses']=dict(certified_stat=11,engine_failure=1)
    (root/'labels/consolidated.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
    with pytest.raises(RuntimeError,match='incomplete/failed'):checks.check(root,256)


def test_stream_journal_valid_and_corrupt(tmp_path):
    def frame(key,data):
        header=json.dumps(dict(key=key,n=len(data),sha256=hashlib.sha256(data).hexdigest())).encode()
        return b'R3LJ'+struct.pack('<I',len(header))+header+data
    path=tmp_path/'journal';data=frame('a',b'first')+frame('b',b'second')
    path.write_bytes(data);assert list(checks.stream_journal(path))==[('a',b'first'),('b',b'second')]
    path.write_bytes(data[:-1])
    assert list(checks.stream_journal(path))==[('a',b'first')]
    path.write_bytes(data[:-1]+bytes([data[-1]^1]))
    with pytest.raises(RuntimeError,match='Corrupt'):list(checks.stream_journal(path))
    path.write_bytes(b'badmagic')
    with pytest.raises(RuntimeError,match='header'):list(checks.stream_journal(path))


def test_worker_success_order_and_canary_gate_failure(tmp_path,monkeypatch):
    module=load('rind3d_pipeline')
    root=tmp_path/'project';root.mkdir();runs=root/'pipeline_runs';runs.mkdir()
    monkeypatch.setattr(module,'ROOT',root);monkeypatch.setattr(module,'RUNS',runs);monkeypatch.setattr(module,'LATEST',runs/'latest.json')
    monkeypatch.setattr(module.signal,'signal',lambda *a:None)
    monkeypatch.setattr(module.subprocess,'check_output',lambda *a,**kw:'/fake/python\n')
    args=SimpleNamespace(gpus='0,2',canary_root=str(tmp_path/'canary'),full_root=str(tmp_path/'full'))
    for phase,fail in [('canary',False),('canary',True),('full',False),('full',True)]:
        args.phase=phase
        state=dict(log=str(runs/'test.log'));module.LATEST.write_text(json.dumps(state));stages=[]
        def fake_execute(state,stage,command,dataset=None):
            stages.append(stage)
            if fail and stage=='canary_complete_gate':raise RuntimeError('incomplete canary')
        monkeypatch.setattr(module,'execute',fake_execute)
        result=module.worker(args)
        if fail:
            assert result==1 and 'full_100000' not in stages
            assert json.loads(module.LATEST.read_text())['status']=='failed'
        else:
            assert result==0
            if phase=='canary':
                assert 'canary_256' in stages and 'full_100000' not in stages and 'seed_full_from_canary' not in stages
            else:
                assert stages.index('canary_complete_gate')<stages.index('offline_install')<stages.index('full_100000')<stages.index('full_complete_gate')
                assert 'canary_256' not in stages and 'canary_256_resume' not in stages
            assert json.loads(module.LATEST.read_text())['status']=='complete'


def test_detached_launch_saves_setup_failure_and_does_not_continue(tmp_path):
    root=tmp_path/'deployed';root.mkdir()
    (root/'pipeline_100k.py').write_bytes((TOOLS/'rind3d_pipeline.py').read_bytes())
    (root/'setup.sh').write_text('#!/bin/bash\necho TEST_SETUP_FAILED\nexit 7\n')
    # /usr/bin:/bin excludes optional host tmux, exercising the no-install fallback.
    import os
    env=dict(os.environ,PATH='/usr/bin:/bin',R3D_WORK_ROOT=str(tmp_path))
    result=subprocess.run([sys.executable,str(root/'pipeline_100k.py'),'start','--gpus','0'],env=env,capture_output=True,text=True)
    assert result.returncode==0,result.stderr
    latest=root/'pipeline_runs/latest.json'
    for _ in range(100):
        state=json.loads(latest.read_text())
        if state.get('status')=='failed':break
        time.sleep(.05)
    assert state['status']=='failed' and state['stage']=='offline_install' and state['exit_code']==1
    text=Path(state['log']).read_text()
    assert 'TEST_SETUP_FAILED' in text and 'gpu_smoke' not in text


def test_foreground_canary_mirrors_output_and_returns_failure(tmp_path):
    import os
    root=tmp_path/'deployed';root.mkdir()
    (root/'pipeline_100k.py').write_bytes((TOOLS/'rind3d_pipeline.py').read_bytes())
    (root/'setup.sh').write_text('#!/bin/bash\necho FOREGROUND_PROGRESS\nexit 7\n')
    result=subprocess.run([sys.executable,str(root/'pipeline_100k.py'),'canary','--gpus','0'],
                          env=dict(os.environ,R3D_WORK_ROOT=str(tmp_path)),capture_output=True,text=True)
    assert result.returncode==1 and 'FOREGROUND_PROGRESS' in result.stdout
    state=json.loads((root/'pipeline_runs/latest.json').read_text())
    assert state['phase']=='canary' and state['backend']=='foreground' and state['status']=='failed'
    assert 'FOREGROUND_PROGRESS' in Path(state['log']).read_text()


def test_full_launch_preserves_phase_and_displays_tmux_log(tmp_path,monkeypatch):
    import shutil
    module=load('rind3d_pipeline');root=tmp_path/'project';root.mkdir()
    monkeypatch.setattr(module,'ROOT',root);monkeypatch.setattr(module,'RUNS',root/'pipeline_runs')
    monkeypatch.setattr(module,'LATEST',root/'pipeline_runs/latest.json')
    monkeypatch.setattr(sys,'argv',['pipeline_100k.py','start','--phase','full','--work-root',str(tmp_path),'--gpus','0-7',
                                    '--verified-smoke',str(tmp_path/'profiles.json')])
    monkeypatch.setattr(shutil,'which',lambda name:'/usr/bin/tmux')
    commands=[]
    def run(command,**kwargs):
        commands.append(command)
        return SimpleNamespace(returncode=1 if 'has-session' in command else 0)
    monkeypatch.setattr(module.subprocess,'run',run)
    assert module.main()==0
    command=next(c for c in commands if 'new-session' in c)[-1]
    assert '--phase full' in command and 'tee -a' in command and 'pipefail' in command
    assert '--verified-smoke' in command
    assert json.loads(module.LATEST.read_text())['phase']=='full'


def test_smoke_failure_prints_saved_details_and_preserves_failure(tmp_path,monkeypatch,capsys):
    module=load('rind3d_pipeline')
    monkeypatch.setattr(module,'ROOT',tmp_path);monkeypatch.setattr(module,'LATEST',tmp_path/'latest.json')
    report={'1_environment':dict(ok=True),'4d_physical_fixtures_v3':dict(ok=False,detail=dict(results=[dict(scene_id=False,crops=True)]))}
    (tmp_path/'smoke_report.json').write_text(json.dumps(report))
    state=dict(log=str(tmp_path/'test.log'))
    with pytest.raises(subprocess.CalledProcessError):
        module.execute(state,'gpu_smoke',[sys.executable,'-c','raise SystemExit(1)','--work',str(tmp_path)])
    output=capsys.readouterr().out
    assert '4d_physical_fixtures_v3' in output and '"scene_id": false' in output and '1_environment' not in output


def successful_validation(module,tmp_path):
    detail=dict(numpy='2.5.4',numba='0.68.1',cupy='14.2.0',nvrtc='/system/cuda/libnvrtc.so')
    report={name:dict(ok=True) for name in module.SMOKE_STEPS};report['ok']=True
    report['1_environment']['detail']=detail
    strict=tmp_path/'strict';strict.mkdir();(strict/'smoke_report.json').write_text(json.dumps(report))
    data=dict(best_precheck=dict(overrides=module.NUMERICS_ENV,precheck_exact=True),strict_smoke_exit_code=0,
              strict_smoke=report,strict_smoke_work=str(strict))
    profiles=tmp_path/'profiles.json';profiles.write_text(json.dumps(data))
    return profiles,data


def test_reuse_requires_every_original_smoke_step_and_exact_profile(tmp_path):
    module=load('rind3d_pipeline');profiles,data=successful_validation(module,tmp_path)
    assert module.load_verified_smoke(profiles)[0]==data
    for key in ['profile','step','report_tampered']:
        edited=json.loads(json.dumps(data))
        if key=='profile':edited['best_precheck']['overrides']['OPENBLAS_CORETYPE']='wrong'
        elif key=='step':edited['strict_smoke']['4e_fastlabel_fixtures_v3']['ok']=False
        else:edited['strict_smoke']['time']='changed'
        profiles.write_text(json.dumps(edited))
        with pytest.raises(RuntimeError):module.load_verified_smoke(profiles)


def test_reuse_checks_actual_runtime_and_frozen_source(tmp_path,monkeypatch):
    module=load('rind3d_pipeline');profiles,data=successful_validation(module,tmp_path)
    monkeypatch.setattr(module,'ROOT',tmp_path);monkeypatch.setattr(module,'LATEST',tmp_path/'latest.json')
    stages=[];monkeypatch.setattr(module,'execute',lambda state,stage,command:stages.append(stage))
    runtime=dict(data['strict_smoke']['1_environment']['detail'],python=[3,12,13],prefix=str(tmp_path/'.runtime_reuse'),
                 numerics=module.NUMERICS_ENV,core=dict(digest=module.VALIDATED_CORE,files=92))
    def probe(command,**kw):
        if 'import sys;print(sys.executable)' in command:return str(tmp_path/'.runtime_reuse/bin/python')+'\n'
        return json.dumps(runtime)
    monkeypatch.setattr(module.subprocess,'check_output',probe)
    state={};module.reuse_verified_environment(state,profiles)
    assert stages==['reuse_package_verify'] and state['reused_smoke']['runtime']['core']['files']==92
    runtime['core']['digest']='different'
    with pytest.raises(RuntimeError,match='differs from the validated'):module.reuse_verified_environment({},profiles)


def test_validated_profile_skips_setup_and_smoke_but_not_canary_validation(tmp_path,monkeypatch):
    module=load('rind3d_pipeline');root=tmp_path/'project';root.mkdir();runs=root/'pipeline_runs';runs.mkdir()
    monkeypatch.setattr(module,'ROOT',root);monkeypatch.setattr(module,'RUNS',runs);monkeypatch.setattr(module,'LATEST',runs/'latest.json')
    module.LATEST.write_text(json.dumps(dict(log=str(runs/'test.log'))))
    monkeypatch.setattr(module.signal,'signal',lambda *args:None)
    monkeypatch.setattr(module,'reuse_verified_environment',lambda *args:'/fake/python')
    stages=[];monkeypatch.setattr(module,'execute',lambda state,stage,command,dataset=None:stages.append(stage))
    args=SimpleNamespace(gpus='0-7',phase='canary',work_root=str(tmp_path),canary_root=str(tmp_path/'canary'),
                         full_root=str(tmp_path/'full'),verified_smoke=str(tmp_path/'profiles.json'))
    assert module.worker(args)==0
    assert 'offline_install' not in stages and 'gpu_smoke' not in stages and 'canary_256' in stages
    assert 'canary_verify' in stages and 'canary_complete_gate' in stages and 'full_100000' not in stages


def test_all_server_entrypoints_pin_the_same_numeric_environment():
    module=load('rind3d_pipeline')
    for script in ['setup_rind3d_reuse.sh','setup_rind3d_offline.sh','setup_rind3d_server.sh','benchmark_rind3d_256.sh']:
        text=(TOOLS.parent/'scripts'/script).read_text()
        for key,value in module.NUMERICS_ENV.items():assert key+'='+value in text,script
