import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

TOOLS=Path(__file__).resolve().parents[1]/'tools'


def load(name):
    spec=importlib.util.spec_from_file_location(name,TOOLS/(name+'.py'))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def test_gpu_process_attribution_and_missing_metrics(monkeypatch):
    module=load('performance_monitor')
    def fake(query,kind='gpu'):
        if kind=='compute-apps':return [['10','GPU-a','100'],['999','GPU-a','900'],['20','GPU-b','500']]
        return [['0','GPU-a','NVIDIA H20','80','35','1000','97280','150','500'],
                ['1','GPU-b','NVIDIA H20','N/A','0','500','97280','N/A','500']]
    monkeypatch.setattr(module,'smi_rows',fake)
    rows,error=module.gpu_snapshot({0,1},{10})
    assert error is None and rows[0]['used_mib']==1000 and rows[0]['our_compute_memory_mib']==100
    assert rows[1]['util_gpu_pct'] is None and rows[1]['our_compute_memory_mib']==0


def test_process_stat_parsing_tree_and_pid_reuse(tmp_path):
    module=load('performance_monitor')
    def proc(pid,children,ticks,start):
        root=tmp_path/str(pid);(root/'task'/str(pid)).mkdir(parents=True)
        fields=['S']+['0']*21;fields[11]=str(ticks);fields[19]=str(start);fields[21]='12'
        (root/'stat').write_text(str(pid)+' (program with ) spaces) '+' '.join(fields))
        (root/'io').write_text('read_bytes: 1048576\nwrite_bytes: 2097152\n')
        (root/'task'/str(pid)/'children').write_text(children)
    proc(100,'101',20,1);proc(101,'',10,2)
    previous=module.process_tree(100,tmp_path)
    assert set(previous)=={100,101} and previous[100]['ticks']==20
    current={100:dict(previous[100],ticks=120,read_bytes=2097152),
             101:dict(previous[101],start=999,ticks=1000000)}
    result=module.process_delta(previous,current,2)
    assert result['cpu_cores']==100/os.sysconf('SC_CLK_TCK')/2
    assert result['disk_read_mib_s']==.5


def test_monitor_bounded_tail_summary_and_final_progress(tmp_path,monkeypatch):
    module=load('performance_monitor')
    progress=tmp_path/'data/logs/progress.jsonl';progress.parent.mkdir(parents=True)
    progress.write_text('x'*200000+'\n'+json.dumps(dict(event='progress',labels_this_run=3))+'\n{"torn":')
    assert module.tail_record(progress)['labels_this_run']==3
    monkeypatch.setattr(module,'resources',lambda *args:{'affinity_cpus':64})
    monkeypatch.setattr(module,'process_tree',lambda pid:{pid:dict(ticks=10,start=1,rss=2**30)})
    monkeypatch.setattr(module,'host_snapshot',lambda:{})
    monkeypatch.setattr(module,'gpu_snapshot',lambda *args:([dict(index=0,util_gpu_pct=50,used_mib=2048,our_compute_memory_mib=1024)],None))
    monitor=module.Monitor(100,[0,1],tmp_path/'perf.jsonl',tmp_path/'data',2).start()
    monitor.thread.join(.1)
    with progress.open('a') as stream:stream.write('\n'+json.dumps(dict(event='final',labels_this_run=7))+'\n')
    monitor.stop()
    report=json.loads(monitor.summary_path.read_text())
    assert report['gpus']['0']['mean_util_pct']==50 and report['gpu_indices_without_samples']==[1]
    assert report['peak_our_rss_sum_gib']==1 and report['last_progress']['labels_this_run']==7
    assert monitor.path.stat().st_size<20000


def test_runtime_controls_propagate_to_canary_resume_and_full(tmp_path,monkeypatch):
    module=load('rind3d_pipeline');root=tmp_path/'project';root.mkdir()
    runs=root/'pipeline_runs';runs.mkdir()
    monkeypatch.setattr(module,'ROOT',root);monkeypatch.setattr(module,'RUNS',runs);monkeypatch.setattr(module,'LATEST',runs/'latest.json')
    monkeypatch.setattr(module.signal,'signal',lambda *args:None)
    monkeypatch.setattr(module.subprocess,'check_output',lambda *a,**kw:'/fake/python\n')
    args=SimpleNamespace(gpus='0-7',canary_root=str(tmp_path/'canary'),full_root=str(tmp_path/'full'),
                         phys_per_gpu=2,label_gpu_per_gpu=4,label_cpu='8',rss_gb=6,reserve_cpus=4,progress_s=15,monitor_interval=5)
    for resume in [False,True]:
        if resume:Path(args.canary_root).mkdir()
        module.LATEST.write_text(json.dumps(dict(log=str(runs/'test.log'))));commands={}
        monkeypatch.setattr(module,'execute',lambda state,stage,command,dataset=None:commands.update({stage:list(map(str,command))}))
        assert module.worker(args)==0
        for key in ['canary_256_resume' if resume else 'canary_256']:
            command=commands[key]
            for name,value in [('phys-per-gpu','2'),('label-gpu-per-gpu','4'),('label-cpu','8'),('rss-gb','6'),('reserve-cpus','4')]:
                assert command[command.index('--'+name)+1]==value
        assert json.loads(module.LATEST.read_text())['gpu_indices']==list(range(8))
    args.phase='full';module.LATEST.write_text(json.dumps(dict(log=str(runs/'test.log'))));commands={}
    assert module.worker(args)==0
    command=commands['full_100000']
    assert command[command.index('--label-gpu-per-gpu')+1]=='4'
    assert 'canary_256' not in commands and 'canary_256_resume' not in commands


def test_real_stage_monitor_records_without_cuda_and_preserves_exit_status(tmp_path,monkeypatch):
    monkeypatch.syspath_prepend(str(TOOLS))
    import performance_monitor
    module=load('rind3d_pipeline')
    monkeypatch.setattr(module,'ROOT',tmp_path);monkeypatch.setattr(module,'LATEST',tmp_path/'latest.json')
    # Emulate an unavailable nvidia-smi. Telemetry must never abort a generation task.
    monkeypatch.setattr(performance_monitor,'resources',lambda *args:{})
    monkeypatch.setattr(performance_monitor,'gpu_snapshot',lambda *args:(_ for _ in ()).throw(FileNotFoundError('no CUDA')))
    state=dict(log=str(tmp_path/'worker.log'),gpu_indices=[0],monitor_interval=2)
    module.execute(state,'tiny_generation',[sys.executable,'-c','import time;time.sleep(.15)'],tmp_path/'dataset')
    report=json.loads(Path(state['performance_summaries'][0]).read_text())
    assert report['gpu_indices_without_samples']==[0] and report['samples']>=1
    assert state['child_pid'] is None and state['active_dataset'] is None
    with pytest.raises(subprocess.CalledProcessError):
        module.execute(state,'expected_failure',[sys.executable,'-c','raise SystemExit(7)'])


def test_benchmark_shell_passes_worker_controls_to_real_cli(tmp_path):
    project=tmp_path/'project';scripts=project/'RIND3D_Dataset100K/scripts';scripts.mkdir(parents=True)
    (scripts/'run_node.py').write_text('import json,sys\nfrom pathlib import Path\nPath("received.json").write_text(json.dumps(sys.argv[1:]))\nraise SystemExit(17)\n')
    bins=tmp_path/'bin';bins.mkdir();(bins/'python').symlink_to(sys.executable)
    env=dict(os.environ,PATH=str(bins)+os.pathsep+os.environ['PATH'])
    script=TOOLS.parent/'scripts/benchmark_rind3d_256.sh'
    result=subprocess.run(['bash',str(script),'--project',str(project),'--root',str(tmp_path/'data'),
                           '--gpus','0-7','--phys-per-gpu','2','--label-gpu-per-gpu','4','--label-cpu','8',
                           '--reserve-cpus','4','--rss-gb','6','--progress-s','10'],env=env,capture_output=True,text=True)
    assert result.returncode==17,result.stdout+result.stderr
    args=json.loads((project/'received.json').read_text())
    for name,value in [('gpus','0-7'),('phys-per-gpu','2'),('label-gpu-per-gpu','4'),('label-cpu','8'),('rss-gb','6'),('reserve-cpus','4')]:
        assert args[args.index('--'+name)+1]==value
    assert not (tmp_path/'data/TIMING_SUMMARY.json').exists()  # a failed generation never reports success
