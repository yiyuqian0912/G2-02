#!/usr/bin/env python3
"""Run the 256-scene canary in foreground; explicitly launch full generation afterwards."""
import argparse
import datetime
import fcntl
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parent
DEFAULT_WORK_ROOT='/home/qq/yiyu'
RUNS=ROOT/'pipeline_runs'
LATEST=RUNS/'latest.json'
CHILD=None
STOPPING=False
ACTIVE_ROOT=None


def stamp():return datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')
def log(message):print('[{}] {}'.format(stamp(),message),flush=True)


def write_state(state):
    temporary=LATEST.with_suffix('.tmp');temporary.write_text(json.dumps(state,indent=2,default=str)+'\n');temporary.replace(LATEST)


def live(state):
    pid=state.get('pid')
    if not pid:return False
    try:
        os.kill(pid,0)
        cmd=Path('/proc/{}/cmdline'.format(pid))
        return not cmd.exists() or Path(__file__).name.encode() in cmd.read_bytes()
    except (OSError,ProcessLookupError):return False


def gpu_list(value):
    if value=='all':
        text=subprocess.check_output(['nvidia-smi','--query-gpu=index','--format=csv,noheader'],text=True)
        result=[int(line.strip()) for line in text.splitlines() if line.strip()]
    else:
        result=[]
        for part in value.split(','):
            if '-' in part:
                first,last=map(int,part.split('-'));result.extend(range(first,last+1))
            else:result.append(int(part))
    result=list(dict.fromkeys(result))
    if not result or min(result)<0:raise ValueError('No valid GPUs selected')
    return result


def stop_signal(*_):
    global STOPPING
    STOPPING=True
    log('Stop requested; no subsequent stage will start')
    if ACTIVE_ROOT is not None:
        ACTIVE_ROOT.mkdir(parents=True,exist_ok=True);(ACTIVE_ROOT/'STOP').touch()
    elif CHILD is not None and CHILD.poll() is None:
        os.killpg(CHILD.pid,signal.SIGTERM)


def show_smoke_failures(command):
    """The upstream smoke runner saves details in JSON instead of its console output."""
    try:
        report=Path(command[command.index('--work')+1])/'smoke_report.json'
        data=json.loads(report.read_text())
        log('Smoke failure details: '+str(report))
        for name,result in data.items():
            if isinstance(result,dict) and result.get('ok') is False:
                print(json.dumps(dict(step=name,result=result),indent=2),flush=True)
    except (ValueError,IndexError,OSError) as exc:
        log('Smoke failure report unavailable: '+str(exc))


def execute(state, stage, command, dataset=None):
    global CHILD,ACTIVE_ROOT
    if STOPPING:raise InterruptedError('Pipeline stopped')
    command=list(map(str,command))
    ACTIVE_ROOT=dataset
    state.update(stage=stage,stage_started_unix=time.time(),command=command);write_state(state)
    log('STAGE {} | {}'.format(stage,shlex.join(map(str,command))))
    CHILD=subprocess.Popen(list(map(str,command)),cwd=str(ROOT),start_new_session=True)
    state.update(child_pid=CHILD.pid,active_dataset=str(dataset) if dataset else None);write_state(state)
    monitor=None
    if dataset is not None and state.get('monitor_interval',10)>0:
        try:
            from performance_monitor import Monitor
            path=Path(state['log']).with_suffix('.'+stage+'.performance.jsonl')
            monitor=Monitor(CHILD.pid,state.get('gpu_indices',[]),path,dataset,state.get('monitor_interval',10)).start()
            log('Performance samples: '+str(path))
        except Exception as exc:log('Performance monitoring unavailable: '+str(exc))
    try:code=CHILD.wait()
    finally:
        if monitor:
            try:
                monitor.stop();state.setdefault('performance_summaries',[]).append(str(monitor.summary_path))
                log('Performance summary: '+str(monitor.summary_path))
            except Exception as exc:log('Performance summary unavailable: '+str(exc))
        CHILD=None;ACTIVE_ROOT=None
        state.update(child_pid=None,active_dataset=None);write_state(state)
    if STOPPING:raise InterruptedError('Pipeline stopped')
    if code:
        if stage=='gpu_smoke':show_smoke_failures(command)
        raise subprocess.CalledProcessError(code,command)
    log('STAGE {} complete'.format(stage))


def env_command(command):
    return ['bash','-c','source "$1"; shift; exec "$@"','rind3d-env',str(ROOT/'r3d_env.sh'),*map(str,command)]


RUNTIME_DEFAULTS=dict(phys_per_gpu=1,label_gpu_per_gpu=2,label_cpu='auto',rss_gb=3,
                      reserve_cpus=2,progress_s=30,monitor_interval=10)
NUMERICS_ENV=dict(NPY_DISABLE_CPU_FEATURES='X86_V4,AVX512_ICL,AVX512_SPR',OPENBLAS_CORETYPE='Haswell')
VALIDATED_CORE='2d8ae222ba28ce378e1d4e0cbd94db9232a2f49618582b09d1c765822f97f24c'
SMOKE_STEPS=('1_environment','2_engine_regression','3_label_fixtures','4_physical_fixtures',
             '4b_physical_fixtures_v2','4c_fastlabel_fixtures_v2','4d_physical_fixtures_v3',
             '4e_fastlabel_fixtures_v3','4f_gate_a_smoke_v3','5_node_run_and_validation','6_journal_recovery')


def load_verified_smoke(path):
    """Reuse a local strict PASS, with its exact numeric profile and on-disk original report."""
    path=Path(path).expanduser().resolve();data=json.loads(path.read_text())
    best=data.get('best_precheck') or {};report=data.get('strict_smoke') or {}
    if (best.get('overrides')!=NUMERICS_ENV or not best.get('precheck_exact') or
            data.get('strict_smoke_exit_code')!=0 or report.get('ok') is not True or
            not all(report.get(name,{}).get('ok') is True for name in SMOKE_STEPS)):
        raise RuntimeError('Verified smoke must contain the validated numeric profile and every original smoke step PASS')
    original=Path(data['strict_smoke_work'])/'smoke_report.json'
    if json.loads(original.read_text())!=report:raise RuntimeError('Stored strict smoke report differs from the validation record')
    return data,original


def reuse_verified_environment(state, profiles):
    data,original=load_verified_smoke(profiles)
    # No unchecked --skip-smoke flag: verify this release and the actual installed runtime.
    execute(state,'reuse_package_verify',[sys.executable,ROOT/'verify_package.py'])
    interpreter=subprocess.check_output(env_command(['python','-c','import sys;print(sys.executable)']),cwd=str(ROOT),text=True).strip()
    probe='''import importlib.metadata as m,json,os,sys
from pathlib import Path
import rind._exact2d,rind._exact3d,rind3d._native,rind3d._convex,rind3d._research
from rind3d_100k.coordinator import code_provenance
print(json.dumps(dict(python=list(sys.version_info[:3]),prefix=sys.prefix,
 numpy=m.version('numpy'),numba=m.version('numba'),cupy=m.version('cupy-cuda12x'),
 nvrtc=os.environ.get('RIND_NVRTC_LIBRARY'),
 numerics={k:os.environ.get(k) for k in ['NPY_DISABLE_CPU_FEATURES','OPENBLAS_CORETYPE']},core=code_provenance())))
'''
    current=json.loads(subprocess.check_output(env_command([interpreter,'-c',probe]),cwd=str(ROOT),text=True))
    expected=data['strict_smoke']['1_environment']['detail']
    if (any(current.get(k)!=expected.get(k) for k in ['numpy','numba','cupy','nvrtc']) or
            current['numerics']!=NUMERICS_ENV or current['core']['digest']!=VALIDATED_CORE or
            current['core']['files']!=92 or current['python'][:2]!=[3,12] or
            Path(current['prefix']).resolve()!=ROOT/'.runtime_reuse'):
        raise RuntimeError('Installed source/runtime differs from the validated H20 profile; run a fresh full smoke')
    state['reused_smoke']=dict(profiles=str(Path(profiles).resolve()),original=str(original),runtime=current);write_state(state)
    log('Reusing all 11 original smoke PASS results: '+str(original))
    return interpreter


def runtime_arguments(args, include_monitor=False):
    """One set of controls for fresh canary, resume and full generation."""
    return [item for name,default in RUNTIME_DEFAULTS.items()
            if include_monitor or name!='monitor_interval'
            for item in ('--'+name.replace('_','-'),str(getattr(args,name,default)))]


def worker(args):
    global STOPPING
    signal.signal(signal.SIGHUP,signal.SIG_IGN)
    signal.signal(signal.SIGTERM,stop_signal)
    signal.signal(signal.SIGINT,stop_signal)
    lock=(RUNS/'worker.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    state=json.loads(LATEST.read_text());state.update(pid=os.getpid(),status='running',started_unix=time.time())
    write_state(state)
    code=0
    try:
        os.environ.update(NUMERICS_ENV)
        state['numerics']=dict(NUMERICS_ENV);write_state(state)
        phase=getattr(args,'phase','canary')
        if phase not in ['canary','full']:raise ValueError('phase must be canary or full')
        state['phase']=phase;write_state(state)
        gpus=gpu_list(args.gpus);workers=min(len(gpus),8)
        state.update(gpu_indices=gpus,monitor_interval=getattr(args,'monitor_interval',10),
                     runtime={key:getattr(args,key,value) for key,value in RUNTIME_DEFAULTS.items()});write_state(state)
        work=Path(getattr(args,'work_root',DEFAULT_WORK_ROOT)).expanduser().resolve()
        os.environ['R3D_WORK_ROOT']=str(work)
        canary=Path(args.canary_root).expanduser().resolve();full=Path(args.full_root).expanduser().resolve()
        state.update(work_root=str(work),code_root=str(ROOT),smoke_root=str(work/'rind3d_smoke_v3'),
                     export_path=str(work/'rind3d_256_view.tar.gz'));write_state(state)
        if canary==full:raise ValueError('Canary/full roots must be different')
        for root in ([canary] if phase=='canary' else [canary,full]):
            if (root/'STOP').exists():raise RuntimeError('STOP marker exists: {}; remove it explicitly to resume'.format(root/'STOP'))
        log('PHASE={} | {}'.format(phase,'setup -> smoke -> 256 scenes -> verification -> STOP' if phase=='canary'
                                  else 'verified canary -> setup -> smoke -> reuse 256 -> full 100000 -> verification'))
        log('GPUs={} | code={} | work={} | canary={} | full={}'.format(gpus,ROOT,work,canary,full))
        log('Worker options={} | FastLabel auto CPU budget also creates GPU-assisted label workers'.format(state['runtime']))
        if phase=='full':
            # This gate runs before setup and before any full-root writes. Full never generates a missing canary.
            execute(state,'canary_complete_gate',[sys.executable,ROOT/'pipeline_checks.py','check',canary,'256'])
        log('Validated CPU numeric paths: '+str(NUMERICS_ENV))
        if getattr(args,'verified_smoke',None):
            interpreter=reuse_verified_environment(state,args.verified_smoke)
        else:
            execute(state,'offline_install',['bash',ROOT/'setup.sh'])
            interpreter=subprocess.check_output(env_command(['python','-c','import sys;print(sys.executable)']),cwd=str(ROOT),text=True).strip()
            execute(state,'gpu_smoke',env_command([interpreter,ROOT/'RIND3D_Dataset100K/scripts/smoke_test.py',
                        '--work',str(work/'rind3d_smoke_v3'),'--gpu',str(gpus[0])]))
        common=['--gpus',','.join(map(str,gpus)),*runtime_arguments(args)]
        if phase=='canary':
            if not canary.exists():
                execute(state,'canary_256',env_command(['bash',ROOT/'benchmark_rind3d_256.sh','--root',canary,*common]),canary)
            else:
                log('Canary root exists: resume pending tasks; task means remain available in REPORT.json')
                execute(state,'canary_256_resume',env_command([interpreter,ROOT/'RIND3D_Dataset100K/scripts/run_node.py',
                            '--root',canary,'--slots','0:256',*common]),canary)
                execute(state,'canary_report',env_command([interpreter,ROOT/'RIND3D_Dataset100K/scripts/report.py',canary]))
            execute(state,'canary_verify',env_command([interpreter,ROOT/'pipeline_checks.py','verify',canary,
                        '--workers',str(workers),'--physics-every','8','--deep-every','32']))
            execute(state,'canary_coverage',env_command([interpreter,ROOT/'RIND3D_Dataset100K/scripts/coverage_report.py',canary]))
            execute(state,'canary_complete_gate',[sys.executable,ROOT/'pipeline_checks.py','check',canary,'256'])
            execute(state,'canary_visualization_package',['bash',ROOT/'pack_256_view.sh',canary,work/'rind3d_256_view.tar.gz'])
            log('CANARY DONE: 256 scenes and their informative labels verified. Full generation was NOT started.')
            log('After reviewing results: bash run_all.sh start --phase full --gpus '+args.gpus)
        else:
            execute(state,'seed_full_from_canary',[sys.executable,ROOT/'pipeline_checks.py','seed',canary,full])
            log('FULL target=100000 scenes, including the 256 seeded scenes; completed tasks are reused')
            execute(state,'full_100000',env_command([interpreter,ROOT/'RIND3D_Dataset100K/scripts/run_node.py',
                        '--root',full,'--slots','0:100000',*common]),full)
            execute(state,'full_verify',env_command([interpreter,ROOT/'pipeline_checks.py','verify',full,
                        '--workers',str(workers),'--physics-every','1024','--deep-every','4096']))
            execute(state,'full_coverage',env_command([interpreter,ROOT/'RIND3D_Dataset100K/scripts/coverage_report.py',full]))
            execute(state,'full_complete_gate',[sys.executable,ROOT/'pipeline_checks.py','check',full,'100000'])
            log('FULL DONE: 100000 scenes and their informative teacher labels generated and verified')
        state.update(status='complete',stage='complete')
    except InterruptedError as exc:
        code=130;state.update(status='stopped',error=str(exc));log(str(exc))
    except BaseException as exc:
        code=1;state.update(status='failed',error=str(exc));traceback.print_exc()
    finally:
        state.update(exit_code=code,finished_unix=time.time());write_state(state)
        Path(state['log']).with_suffix('.exit_code').write_text(str(code)+'\n')
        log('Pipeline finished | status={} | exit_code={}'.format(state['status'],code))
        lock.close()
    return code


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['canary','start','status','logs','attach','stop','profile','performance','_worker'])
    parser.add_argument('--phase',choices=['canary','full'],default='canary',help='Default canary stops at 256; full must be requested explicitly')
    parser.add_argument('--gpus',default='0-7')
    parser.add_argument('--session',default='rind3d_100k')
    parser.add_argument('--work-root',default=os.environ.get('R3D_WORK_ROOT') or DEFAULT_WORK_ROOT,
                        help='Parent for smoke/data/export; default: /home/qq/yiyu')
    parser.add_argument('--canary-root',help='Default: WORK_ROOT/rind3d_v3_benchmark_256')
    parser.add_argument('--full-root',help='Default: WORK_ROOT/rind3d_100k_v3')
    parser.add_argument('--verified-smoke',help='Optional numerics_profiles.json: reuse only a matching original strict PASS and installed runtime')
    parser.add_argument('--phys-per-gpu',type=int,default=RUNTIME_DEFAULTS['phys_per_gpu'])
    parser.add_argument('--label-gpu-per-gpu',type=int,default=RUNTIME_DEFAULTS['label_gpu_per_gpu'])
    parser.add_argument('--label-cpu',default='auto',help='FastLabel: additional GPU-assisted workers from CPU budget, not CPU-only labels')
    parser.add_argument('--rss-gb',type=float,default=RUNTIME_DEFAULTS['rss_gb'],help='Per-worker HOST RAM limit, not GPU VRAM')
    parser.add_argument('--reserve-cpus',type=int,default=RUNTIME_DEFAULTS['reserve_cpus'])
    parser.add_argument('--progress-s',type=float,default=RUNTIME_DEFAULTS['progress_s'])
    parser.add_argument('--monitor-interval',type=float,default=RUNTIME_DEFAULTS['monitor_interval'],help='Telemetry seconds; >=2 or 0 to disable')
    parser.add_argument('--seconds',type=float,default=300,help='profile duration; does not stop or restart generation')
    args=parser.parse_args()
    if args.action=='canary':args.phase='canary'
    args.work_root=str(Path(args.work_root).expanduser().resolve())
    args.canary_root=str(Path(args.canary_root or Path(args.work_root)/'rind3d_v3_benchmark_256').expanduser().resolve())
    args.full_root=str(Path(args.full_root or Path(args.work_root)/'rind3d_100k_v3').expanduser().resolve())
    if args.action in ['start','canary']:
        try:ROOT.relative_to(args.work_root)
        except ValueError:
            parser.error('Run the deployed code inside {} (current code: {}). Apply RIND3D_Path_Update.py to relocate the package safely.'.format(args.work_root,ROOT))
    RUNS.mkdir(parents=True,exist_ok=True)
    if (args.phys_per_gpu<1 or args.label_gpu_per_gpu<1 or args.rss_gb<=0 or args.reserve_cpus<0
            or args.progress_s<=0 or args.seconds<=0 or (args.monitor_interval!=0 and args.monitor_interval<2)):
        parser.error('Worker counts/RSS/time must be positive, reserve-cpus >=0, monitor interval >=2 or 0')
    if args.label_cpu!='auto' and (not args.label_cpu.isdigit()):parser.error('label-cpu must be auto or a nonnegative integer')
    if args.action=='_worker':return worker(args)
    old=json.loads(LATEST.read_text()) if LATEST.exists() else {}
    if args.action in ['start','canary']:
        if old.get('status') in ['running','starting'] and (live(old) or time.time()-old.get('created_unix',0)<30):
            raise SystemExit('A pipeline is already active. Run: bash run_all.sh status')
        import shutil
        backend='foreground' if args.action=='canary' else ('tmux' if shutil.which('tmux') else 'detached')
        if backend=='tmux' and subprocess.run(['tmux','has-session','-t',args.session],capture_output=True).returncode==0:
            raise SystemExit('tmux session already exists: '+args.session)
        runid=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+str(os.getpid())
        logfile=RUNS/(runid+'.log')
        state=dict(status='starting',created_unix=time.time(),backend=backend,session=args.session,log=str(logfile),
                   canary_root=args.canary_root,full_root=args.full_root,gpus=args.gpus,
                   monitor_interval=args.monitor_interval,work_root=args.work_root,code_root=str(ROOT),phase=args.phase)
        write_state(state)
        command=[sys.executable,str(Path(__file__).resolve()),'_worker','--gpus',args.gpus,
                 '--session',args.session,'--phase',args.phase,'--work-root',args.work_root,
                 '--canary-root',args.canary_root,'--full-root',args.full_root,*runtime_arguments(args,True)]
        if args.verified_smoke:command+=['--verified-smoke',str(Path(args.verified_smoke).expanduser().resolve())]
        if backend=='foreground':
            with logfile.open('a') as output:
                process=subprocess.Popen(command,cwd=str(ROOT),stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,
                                         stderr=subprocess.STDOUT,text=True,bufsize=1,start_new_session=True)
                print('FOREGROUND CANARY | 256 scenes only | Log: '+str(logfile),flush=True)
                while True:
                    try:
                        line=process.stdout.readline()
                        if not line:break
                        print(line,end='',flush=True);output.write(line);output.flush()
                    except KeyboardInterrupt:
                        if process.poll() is None:process.send_signal(signal.SIGINT)
                        print('\nStop requested; waiting for active stage to finish safely.',flush=True)
                return process.wait()
        if backend=='tmux':
            # Mirror progress to the tmux pane as well as the persistent log.
            line='exec bash -c '+shlex.quote('set -o pipefail; '+shlex.join(command)+' 2>&1 | tee -a '+shlex.quote(str(logfile)))
            subprocess.run(['tmux','new-session','-d','-s',args.session,'-c',str(ROOT),line],check=True)
        else:
            with logfile.open('ab') as output:
                subprocess.Popen(command,cwd=str(ROOT),stdin=subprocess.DEVNULL,stdout=output,stderr=subprocess.STDOUT,start_new_session=True)
        print('STARTED | backend={} | session={}\nLog: {}\nStatus: bash run_all.sh status'.format(backend,args.session,logfile))
        return 0
    if not old:raise SystemExit('No pipeline has been started')
    if args.action=='performance':
        paths=old.get('performance_summaries',[])
        if old.get('active_dataset'):
            current=Path(old['log']).with_suffix('.'+old['stage']+'.performance.summary.json')
            if current.exists():paths=[*paths,str(current)]
        if not paths:raise SystemExit('No saved performance summary yet. A running older pipeline can use: bash run_all.sh profile --seconds 300')
        for path in dict.fromkeys(paths):
            report=json.loads(Path(path).read_text());print('\n'+path)
            print('GPU | mean busy % | P95 busy % | peak total / our VRAM MiB')
            for gpu,row in sorted(report['gpus'].items(),key=lambda pair:int(pair[0])):
                print('{} | {} | {} | {} / {}'.format(gpu,row['mean_util_pct'],row['p95_util_pct'],row['peak_total_used_mib'],row['peak_our_compute_mib']))
            print('Our CPU cores mean={} | RSS sum peak={} GiB | machine iowait mean={}%'.format(
                report['mean_our_cpu_cores'],report['peak_our_rss_sum_gib'],report['mean_host_iowait_pct']))
            progress=report.get('last_progress') or {}
            print('Run labels/s={} | scenes/hour={} | failed labels={} | busy phys/label={}/{}'.format(
                progress.get('labels_per_s'),progress.get('scenes_per_hour'),progress.get('label_failures_this_run'),
                progress.get('busy_phys'),progress.get('busy_label')))
            print('Whole-GPU utilization includes other jobs. Peak GPU FLOPS and 8-GPU scaling efficiency are unmeasured.')
        return 0
    if args.action=='profile':
        if old.get('status') not in ['running','starting'] or not live(old):raise SystemExit('No running pipeline to profile')
        from performance_monitor import profile_latest
        profile_latest(LATEST,args.seconds,args.monitor_interval or 10)
        return 0
    if args.action=='status':
        state=old.copy();state['worker_alive']=live(old)
        print(json.dumps(state,indent=2));path=Path(old['log'])
        if path.exists():
            with path.open('rb') as stream:
                stream.seek(0,2);stream.seek(max(0,stream.tell()-131072));tail=stream.read().decode(errors='replace')
            print('\n--- last 20 log lines ---\n'+'\n'.join(tail.splitlines()[-20:]))
    elif args.action=='logs':os.execvp('tail',['tail','-n','80','-f',old['log']])
    elif args.action=='attach':
        if old['backend']!='tmux':raise SystemExit('Fallback backend has no tmux session; use: bash run_all.sh logs')
        os.execvp('tmux',['tmux','attach-session','-t',old['session']])
    elif args.action=='stop':
        if live(old):os.kill(old['pid'],signal.SIGTERM);print('Stop requested; next stages will not run')
        else:print('Not running')
    return 0


if __name__=='__main__':sys.exit(main())
