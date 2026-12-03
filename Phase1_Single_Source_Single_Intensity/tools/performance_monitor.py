#!/usr/bin/env python3
"""Read-only Linux/CUDA stage telemetry; no additional Python packages required."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import subprocess
import threading
import time


def tail_record(path, predicate=lambda row: True):
    """Bounded read, including an incomplete final JSONL record during live writes."""
    try:
        with Path(path).open('rb') as stream:
            stream.seek(0, 2)
            stream.seek(max(0, stream.tell()-131072))
            lines=stream.read().splitlines()
        for line in reversed(lines):
            try:
                row=json.loads(line)
                if predicate(row):return row
            except (ValueError, UnicodeError):pass
    except OSError:pass
    return None


def number(value):
    try:
        result=float(value)
        return result if math.isfinite(result) else None
    except (ValueError, TypeError):return None


def smi_rows(query, kind='gpu'):
    output=subprocess.check_output(['nvidia-smi','--query-'+kind+'='+query,
                                   '--format=csv,noheader,nounits'],text=True,timeout=3,stderr=subprocess.PIPE)
    return list(csv.reader(output.splitlines(),skipinitialspace=True))


def gpu_snapshot(gpus, pids):
    fields='index,uuid,name,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,power.limit'
    rows=smi_rows(fields)
    own={}
    error=None
    try:
        for pid, uuid, used in smi_rows('pid,gpu_uuid,used_gpu_memory','compute-apps'):
            if int(pid) in pids and number(used) is not None:
                own[uuid]=own.get(uuid,0)+float(used)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:error=str(exc)
    result=[]
    for row in rows:
        if len(row)!=9 or int(row[0]) not in gpus:continue
        index,uuid,name,*values=row
        record=dict(index=int(index),uuid=uuid,name=name)
        record.update(zip(['util_gpu_pct','util_memory_pct','used_mib','total_mib','power_w','power_limit_w'],map(number,values)))
        record['our_compute_memory_mib']=own.get(uuid) if error else own.get(uuid,0)
        result.append(record)
    return result,error


def process_tree(pid, proc=Path('/proc')):
    todo=[pid]; result={}
    while todo:
        current=todo.pop()
        if current in result:continue
        try:
            base=proc/str(current)
            fields=(base/'stat').read_text().rsplit(')',1)[1].split()
            # fields start at the state (kernel field 3); PID start time prevents reuse errors.
            if fields[0]=='Z':continue
            record=dict(ticks=int(fields[11])+int(fields[12]),start=int(fields[19]),
                        rss=int(fields[21])*os.sysconf('SC_PAGE_SIZE'))
            try:
                io=dict(line.split(':',1) for line in (base/'io').read_text().splitlines())
                record.update(read_bytes=int(io.get('read_bytes',0)),write_bytes=int(io.get('write_bytes',0)))
            except (OSError, ValueError):pass
            result[current]=record
            for task in (base/'task').iterdir():
                try:todo.extend(map(int,(task/'children').read_text().split()))
                except OSError:pass
        except (OSError, ValueError, IndexError):continue
    return result


def process_delta(previous, current, dt):
    ticks=0;reads=0;writes=0
    for pid,row in current.items():
        old=previous.get(pid)
        if old is None or old['start']!=row['start']:continue
        ticks+=max(0,row['ticks']-old['ticks'])
        reads+=max(0,row.get('read_bytes',0)-old.get('read_bytes',0))
        writes+=max(0,row.get('write_bytes',0)-old.get('write_bytes',0))
    return dict(cpu_cores=ticks/os.sysconf('SC_CLK_TCK')/dt,
                disk_read_mib_s=reads/(2**20*dt),disk_write_mib_s=writes/(2**20*dt))


def host_snapshot():
    result={}
    try:
        mem=dict(line.split(':',1) for line in Path('/proc/meminfo').read_text().splitlines())
        result['available_gib']=int(mem['MemAvailable'].split()[0])/2**20
        fields=list(map(int,Path('/proc/stat').read_text().splitlines()[0].split()[1:]))
        result['cpu_total_ticks']=sum(fields[:8]);result['iowait_ticks']=fields[4]
    except (OSError, ValueError, KeyError):pass
    return result


def resources(dataset=None):
    result=dict(logical_cpus=os.cpu_count())
    try:result['affinity_cpus']=len(os.sched_getaffinity(0))
    except AttributeError:pass
    for name in ['cpu.max','memory.max','memory.current']:
        try:result['cgroup_'+name.replace('.','_')]=Path('/sys/fs/cgroup',name).read_text().strip()
        except OSError:pass
    if dataset:
        target=Path(dataset)
        while not target.exists() and target!=target.parent:target=target.parent
        try:
            fs=os.statvfs(str(target))
            result['disk_free_gib']=fs.f_bavail*fs.f_frsize/2**30
            result['filesystem']=subprocess.check_output(['findmnt','-T',str(target),'-n','-o','FSTYPE,SOURCE,TARGET'],text=True,timeout=3).strip()
        except (OSError,subprocess.SubprocessError):pass
    return result


class Monitor:
    def __init__(self, pid, gpus, path, dataset=None, interval=10):
        self.pid=pid;self.gpus=set(gpus);self.path=Path(path);self.dataset=Path(dataset) if dataset else None
        self.interval=interval;self.stop_event=threading.Event();self.thread=None
        self.started=time.time();self.count=0;self.errors=[];self.gpu_stats={};self.cpu_sum=0;self.cpu_n=0
        self.rss_peak=0;self.host_iowait_sum=0;self.host_iowait_n=0;self.last_progress=None
        self.sampling_wall_s=0
        self.previous={};self.previous_host={};self.previous_time=None
        self.summary_path=self.path.with_suffix('.summary.json')

    def sample(self):
        now=time.monotonic();current=process_tree(self.pid);host=host_snapshot()
        record=dict(time_unix=time.time(),elapsed_s=time.time()-self.started,processes=len(current),
                    our_rss_sum_gib=sum(row['rss'] for row in current.values())/2**30,host=host)
        if self.previous_time is not None:
            record.update(process_delta(self.previous,current,max(now-self.previous_time,1e-6)))
            self.cpu_sum+=record['cpu_cores'];self.cpu_n+=1
            total=host.get('cpu_total_ticks',0)-self.previous_host.get('cpu_total_ticks',0)
            if total>0:
                record['host_iowait_pct']=100*max(0,host['iowait_ticks']-self.previous_host.get('iowait_ticks',0))/total
                self.host_iowait_sum+=record['host_iowait_pct'];self.host_iowait_n+=1
        self.previous=current;self.previous_host=host;self.previous_time=now
        try:
            record['gpus'],record['gpu_process_query_error']=gpu_snapshot(self.gpus,set(current))
        except (OSError,ValueError,subprocess.SubprocessError) as exc:
            record['gpus']=[];record['gpu_error']=str(exc)
            if len(self.errors)<20:self.errors.append('GPU query: '+str(exc))
        if self.dataset:
            row=tail_record(self.dataset/'logs/progress.jsonl',lambda r:r.get('event') in ['progress','final'])
            if row:
                record['progress']=row;self.last_progress=row
        self.rss_peak=max(self.rss_peak,record['our_rss_sum_gib'])
        self.count+=1
        for gpu in record['gpus']:
            stats=self.gpu_stats.setdefault(gpu['index'],dict(n=0,total=0,histogram=[0]*101,peak_mib=0,own_peak_mib=0,own_n=0))
            value=gpu['util_gpu_pct']
            if value is not None:
                stats['n']+=1;stats['total']+=value;stats['histogram'][min(100,max(0,round(value)))]+=1
            stats['peak_mib']=max(stats['peak_mib'],gpu['used_mib'] or 0)
            if gpu['our_compute_memory_mib'] is not None:
                stats['own_n']+=1;stats['own_peak_mib']=max(stats['own_peak_mib'],gpu['our_compute_memory_mib'])
        return record

    def summary(self):
        gpus={}
        for index,stats in self.gpu_stats.items():
            target=math.ceil(.95*stats['n']);seen=0;p95=None
            for value,n in enumerate(stats['histogram']):
                seen+=n
                if target and seen>=target:p95=value;break
            gpus[index]=dict(samples=stats['n'],mean_util_pct=stats['total']/stats['n'] if stats['n'] else None,
                             p95_util_pct=p95,peak_total_used_mib=stats['peak_mib'],
                             peak_our_compute_mib=stats['own_peak_mib'] if stats['own_n'] else None)
        return dict(pid=self.pid,selected_gpus=sorted(self.gpus),dataset=str(self.dataset) if self.dataset else None,
                    samples=self.count,elapsed_s=time.time()-self.started,gpus=gpus,
                    gpu_indices_without_samples=sorted(g for g in self.gpus if not self.gpu_stats.get(g,{}).get('n')),
                    total_monitor_sampling_wall_s=self.sampling_wall_s,
                    mean_our_cpu_cores=self.cpu_sum/self.cpu_n if self.cpu_n else None,
                    peak_our_rss_sum_gib=self.rss_peak,
                    mean_host_iowait_pct=self.host_iowait_sum/self.host_iowait_n if self.host_iowait_n else None,
                    last_progress=self.last_progress,errors=self.errors,
                    limitations=['GPU utilization and total VRAM include other users; our GPU memory is PID-filtered.',
                                 'Process CPU/I/O rates exclude newly observed and vanished processes: lower-bound samples.',
                                 'RSS sums count shared pages more than once; host iowait is machine-wide.',
                                 'Sampled utilization is kernel busy time, not fraction of H20 peak FLOPS.',
                                 'No measured 1-GPU control: 8-GPU speedup and efficiency are not established.'])

    def _run(self):
        self.path.parent.mkdir(parents=True,exist_ok=True)
        with self.path.open('a') as stream:
            stream.write(json.dumps(dict(event='monitor_start',resources=resources(self.dataset),pid=self.pid))+'\n')
            while True:
                try:
                    started=time.monotonic();record=self.sample()
                    record['monitor_sampling_wall_s']=time.monotonic()-started;self.sampling_wall_s+=record['monitor_sampling_wall_s']
                    stream.write(json.dumps(record)+'\n');stream.flush()
                    temporary=self.summary_path.with_suffix('.tmp')
                    temporary.write_text(json.dumps(self.summary(),indent=2)+'\n');temporary.replace(self.summary_path)
                except Exception as exc:
                    if len(self.errors)<20:self.errors.append(repr(exc))
                if self.stop_event.wait(self.interval):break

    def start(self):
        self.thread=threading.Thread(target=self._run,name='rind3d-telemetry',daemon=True);self.thread.start()
        return self

    def stop(self):
        self.stop_event.set()
        if self.thread:self.thread.join(timeout=8)
        # Avoid racing a slow nvidia-smi sampler; its last completed summary remains valid.
        if self.thread and self.thread.is_alive():return
        if self.dataset:
            self.last_progress=tail_record(self.dataset/'logs/progress.jsonl',lambda r:r.get('event') in ['progress','final']) or self.last_progress
        self.summary_path.write_text(json.dumps(self.summary(),indent=2)+'\n')


def profile_latest(latest, seconds=300, interval=10):
    state=json.loads(Path(latest).read_text());pid=state.get('child_pid') or state.get('pid')
    if not pid:raise RuntimeError('No active generation PID in pipeline state')
    os.kill(pid,0)
    gpus=state.get('gpu_indices')
    if not gpus:
        # Old pipeline stores only the original expression.
        gpus=[]
        for part in state.get('gpus','0-7').split(','):
            if part=='all':gpus=[int(row[0]) for row in smi_rows('index')];break
            bounds=part.split('-');gpus.extend(range(int(bounds[0]),int(bounds[-1])+1))
    stage=state.get('stage','unknown')
    dataset=state.get('active_dataset')
    if not dataset:dataset=state.get('canary_root') if stage.startswith('canary') else state.get('full_root')
    path=Path(latest).parent/('profile_'+time.strftime('%Y%m%dT%H%M%SZ',time.gmtime())+'_'+str(os.getpid())+'.jsonl')
    monitor=Monitor(pid,gpus,path,dataset,interval).start()
    print('Profiling PID {} for {} s -> {}'.format(pid,seconds,path),flush=True)
    try:
        deadline=time.monotonic()+seconds
        while time.monotonic()<deadline:time.sleep(min(1,max(0,deadline-time.monotonic())))
    except KeyboardInterrupt:pass
    finally:monitor.stop()
    print(json.dumps(monitor.summary(),indent=2),flush=True)
    print('Saved: '+str(monitor.summary_path),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--latest',type=Path,default=Path(__file__).resolve().parent/'pipeline_runs/latest.json')
    parser.add_argument('--seconds',type=float,default=300);parser.add_argument('--interval',type=float,default=10)
    args=parser.parse_args()
    if args.seconds<=0 or args.interval<2:parser.error('seconds must be positive; interval must be >=2')
    profile_latest(args.latest,args.seconds,args.interval)
