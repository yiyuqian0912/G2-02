"""Resumable full evaluation with independent GPU workers and a durable queue.

No distributed groups, synchronized epochs or end-of-rank gathers. Original
checkpoint/protocol are immutable; interrupted batches are leased/retried.
"""
import argparse
import copy
import gc
import hashlib
import io
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import threading
import time

from .evaluation_queue import EvaluationQueue
from .prepare import sha,write_json
from .runtime import RunLock
from rind_phase1.data import PROJECT_ROOT


def select_devices(requested,min_free_gib):
    """Respect the scheduler's inherited visible set, including UUID masks."""
    sys.path.insert(0,str(PROJECT_ROOT.parent/'Phase2_Multi_Source/research/implicit_slots'))
    from gpu_runtime import select_gpus,read_gpus
    visible=os.environ.get('CUDA_VISIBLE_DEVICES')
    if visible is None:
        return select_gpus(count='auto' if ',' in requested else requested,ids=requested if ',' in requested else None,
            policy='adaptive',min_free_mib=min_free_gib*1024,max_utilization=100)
    allowed={v.strip() for v in visible.split(',') if v.strip()}
    rows=read_gpus();pool=[i for i,r in rows.items() if i in allowed or r['uuid'] in allowed]
    if ',' in requested:
        ids=requested.split(',')
        if not set(ids)<=set(pool):raise ValueError('Requested GPU outside CUDA_VISIBLE_DEVICES')
    else:
        if requested!='auto' and (not requested.isdigit() or int(requested)<1):raise ValueError('Invalid GPU count')
        pool=[i for i in pool if rows[i]['free_mib']>=min_free_gib*1024]
        ids=pool if requested=='auto' else pool[:int(requested)]
    if not ids:raise RuntimeError('No eligible GPU inside CUDA_VISIBLE_DEVICES')
    return select_gpus(ids=','.join(ids),policy='adaptive',min_free_mib=min_free_gib*1024,max_utilization=100)


def load_models(plan,device):
    import torch
    from .frontier import make_policy
    from .locator import FrozenLocator
    from rind_phase1.data import Phase1Dataset
    c=plan['config'];protocol=plan['protocol'];run=Path(plan['run'])
    torch.set_num_threads(c.get('threads',4));torch.manual_seed(c['seed'])
    if device.startswith('cuda'):
        torch.cuda.set_device(device);torch.backends.cuda.matmul.allow_tf32=True
    dataset=Phase1Dataset(protocol['data_root'])
    if sha(dataset.root/'manifest.json')!=protocol['data_manifest_sha256']:raise ValueError('Raw dataset changed')
    locator=FrozenLocator(dataset,run/'phase1_frozen.pt',device,tile=c['tile_size'],spacing=c['spacing'],
                          chunk=c['candidate_chunk'],batch_size=c['locator_batch_size'],cache_size=c['tile_cache_size'])
    saved=torch.load(plan['checkpoint']['snapshot'],map_location='cpu',weights_only=True)
    if sha(plan['checkpoint']['snapshot'])!=plan['checkpoint']['sha256']:raise ValueError('Policy changed')
    policy=make_policy(c).to(device);policy.load_state_dict(saved['policy']);policy.eval()
    if sha(run/'initial.pt')!=plan['initial_sha256']:raise ValueError('Initial policy baseline changed')
    initial=make_policy(c).to(device)
    initial.load_state_dict(torch.load(run/'initial.pt',map_location='cpu',weights_only=True)['policy']);initial.eval()
    return policy,initial,locator


def worker(plan_path,device):
    plan=json.loads(Path(plan_path).read_text());output=Path(plan_path).parent
    queue=EvaluationQueue(output/'episodes.sqlite');owner=f'{socket.gethostname()}:{os.getpid()}'
    stopping=threading.Event()
    def pulse():
        q=EvaluationQueue(output/'episodes.sqlite')
        try:
            while not stopping.wait(15):q.heartbeat(owner)
        finally:q.close()
    heartbeat=threading.Thread(target=pulse,daemon=True);heartbeat.start()
    try:
        policy,initial,locator=load_models(plan,device)
        from .experiment import evaluate_frontier_rows
        while True:
            jobs=queue.claim(owner,plan['batch_size'])
            if not jobs:
                counts=queue.counts()
                if not counts.get('pending',0) and not counts.get('running',0):break
                time.sleep(2);continue
            # Exact existing simulator, policy, budgets and inference; only
            # scheduling and durable result transport differ.
            for split in ('validation','test'):
                selected=[j for j in jobs if j[1]==split]
                if not selected:continue
                rows=evaluate_frontier_rows(policy,plan['protocol'],plan['config'],locator,0,1,
                    split=split,baselines=split=='test',initial=initial,full_validation=True,
                    jobs_override=[(s,b,k) for _,_,s,b,k in selected])
                lookup={(r['scene_id'],r['budget'],r['policy']):r for r in rows}
                if len(lookup)!=len(selected):raise ValueError('Batch result coverage mismatch')
                completed=[]
                for job_id,_,scene,budget,kind in selected:
                    row=lookup[(scene,budget,kind)]
                    # Large histories are regenerated only for fixed example
                    # traces. Metrics never depend on these storage fields.
                    for name in ('curve','acquired_tiles','retained_tiles'):row.pop(name,None)
                    completed.append((job_id,row))
                queue.finish_many(owner,completed)
            print(f'worker={owner} completed batch={len(jobs)} counts={queue.counts()}',flush=True)
    finally:
        stopping.set();heartbeat.join(timeout=20);queue.release(owner);queue.close()


def finalize(plan,output,plots):
    import numpy as np
    from .experiment import summarize,episode,save_trace
    queue=EvaluationQueue(output/'episodes.sqlite');counts=queue.counts()
    if counts.get('pending',0) or counts.get('running',0):raise RuntimeError(f'Incomplete evaluation: {counts}')
    validation=list(queue.rows('validation'));rows=list(queue.rows('test'));queue.close()
    protocol=plan['protocol'];c=plan['config']
    expected={(s,b,'ppo') for s in protocol['scene_splits']['validation'] for b in c['evaluation_budgets']}
    actual={(r['scene_id'],r['budget'],r['policy']) for r in validation}
    if actual!=expected or len(validation)!=len(expected):raise ValueError('Validation coverage mismatch')
    write_json(output/'evaluation/validation_final.json',dict(scenes=len(protocol['scene_splits']['validation']),
        episode_count=len(validation),policy_checkpoint=plan['checkpoint'],selected_using_test=False,
        mean={k:float(np.mean([r[k] for r in validation])) for k in ('score','mass16','mass32','map_distance')},episodes=validation))
    summarize(rows,c,output,protocol,plan['checkpoint'])
    annotate_scope(output,plan)
    print('COMPLETE metrics:',output/'evaluation/metrics.json',flush=True)
    if plots:
        policy,initial,locator=load_models(plan,plan['plot_device'])
        for scene in protocol['scene_splits']['test'][:plots]:
            for budget in plan['plot_budgets']:
                for kind in ('ppo','random','compact','boundary'):
                    seed=int(np.random.SeedSequence([c['seed'],scene,budget,19]).generate_state(1)[0])
                    row=episode(policy if kind=='ppo' else None,kind,scene,budget,protocol,c,locator,seed,trace=True)
                    save_trace(row,protocol,c,locator,output)
        summarize(rows,c,output,protocol,plan['checkpoint'])
        annotate_scope(output,plan)
    print('Viewer:',output/'index.html',flush=True)


def annotate_scope(output,plan):
    path=output/'evaluation/metrics.json';metrics=json.loads(path.read_text())
    metrics['evaluation_scope']=plan['scope']
    metrics['metadata_transport']='independent same-host workers; durable SQLite leases; no process group'
    write_json(path,metrics)
    report=output/'evaluation/report.zh-CN.md'
    report.write_text('评价范围：'+plan['scope']+'。\n\n'+report.read_text())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('evaluate','status','visualize'),nargs='?',default='evaluate')
    parser.add_argument('--run',type=Path,required=False)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--gpus',default='auto')
    parser.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    parser.add_argument('--gpu-min-free-gib',type=int,default=24)
    parser.add_argument('--batch-size',type=int,default=16)
    parser.add_argument('--scene-limit',type=int,help='Smoke only: first N per split, never called full test')
    parser.add_argument('--plots',type=int,default=1)
    parser.add_argument('--plot-budget',type=int,action='append')
    parser.add_argument('--worker-plan',type=Path)
    parser.add_argument('--worker-device',default='cpu')
    args=parser.parse_args()
    if args.worker_plan:return worker(args.worker_plan,args.worker_device)
    if args.run is None:parser.error('--run is required')
    if args.batch_size<1 or args.plots<0 or (args.scene_limit is not None and args.scene_limit<1):parser.error('Invalid size')
    run=args.run.expanduser().resolve()
    output=(args.output or run/('evaluation_recovered' if args.scene_limit is None else f'evaluation_smoke_{args.scene_limit}')).resolve()
    output.mkdir(parents=True,exist_ok=True)
    if args.command=='status':
        q=EvaluationQueue(output/'episodes.sqlite');print(q.counts());q.close();return
    with RunLock(output,'durable-evaluation'):
        if args.command=='visualize':
            plan=json.loads((output/'plan.json').read_text())
            if args.device=='cpu':plan['plot_device']='cpu'
            else:
                physical=select_devices(args.gpus,args.gpu_min_free_gib)
                os.environ['CUDA_VISIBLE_DEVICES']=physical[0];plan['plot_device']='cuda:0'
            return finalize(plan,output,args.plots)
        protocol=json.loads((run/'protocol.json').read_text());c=copy.deepcopy(protocol['config'])
        if c.get('environment') not in ('frontier','connected_view'):raise ValueError('This evaluator requires spatial tile policy')
        for p in ('best.pt','initial.pt','phase1_frozen.pt'):
            if not (run/p).is_file():raise FileNotFoundError(run/p)
        if sha(run/'phase1_frozen.pt')!=protocol['snapshot_sha256']:raise ValueError('Frozen locator changed')
        import torch
        raw=(run/'best.pt').read_bytes()
        saved=torch.load(io.BytesIO(raw),map_location='cpu',weights_only=True)
        if saved['protocol_sha256']!=sha(run/'protocol.json'):raise ValueError('Policy/protocol mismatch')
        coverage=saved['history'][-1].get('training_scene_coverage')
        if c.get('minimum_scene_visits',0) and (not coverage or coverage['minimum_completed_visits']<c['minimum_scene_visits']):raise ValueError('Policy has not completed required training coverage')
        fingerprint=hashlib.sha256(raw).hexdigest();snapshot=output/'policy_snapshots'/f'{fingerprint}.pt';snapshot.parent.mkdir(exist_ok=True)
        if not snapshot.exists():snapshot.write_bytes(raw)
        checkpoint=dict(snapshot=str(snapshot),sha256=fingerprint,update=saved['update'],training_scene_coverage=coverage)
        del saved,raw;gc.collect()
        if args.scene_limit:
            for split in ('validation','test'):protocol['scene_splits'][split]=protocol['scene_splits'][split][:args.scene_limit]
        c['evaluation_envs']=args.batch_size
        plot_budgets=args.plot_budget or [min(65536,max(c['evaluation_budgets']))]
        if any(b not in c['evaluation_budgets'] for b in plot_budgets):raise ValueError('Plot budget not in frozen protocol')
        contract=dict(protocol_sha256=sha(run/'protocol.json'),policy_sha256=fingerprint,
            locator_sha256=protocol['snapshot_sha256'],initial_sha256=sha(run/'initial.pt'),scene_limit=args.scene_limit,
            evaluation_code_sha256={str(p.relative_to(PROJECT_ROOT)):sha(p) for p in
                [*Path(__file__).parent.glob('*.py'),*(PROJECT_ROOT/'src/rind_phase1').glob('*.py')]})
        queue=EvaluationQueue(output/'episodes.sqlite',contract)
        from .frontier import policy_names
        jobs=[('validation',s,b,'ppo') for s in protocol['scene_splits']['validation'] for b in c['evaluation_budgets']]
        jobs += [('test',s,b,k) for s in protocol['scene_splits']['test'] for b in c['evaluation_budgets'] for k in policy_names(c)]
        queue.populate(jobs);print('Expected episodes:',len(jobs),'resume:',queue.counts(),flush=True)
        if args.device=='cpu':devices=['cpu'];physical=[]
        else:
            physical=select_devices(args.gpus,args.gpu_min_free_gib)
            devices=['cuda:0']*len(physical)
        plan=dict(run=str(run),protocol=protocol,config=c,checkpoint=checkpoint,initial_sha256=contract['initial_sha256'],batch_size=args.batch_size,
                  plot_budgets=plot_budgets,plot_device='cpu' if args.device=='cpu' else 'cuda:0',scope='locked full evaluation' if args.scene_limit is None else 'limited smoke; not full evaluation')
        write_json(output/'plan.json',plan)
        processes=[];logs=[]
        try:
            for i,device in enumerate(devices):
                env=os.environ.copy()
                if physical:env['CUDA_VISIBLE_DEVICES']=physical[i]
                stream=(output/f'worker_{i}.log').open('a');logs.append(stream)
                processes.append(subprocess.Popen([sys.executable,'-u','-m',__spec__.name,'--worker-plan',str(output/'plan.json'),'--worker-device',device],env=env,stdout=stream,stderr=subprocess.STDOUT))
            while any(p.poll() is None for p in processes):
                failed=[p.returncode for p in processes if p.poll() not in (None,0)]
                if failed:raise RuntimeError(f'Evaluation worker failed {failed}; see worker_*.log; completed episodes are preserved')
                print(time.strftime('[%H:%M:%S]'),queue.counts(),flush=True);time.sleep(10)
            if any(p.returncode!=0 for p in processes):raise RuntimeError('Worker failed; see logs')
        finally:
            for p in processes:
                if p.poll() is None:p.terminate()
            for p in processes:
                p.wait();queue.release(f'{socket.gethostname()}:{p.pid}')
            for stream in logs:stream.close()
            queue.close()
        if physical:os.environ['CUDA_VISIBLE_DEVICES']=physical[0]
        finalize(plan,output,args.plots)


if __name__=='__main__':main()
