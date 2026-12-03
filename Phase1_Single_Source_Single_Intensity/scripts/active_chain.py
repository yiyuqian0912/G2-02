#!/usr/bin/env python3
"""Evaluate frozen RL first, then execute the experimental multisource chain."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile

PHASE1=Path(__file__).resolve().parents[1]
ROOT=PHASE1.parent


def command_arguments(args):
    output=(args.output or PHASE1/'outputs'/('active_chain_v1' if args.scene_limit is None else f'active_chain_smoke_{args.scene_limit}')).resolve()
    evaluation=[sys.executable,'-u','-m','rind_phase1.active_rl.evaluate_offline','evaluate',
        '--run',str(args.policy_run),'--output',str(output/'single_source_evaluation'),
        '--gpus',args.gpus,'--device',args.device,'--gpu-min-free-gib',str(args.gpu_min_free_gib),
        '--batch-size',str(args.eval_batch_size),'--plots',str(args.plots)]
    if args.scene_limit is not None:evaluation+=['--scene-limit',str(args.scene_limit)]
    multi=[sys.executable,'-u',str(PHASE1/'scripts/run_multisource_active.py'),
        '--policy-run',str(args.policy_run),'--phase2-root',str(args.phase2_root),
        '--scene',str(args.scene),'--view',str(args.view),'--output',str(output/'multisource'),
        '--budgets',*map(str,args.budgets),'--policies',*args.policies,
        '--patch-size',str(args.patch_size),'--max-steps',str(args.max_steps),'--chunk',str(args.chunk),
        '--association-overlap',str(args.association_overlap),'--association-margin',str(args.association_margin),
        '--device','cpu' if args.device=='cpu' else 'cuda:0']
    if args.consistency_threshold is not None:multi+=['--consistency-threshold',str(args.consistency_threshold)]
    if args.data_root:multi+=['--data-root',str(args.data_root)]
    if args.decomposer:multi+=['--decomposer',str(args.decomposer)]
    return output,evaluation,multi


def export_results(output):
    """Include actual metrics/traces, omit checkpoints and live queue databases."""
    paths=[]
    for name in ('single_source_evaluation','multisource'):
        directory=output/name
        if directory.is_dir():paths += [p for p in directory.rglob('*') if p.is_file() and p.suffix in ('.json','.md','.html','.png','.npz') and 'policy_snapshots' not in p.parts]
    if not paths:raise FileNotFoundError('No results yet: '+str(output))
    viewer=output/'index.html'
    viewer.write_text('<meta charset="utf-8"><h1>RIND 冻结模型评价与主动多源链路</h1>'
        '<p><a href="single_source_evaluation/index.html">单源完整评价及轨迹</a></p>'
        '<p><a href="multisource/index.html">多源迁移实验、逐窗分层与各贡献位置场</a></p>'
        '<p>单源统计与多源个案分开解读；是否收敛请比较真源误差与 Recall，不只看概率场集中程度。</p>')
    paths.append(viewer)
    archive=output/'RIND_Active_Chain_Results.tar.gz';temporary=archive.with_suffix('.tmp')
    with tarfile.open(temporary,'w:gz',format=tarfile.PAX_FORMAT) as tar:
        for path in sorted(paths):tar.add(path,arcname='active_chain/'+str(path.relative_to(output)),recursive=False)
    temporary.replace(archive);print('Results:',archive,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('all','evaluate','multisource','status','export','check'))
    parser.add_argument('--policy-run',type=Path,default=PHASE1/'outputs/active_rl/single_source_rl_connected_view_full')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--gpus',default='auto');parser.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    parser.add_argument('--gpu-min-free-gib',type=int,default=24)
    parser.add_argument('--eval-batch-size',type=int,default=16);parser.add_argument('--plots',type=int,default=1)
    parser.add_argument('--scene-limit',type=int,help='Limited smoke only; not the formal evaluation')
    parser.add_argument('--phase2-root',type=Path,default=ROOT/'Phase2_Multi_Source/outputs/masks_implicit_v6_best16')
    parser.add_argument('--data-root',type=Path);parser.add_argument('--decomposer',type=Path)
    parser.add_argument('--scene',type=int,default=3017);parser.add_argument('--view',type=int,default=12)
    parser.add_argument('--budgets',nargs='+',type=int,default=[16384,65536,262144])
    parser.add_argument('--policies',nargs='+',choices=('ppo','random','compact','random_edit'),default=['ppo','random','compact','random_edit'])
    parser.add_argument('--patch-size',type=int,choices=(64,128),default=64)
    parser.add_argument('--max-steps',type=int,default=256);parser.add_argument('--chunk',type=int,default=512)
    parser.add_argument('--association-overlap',type=float,default=.5);parser.add_argument('--association-margin',type=float,default=.05)
    parser.add_argument('--consistency-threshold',type=float,help='beta of the methodology association/fusion; omit for the earlier rule')
    args=parser.parse_args();output,evaluation,multi=command_arguments(args)
    if args.command=='check':
        print(json.dumps(dict(output=str(output),evaluation_command=evaluation,multisource_command=multi,training=False),indent=2));return
    if args.command=='status':
        queue=output/'single_source_evaluation/episodes.sqlite'
        if queue.is_file():
            from rind_phase1.active_rl.evaluation_queue import EvaluationQueue
            q=EvaluationQueue(queue);print('Single-source jobs:',q.counts());q.close()
        else:print('Evaluation has not started:',queue)
        print('Single-source metrics:',(output/'single_source_evaluation/evaluation/metrics.json').is_file())
        summary=output/'multisource/summary.json'
        print('Multisource completed:',json.loads(summary.read_text()) if summary.is_file() else 'not completed')
        print('Results:',output);return
    if args.command=='export':return export_results(output)
    env=os.environ.copy()
    env['PYTHONPATH']=str(PHASE1/'src')+os.pathsep+env.get('PYTHONPATH','')
    if args.command in ('all','evaluate'):subprocess.run(evaluation,check=True,env=env)
    if args.command in ('all','multisource'):
        if args.device=='cuda':
            from rind_phase1.active_rl.evaluate_offline import select_devices
            ids=select_devices(args.gpus,args.gpu_min_free_gib)
            from gpu_runtime import read_gpus
            rows=read_gpus();chosen=max(ids,key=lambda i:rows[i]['free_mib'])
            env['CUDA_VISIBLE_DEVICES']=rows[chosen]['uuid']
            print('Multisource frozen pipeline: physical GPU',chosen,flush=True)
        subprocess.run(multi,check=True,env=env)
    export_results(output)


if __name__=='__main__':main()
