"""Train the 3D student to decompose the measured window into an unordered RDS target set."""
import argparse
from contextlib import nullcontext
from datetime import timedelta
from functools import partial
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

from graph_data import GraphDataset, SPLITS, file_sha, microbatches, prepare
from model import Decomposer, inputs, loss, metric_totals
from train import Batches, atomic, checkpoint_load, exclusive, save_json


def summarize(totals):
    def entry(row):
        windows,correct,layers,passed,iou,accepted,error,pairs = map(float,row)
        return dict(windows=int(windows), layers=int(layers), count_accuracy=correct/windows,
                    layer_accuracy_iou90=passed/layers, mean_matched_iou=iou/layers,
                    constraint_accepted=int(accepted), constraint_rate=accepted/windows,
                    accepted_matched_layers=int(pairs), accepted_strength_mae=error/pairs if pairs else None)
    return dict(**entry(totals.sum(0)), by_layers={str(i):entry(row) for i,row in enumerate(totals) if row[0]})


def loader(dataset,args,rank,world,train,device):
    batches = Batches(dataset,args.batch_size,rank,world,train,args.seed)
    return DataLoader(dataset,batch_sampler=batches,collate_fn=partial(microbatches,node_budget=args.batch_nodes),num_workers=args.workers,
                      pin_memory=device.type=='cuda',persistent_workers=args.workers>0,
                      prefetch_factor=2 if args.workers else None)


def to_device(row, device):
    return {k:v.to(device,non_blocking=True) for k,v in row.items()}


@torch.no_grad()
def evaluate(model, data, device, amp, world):
    model.eval()
    totals = torch.zeros(33,8,device=device,dtype=torch.float64)
    for group in data:
        for row in group:
            row = to_device(row,device)
            with torch.autocast(device.type,dtype=torch.bfloat16,enabled=amp):
                counts,_,masks = model(*inputs(row))
            totals += metric_totals(counts,masks,row)
    if world>1:
        dist.all_reduce(totals)
    result = summarize(totals.cpu().numpy())
    if result['windows']!=len(data.dataset):
        raise RuntimeError('distributed evaluation did not cover the complete fold')
    return result


def train_or_evaluate(a, rank, world, device):
    if not (a.output/'inventory.json').is_file():
        raise ValueError('RDS label preparation is incomplete; run prepare or all first')
    inv = json.loads((a.output/'inventory.json').read_text())
    if inv['index_sha256'] != file_sha(a.output/'windows.npy'):
        raise ValueError('the window index differs from the published RDS label inventory')
    table = np.load(a.output/'windows.npy',allow_pickle=False)
    sets = [GraphDataset(a.output,table,i) for i in range(3)]
    capacity = int(sets[0].keys[:,6].max())
    if a.action=='evaluate':
        a.hidden = checkpoint_load(a.output/'best.pt','cpu')['recipe']['hidden']
    recipe = dict(schema=1,labels=inv['signature'],slots=capacity,hidden=a.hidden,seed=a.seed,
                  batch=a.batch_size*world,lr=a.lr)
    out = a.output
    amp = device.type=='cuda' and torch.cuda.is_bf16_supported()
    torch.manual_seed(a.seed)
    model = Decomposer(capacity,a.hidden).to(device)
    if rank==0:
        print(f"3D decomposition | train/val/test={[len(s) for s in sets]} | slots={capacity} | "
              f"parameters={sum(p.numel() for p in model.parameters()):,} | ranks={world} | BF16={amp}",flush=True)
    if a.action in ('train','all'):
        wrapped = (DistributedDataParallel(model,device_ids=[device.index] if device.type=='cuda' else None,
                                           broadcast_buffers=False) if world>1 else model)
        optimizer = torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=.0001,
                                      fused=True if device.type=='cuda' else None)
        best, bad, start = -1.,0,0
        latest = out/'latest.pt'
        if latest.exists():
            st = checkpoint_load(latest,device)
            if st['recipe']!=recipe:
                raise ValueError('resume label snapshot, model or optimizer settings differ; choose another output')
            model.load_state_dict(st['model'])
            optimizer.load_state_dict(st['optimizer'])
            best,bad,start = st['best_score'],st['bad'],st['epoch']
        tr,va = [loader(s,a,rank,world,i==0,device) for i,s in enumerate(sets[:2])]
        for epoch in range(start+1,a.epochs+1):
            if bad>=a.patience:
                break
            tic = time.monotonic()
            wrapped.train()
            tr.batch_sampler.epoch=epoch
            running = torch.zeros(2,dtype=torch.float64,device=device)
            for i,group in enumerate(tr):
                optimizer.zero_grad(set_to_none=True)
                n = min(len(tr.dataset)-i*a.batch_size*world,a.batch_size*world)
                for j,row in enumerate(group):
                    row = to_device(row,device)
                    sync = wrapped.no_sync() if world>1 and j+1<len(group) else nullcontext()
                    with sync:
                        with torch.autocast(device.type,dtype=torch.bfloat16,enabled=amp):
                            counts,z,_ = wrapped(*inputs(row))
                        ls = loss(counts,z,row)
                        (ls.sum()*(world/n)).backward()
                    running += torch.stack((ls.detach().sum(),row['valid'].sum()))
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                optimizer.step()
                if rank==0 and (i==0 or (i+1)%100==0):
                    print(f'epoch={epoch}/{a.epochs} batch={i+1}/{len(tr)} rank0 loss={float(running[0]/running[1]):.4f}',flush=True)
            if world>1:
                dist.all_reduce(running)
            val = evaluate(model,va,device,amp,world)
            score = .5*(val['count_accuracy']+val['layer_accuracy_iou90'])
            improved = score>best
            best,bad = max(best,score),0 if improved else bad+1
            if rank==0:
                epoch_row = dict(epoch=epoch,train_loss=float(running[0]/running[1]),validation=val,
                                 selection_score=score,seconds=time.monotonic()-tic)
                save_json(out/'epochs'/f'{epoch:04d}.json',epoch_row)
                st = dict(epoch=epoch,model=model.state_dict(),recipe=recipe)
                if improved:
                    atomic(out/'best.pt',lambda f:torch.save(st,f))
                st.update(optimizer=optimizer.state_dict(),best_score=best,bad=bad)
                atomic(latest,lambda f:torch.save(st,f))
                print(f"epoch {epoch} | val count={val['count_accuracy']:.4f} layer@.90={val['layer_accuracy_iou90']:.4f} "
                      f"constraint={val['constraint_rate']:.4f} best={best:.4f} bad={bad}/{a.patience}",flush=True)
        del tr,va,optimizer,wrapped
    if a.action in ('evaluate','all'):
        if world>1:
            dist.barrier()
        st = checkpoint_load(out/'best.pt',device)
        if any(st['recipe'][k]!=recipe[k] for k in ('labels','slots','hidden')):
            raise ValueError('evaluation checkpoint and cache/model differ')
        model.load_state_dict(st['model'])
        metrics = evaluate(model,loader(sets[2],a,rank,world,False,device),device,amp,world)
        if rank==0:
            metrics.update(best_epoch=st['epoch'],label_signature=recipe['labels'],split=SPLITS[2])
            maj = np.bincount(sets[0].keys[:,6]).argmax()
            metrics['train_majority_count'] = int(maj)
            metrics['majority_test_accuracy'] = float((sets[2].keys[:,6]==maj).mean())
            save_json(out/'metrics.json',metrics)
            print(f"test | best epoch={st['epoch']} count={metrics['count_accuracy']:.4f} "
                  f"layer@.90={metrics['layer_accuracy_iou90']:.4f} | {out/'metrics.json'}",flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('prepare','train','evaluate','all'))
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',choices=('cuda','cpu'),default='cuda')
    for key,default in dict(label_workers=4,workers=2,threads=2,epochs=20,patience=5,
                            batch_size=64,batch_nodes=16384,seed=17,hidden=96,scene_limit=0,require_scenes=0).items():
        p.add_argument('--'+key.replace('_','-'),type=int,default=default)
    p.add_argument('--lr',type=float,default=.001)
    a = p.parse_args()
    if (min(a.label_workers,a.threads,a.epochs,a.patience,a.batch_size,a.batch_nodes,a.hidden)<1 or
        min(a.seed,a.workers,a.scene_limit,a.require_scenes)<0 or not 0<a.lr<1):
        p.error('invalid training or data parameters')
    a.root,a.output = a.root.resolve(),a.output.resolve()
    if a.output==a.root or a.root in a.output.parents:
        p.error('write labels and checkpoints outside the source archive')
    rank,world = int(os.environ.get('RANK',0)),int(os.environ.get('WORLD_SIZE',1))
    torch.set_num_threads(a.threads)
    device = torch.device('cuda',int(os.environ.get('LOCAL_RANK',0))) if a.device=='cuda' else torch.device('cpu')
    if device.type=='cuda':
        torch.cuda.set_device(device)
    if world>1:
        dist.init_process_group('nccl' if device.type=='cuda' else 'gloo',timeout=timedelta(hours=8))
    try:
        with exclusive(a.output,rank):
            if a.action in ('all','prepare'):
                if rank==0:
                    prepare(a)
            if world>1:
                dist.barrier()
            if a.action!='prepare':
                train_or_evaluate(a,rank,world,device)
    finally:
        if world>1:
            dist.destroy_process_group()


if __name__=='__main__':
    main()
