"""Train and compare two independent students on the same frozen 3D windows."""
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

from train import Batches, atomic, checkpoint_load, main, save_json
from locator_data import make_snapshot
from window_data import Windows, collate_windows
from ablation_model import WindowLocator, observation_batch, sparse_batch
from ablation_metrics import checked_ce, combine, scores
from metrics import cells_xyz, uniform_probability
from student import NFINE

ARMS = ('decomposed', 'direct')


def loader(ds, args, rank, world, train=False):
    return DataLoader(ds, batch_sampler=Batches(ds,args.batch_size,rank,world,train,args.seed),
                      num_workers=args.workers, collate_fn=collate_windows, pin_memory=args.device=='cuda',
                      persistent_workers=args.workers>0, prefetch_factor=1 if args.workers else None)


def global_mean(total, world, expected):
    if world > 1:
        dist.all_reduce(total)
    if int(total[-1]) != expected or not torch.isfinite(total).all():
        raise ValueError(f'invalid epoch accounting {total.tolist()} expected {expected}')
    return (total[:-1]/total[-1]).tolist()


def train_epoch(model, arm, batches, optimizer, device, amp, rank, world):
    model.train()
    total = torch.zeros(3,device=device,dtype=torch.float64)
    for i,rows in enumerate(batches):
        use_layers = arm == 'decomposed'
        x,o,s,layers = observation_batch(rows,device,supervised=use_layers)
        targets = [r['parts'] if use_layers else [r['target']] for r in rows]
        weight = torch.tensor([r['valid'] for r in rows],device=device)
        optimizer.zero_grad(set_to_none=True)
        loss, ce = model(x,o,s,layers,targets,amp)
        batch = batches.batch_sampler.batch*world
        global_n = min(len(batches.dataset)-i*batch,batch)
        ((loss*weight).sum()*world/global_n).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
        total += torch.stack(((loss.detach()*weight).sum(),(ce.detach()*weight).sum(),weight.sum())).double()
        if rank == 0 and (i==0 or (i+1)%100==0):
            print(f'{arm} train batch={i+1}/{len(batches)} loss={float(total[0]/total[-1]):.4f}',flush=True)
    return global_mean(total,world,len(batches.dataset))


@torch.no_grad()
def validate(model,batches,device,amp,world):
    model.eval()
    total = torch.zeros(3,device=device,dtype=torch.float64)
    for rows in batches:
        x,o,s,_ = observation_batch(rows,device)
        which,cells,weight=sparse_batch([row['target'] for row in rows],device)
        uniform=uniform_probability(cells_xyz(cells),o[which],s[which])
        total[1] -= (weight.double()*uniform.log()).sum()
        total[2] += len(rows)
        if model.arm == 'direct':
            _, ce = model(x, o, s, [], [[row['target']] for row in rows], amp)
            total[0] += ce.double().sum()
            continue
        for i,row in enumerate(rows):
            lp,_ = model.predict(x[i:i+1],o[i:i+1],s[i:i+1],amp)
            c,q = row['target']
            total[0] += checked_ce(lp,torch.as_tensor(c,device=device,dtype=torch.long),torch.as_tensor(q,device=device))
    return global_mean(total,world,len(batches.dataset))


def fit(arm, tr, va, a, signature, rank, world, device, amp):
    folder = a.output/arm
    if rank == 0:
        folder.mkdir(exist_ok=True)
    if world > 1:
        dist.barrier()
    torch.manual_seed(a.seed)  # both locator backbones start at identical weights
    model = WindowLocator(arm).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=a.lr)
    recipe = dict(schema=1,arm=arm,snapshot=signature,seed=a.seed,sample_limit=a.sample_limit,
                  lr=a.lr, global_batch=a.batch_size*world, patience=a.patience)
    last = folder/'latest.pt'
    start,best,bad = 0,float('inf'),0
    if last.exists():
        state = checkpoint_load(last,device)
        if state['recipe'] != recipe:
            raise ValueError(f'{arm} checkpoint recipe mismatch; use its original settings or a new output')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        start,best,bad = state['epoch'],state['best'],state['bad']
        del state
    wrapped = DDP(model,device_ids=[device.index] if device.type=='cuda' else None) if world>1 else model
    if rank==0:
        print(f'{arm} params={sum(t.numel() for t in model.parameters()):,} resume={start} windows={len(tr.dataset)}/{len(va.dataset)}',flush=True)
    for epoch in range(start+1,a.epochs+1):
        if bad>=a.patience:
            break
        tic=time.monotonic()
        tr.batch_sampler.epoch=epoch
        loss,field_ce = train_epoch(wrapped,arm,tr,optimizer,device,amp,rank,world)
        val,uniform=validate(model,va,device,amp,world)
        improved=val<best
        best=min(best,val)
        bad=0 if improved else bad+1
        if rank==0:
            state=dict(epoch=epoch,recipe=recipe,model=model.state_dict())
            if improved:
                atomic(folder/'best.pt',lambda f:torch.save(state,f))
            state.update(optimizer=optimizer.state_dict(),best=best,bad=bad)
            atomic(last,lambda f:torch.save(state,f))
            record=dict(epoch=epoch,train_loss=loss,train_supervised_field_ce=field_ce,
                        validation_uniform_ce=uniform,validation_ce_gain=uniform-val,
                        validation_fused_ce=val,best_validation_fused_ce=best,seconds=time.monotonic()-tic)
            save_json(a.output/'epochs'/f'{arm}_{epoch:04d}.json',record)
            print(f'{arm} epoch={epoch} validation fused CE={val:.6f} best={best:.6f}',flush=True)
    if world>1:
        dist.barrier()


@torch.no_grad()
def paired_test(a,ds,device,amp,rank,world,signature):
    models,epochs={},{}
    recipes=[]
    for arm in ARMS:
        model=WindowLocator(arm).to(device).eval()
        st=checkpoint_load(a.output/arm/'best.pt',device)
        recipe=dict(st['recipe'])
        if recipe.pop('arm')!=arm or recipe['snapshot']!=signature or recipe['seed']!=a.seed:
            raise ValueError('paired evaluation checkpoint mismatch')
        recipes.append(recipe)
        model.load_state_dict(st['model'])
        models[arm],epochs[arm]=model,st['epoch']
    if recipes[0]!=recipes[1]:
        raise ValueError('checkpoints trained with different experimental settings')
    _,starts=np.unique(ds.keys[:,0],return_index=True)
    picks=set(starts[np.linspace(0,len(starts)-1,min(a.save_examples,len(starts)),dtype=int)].tolist())
    folder=a.output/'examples'
    if picks:
        folder.mkdir(exist_ok=True)
    seen=0
    with (a.output/f'.paired-{rank}.jsonl').open('w') as f:
        for rows in loader(ds,a,rank,world):
            x,o,s,_=observation_batch(rows,device)
            for i,row in enumerate(rows):
                inputs=(x[i:i+1],o[i:i+1],s[i:i+1],amp)
                fields={}
                for arm,m in models.items():
                    fields[arm],n=m.predict(*inputs)
                    if arm=='decomposed':
                        predicted=n
                stats=scores(fields,row,o[i],s[i])
                record=dict(slot=row['key'][0],window=row['key'][1],side=row['side'],scene_sources=len(row['amplitudes']),
                            labeled_sources=len(row['parts']), predicted_layers=predicted,scores=stats)
                f.write(json.dumps(record,allow_nan=False)+'\n')
                if rank+world*seen in picks:
                    c,q=row['target']
                    np.savez_compressed(folder/f'{row["key"][0]:06d}_{row["key"][1]:02d}.npz',
                        **{k:v.exp().cpu().numpy().reshape((NFINE,)*3) for k,v in fields.items()},
                        teacher_cells=c,teacher_mass=q,source_xyz_voxels=row['xyz'],origin_xyz=row['origin'],side=row['side'])
                seen+=1
            if rank==0 and (seen <= a.batch_size or seen%(100*a.batch_size)==0):
                print(f'paired test rank0 windows={seen}',flush=True)
    if world>1:
        dist.barrier()
    if rank==0:
        combine(a.output,world,ds,signature,epochs,a.seed)


def run(a,rank,world):
    snapshot=a.output/'paired_snapshot.npz'
    if a.action in ('prepare','all') and rank==0 and not snapshot.exists():
        make_snapshot(a.root,snapshot,a.require_scenes,complete_windows_only=True)
    if world>1:
        dist.barrier()
    with np.load(snapshot,allow_pickle=False) as z:
        table=z['scenes']
        report=json.loads(str(z['report']))
        if Path(str(z['root']))!=a.root.resolve() or not report.get('complete_windows_only') or len(table)<a.require_scenes:
            raise ValueError('paired snapshot root, target policy, or required scene count differs')
    signature=hashlib.sha256(table.tobytes()).hexdigest()
    if rank==0:
        save_json(a.output/'paired_inventory.json',dict(snapshot=signature,**report))
        print('paired snapshot',signature[:12],report,flush=True)
    if a.action=='prepare':
        return
    device=torch.device('cuda',int(os.environ.get('LOCAL_RANK','0'))) if a.device=='cuda' else torch.device('cpu')
    amp=device.type=='cuda' and torch.cuda.is_bf16_supported()
    torch.set_num_threads(a.threads)
    if a.action in ('train','all'):
        tr=loader(Windows(a.root,table,'train',a.sample_limit,a.seed),a,rank,world,True)
        va=loader(Windows(a.root,table,'val',a.sample_limit,a.seed),a,rank,world)
        for arm in ARMS:
            fit(arm,tr,va,a,signature,rank,world,device,amp)
        del tr,va
    if a.action in ('evaluate','all'):
        paired_test(a,Windows(a.root,table,'test',a.test_limit,a.seed),device,amp,rank,world,signature)


if __name__=='__main__':
    main(run, default_batch=2)
