"""Paired fixed-window localisation. The active observation arm is opt-in."""
import argparse
from collections import Counter
from datetime import timedelta
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from locator_data import SPLITS, make_snapshot
from window_data import Windows
from train import Batches, atomic, checkpoint_load, exclusive, save_json, run as train_single
from window_ablation import fit, loader
from student import Student, target_ce
from ablation_model import sparse_batch
from scene import (Simulator, ZONE, RES, GRID, UNIT, qualified, source_positions, scene_path, setup_box,
                   observed, observed_features, layer_features)
from active import (Policy, Tracks, field, prior, locate_layers, score, episode, policy_batches, student_fields,
                    DEFAULT_BUDGETS, FIXED_SIDE, voxel_budget)
from peeling import RDS_SHA256, decompose, peel_window
from audit_rds import AUDIT_VERSION, evaluate_peel, summary as rds_summary


def barrier():
    if dist.is_initialized():dist.barrier()


def average(t):
    if dist.is_initialized():dist.all_reduce(t)
    if not t[-1] or not torch.isfinite(t).all():raise ValueError('empty or nonfinite distributed mean')
    return (t[:-1]/t[-1]).tolist()


def wrap(model,ctx):
    if ctx.world==1:return model
    return DDP(model,device_ids=[ctx.device.index] if ctx.device.type=='cuda' else None)


def tensor_batch(a,rows,model,device,arm):
    xx=[];oo=[];ss=[];parts=[];parent=[]
    for i,(data,valid) in enumerate(rows):
        ids=data['ids'];xyz=data['xyz']
        cells=np.clip((xyz[ids]/8).astype(np.int64),0,127)@np.array([GRID**2,GRID,1])
        if arm=='direct':
            c,n=np.unique(cells,return_counts=True)
            items=[(data['x'],(c,n/n.sum()))]
        else:
            items=[(mask,(np.array([c]),np.ones(1))) for mask,c in zip(data['layers'],cells)]
        for features,target in items:
            xx.append(features);oo.append(data['origin']);ss.append(int(data['side']))
            parts.append(target);parent.append(i)
    x=torch.as_tensor(np.stack(xx),device=device)
    o=torch.as_tensor(np.stack(oo),device=device);s=torch.tensor(ss,device=device)
    ce=model(x,o,s,*sparse_batch(parts,device))
    ix=torch.tensor(parent,device=device)
    losses=ce.new_zeros(len(rows)).index_add_(0,ix,ce)/torch.bincount(ix,minlength=len(rows))
    valid=torch.tensor([w for _,w in rows],device=device)
    return (losses*valid).sum(),valid.sum()


class Tuned(Student):
    def forward(self,x,o,s,t,c,q):
        with torch.autocast(x.device.type,dtype=torch.bfloat16,enabled=x.is_cuda and torch.cuda.is_bf16_supported()):
            emb=super().forward(x,o,s)
        return target_ce(self,emb,torch.zeros_like(o),torch.full_like(s,ZONE),t,c,q)


def snapshot(a):
    snap=a.output/'teacher_snapshot.npz'
    if not snap.exists():make_snapshot(a.root,snap,complete_windows_only=True)
    with np.load(snap) as z:
        if Path(str(z['root']))!=a.root.resolve():raise ValueError('snapshot root mismatch')
        table=z['scenes'];report=json.loads(str(z['report']))
    if len(table)<a.require_scenes:raise ValueError(f'only {len(table)} certified scenes in snapshot')
    return table,hashlib.sha256(table.tobytes()).hexdigest(),report


def pin_archive_locator(a, table, previous):
    """Use the same immutable archive-trained weights for B, PPO rollouts and C."""
    destination = a.output / 'archive_single.pt'
    source = a.archive_locator
    recorded = previous.get('single_locator') if previous else None
    if recorded:
        if digest(destination) != recorded['sha256']:
            raise ValueError('the pinned archive_single.pt differs from protocol.json')
        if source and digest(source / 'best.pt') != recorded['sha256']:
            raise ValueError('a different locator was supplied; use a separate output directory')
        return recorded
    if source is None:
        return None
    if previous is not None:
        raise ValueError('this experiment uses coordinate fine-tuning; set R3D_LOCATOR_OUT to a new directory')

    # Read the bytes once in case validation selects a newer best.pt during import.
    weights = (source / 'best.pt').read_bytes()
    state = checkpoint_load(io.BytesIO(weights), 'cpu')
    with np.load(source / 'snapshot.npz', allow_pickle=False) as snapshot_file:
        source_table = snapshot_file['scenes']
    signature = hashlib.sha256(source_table.tobytes()).hexdigest()
    if state['recipe']['snapshot'] != signature:
        raise ValueError('archive best.pt and snapshot.npz belong to different training runs')
    # The single-source snapshot may include windows with only some certified sources.
    # Verify by scene and split, independently of the two different window filters.
    by_id = {r['id']: r for r in source_table}
    shared = 0
    for row in table:
        archived = by_id.get(row['id'])
        if archived is None:
            continue
        if any(row[k] != archived[k] for k in ('slot', 'physical', 'labels', 'split')):
            raise ValueError('archive locator and budget experiment disagree on a shared physical scene or split')
        shared += 1
    if not shared:
        raise ValueError('the locator snapshot and the budget experiment share no scenes')
    Student().load_state_dict(state['model'], strict=True)
    atomic(destination, lambda handle: handle.write(weights))
    return dict(training='archive_per_source_fastlabel', sha256=hashlib.sha256(weights).hexdigest(),
                snapshot=signature, epoch=state['epoch'], shared_scenes=shared)


def locator_choice(a, table):
    # Allow an archive-only run to pin B before a large-window protocol exists.
    protocol_path = a.output / 'protocol.json'
    pin = a.output / 'archive_single.json'
    previous = None
    if protocol_path.exists():
        previous = json.loads(protocol_path.read_text())
    elif pin.exists():
        previous = {'single_locator':json.loads(pin.read_text())}
    record = pin_archive_locator(a, table, previous)
    if record and not pin.exists():
        save_json(pin, record)
    return {'single_locator':record} if record else {}


def freeze(a):
    table,sig,report=snapshot(a)
    path=a.output/'protocol.json'
    config=dict(schema=1,seed=a.seed,root=str(a.root.resolve()),snapshot=sig,side=a.side,initial=a.initial,
                max_tile=a.max_tile,beta=a.beta,zone=ZONE,renderer=a.renderer,scene_limit=a.scene_limit)
    previous = json.loads(path.read_text()) if path.exists() else None
    # The training windows belong to the checkpoint recipe. Keep that recipe if
    # the same two locators are later used in another evaluation.
    if previous is None and not a.with_c:
        config['finetune_sides'] = [a.side]
    elif previous is not None and 'finetune_sides' in previous:
        config['finetune_sides'] = previous['finetune_sides']
    config.update(locator_choice(a,table))
    freeze_scenes(a,table,report,config)


def freeze_scenes(a,table,report,config):
    path=a.output/'protocol.json'
    previous=json.loads(path.read_text()) if path.exists() else None
    if previous is not None:
        if previous!=config:raise ValueError('protocol changed; choose a new output directory')
    else:save_json(path,config)
    dest=a.output/'scenes.json'
    if dest.exists() and json.loads(dest.read_text())['protocol']!=config:
        raise ValueError('scene list belongs to another protocol')
    if not dest.exists():
        folds={s:[] for s in SPLITS}
        for row in table:
            slot=int(row['slot'])
            with np.load(scene_path(a.root,slot),allow_pickle=False) as z:
                xyz=source_positions(z)
            if qualified(xyz):
                folds[SPLITS[int(row['split'])]].append(dict(slot=slot,id=row['id'].decode(),sha=row['physical'].decode(),k=len(xyz)))
        counts={s:dict(Counter(r['k'] for r in rows)) for s,rows in folds.items()}
        for i,s in enumerate(SPLITS):
            rng=np.random.default_rng([a.seed,i,171])
            rng.shuffle(folds[s])
            if a.scene_limit:folds[s]=folds[s][:a.scene_limit]
            if not folds[s]:raise ValueError(f'no source-free-zone scenes in {s}')
        save_json(dest,dict(protocol=config,eligible_by_K=counts,teacher_inventory=report,folds=folds))
    print(f'frozen teacher scenes={len(table)} | eligible and selected windows use {dest}',flush=True)


def pretrained(a,table,signature,ctx,protocol):
    root=a.output/'pretrain'
    args=SimpleNamespace(**vars(a))
    args.epochs=a.pre_epochs;args.output=root/'single';args.action='train';args.require_scenes=0
    args.batch_size=a.single_batch_size or a.batch_size
    if ctx.rank==0:
        (root/'epochs').mkdir(parents=True,exist_ok=True)
    if 'single_locator' not in protocol:
        if ctx.rank==0:
            (args.output/'epochs').mkdir(parents=True,exist_ok=True)
            if not (args.output/'snapshot.npz').exists():os.link(a.output/'teacher_snapshot.npz',args.output/'snapshot.npz')
        barrier()
        train_single(args,ctx.rank,ctx.world)
    barrier()
    args.output=root
    args.batch_size=a.direct_batch_size or a.batch_size
    tr=loader(Windows(a.root,table,'train',a.sample_limit,a.seed),args,ctx.rank,ctx.world,True)
    va=loader(Windows(a.root,table,'val',a.sample_limit,a.seed),args,ctx.rank,ctx.world)
    fit('direct',tr,va,args,signature,ctx.rank,ctx.world,ctx.device,ctx.amp)
    if ctx.rank==0:
        single_path=(a.output/'archive_single.pt' if 'single_locator' in protocol else root/'single/best.pt')
        report = {}
        for name,path in [('single',single_path),('direct',root/'direct/best.pt')]:
            state = checkpoint_load(path,'cpu')
            report[name] = dict(checkpoint=str(path.relative_to(a.output)),best_epoch=state['epoch'],
                                sha256=digest(path),snapshot=state['recipe']['snapshot'])
            epoch=state['epoch']
            if name=='direct':
                detail=json.loads((root/'epochs'/f'direct_{epoch:04d}.json').read_text())
                report[name]['validation_ce']=detail['validation_fused_ce']
                if 'validation_uniform_ce' in detail:
                    report[name]['uniform_ce']=detail['validation_uniform_ce']
                    report[name]['ce_gain']=detail['validation_ce_gain']
            else:
                source_run=a.archive_locator if 'single_locator' in protocol else root/'single'
                if source_run and (history:=source_run/'epochs'/f'{epoch:04d}.json').is_file():
                    detail=json.loads(history.read_text())['val']
                    report[name].update(validation_ce=detail['ce'],uniform_ce=detail['uniform_ce'],ce_gain=detail['ce_gain'])
        report['single']['reused_archive'] = 'single_locator' in protocol
        save_json(root/'locators.json',report)
        print(f"Archive locators ready | {root/'locators.json'}",flush=True)
    barrier()


def scales(protocol):
    if 'finetune_sides' in protocol:
        return protocol['finetune_sides']
    return sorted(set([protocol['side']]+[n for n in (32,64,128,256) if n<=protocol['max_tile']]),reverse=True)


def feature_path(a,slot,side):
    return a.output/'features'/f'{slot//1000:04d}'/f'{slot:06d}_{side}.npz'


def interface(mask,solid):
    for ax in range(3):
        l=[slice(None)]*3;h=l.copy()
        l[ax]=slice(None,-1);h[ax]=slice(1,None)
        l,h=tuple(l),tuple(h)
        if np.any((mask[l]!=mask[h]) & ~solid[l] & ~solid[h]):return True
    return False


def cache_features(a,folds,protocol,sim,ctx):
    sizes=scales(protocol)
    tune_single = 'single_locator' not in protocol
    # Keep all scales of one scene on the same renderer, reusing the bound geometry.
    jobs=[(r,s,split) for split in ('train','val') for r in folds[split][ctx.rank::ctx.world]
          for s in (sizes if split=='train' else sizes[:1])]
    for i,(row,s,split) in enumerate(jobs):
        path=feature_path(a,row['slot'],s)
        if path.exists():continue
        sim.load(row)
        _,o=setup_box(sim.slot,a.seed,protocol['side'],protocol['initial'])
        if s!=protocol['side']:
            rng=np.random.default_rng([sim.slot,a.seed,s,242])
            o=tuple((rng.integers(0,(ZONE-s)//UNIT+1,size=3)*UNIT).tolist())
        c=sim.read(o,s);lev,val=observed(c,sim.lut);solid=c==16
        x=observed_features(lev,val,ctx.device).cpu().numpy()
        layers=[];ids=[]
        for j in range(row['k']):
            mask=(c&(1<<j))!=0
            if interface(mask,solid):
                ids.append(j)
                if tune_single:
                    layers.append(layer_features(mask,solid,ctx.device).byte().cpu().numpy())
        item=dict(x=x,origin=np.asarray(o),side=s,xyz=sim.xyz,ids=np.array(ids,dtype=int))
        if tune_single:
            item['layers'] = np.asarray(layers,dtype=np.uint8)
        if tune_single and split=='val':
            g,masks,status=decompose(lev,val)
            item.update(rds_layers=np.asarray([layer_features(g.expand(m),solid,ctx.device).byte().cpu().numpy() for m in masks]),
                        rds_status=status)
        path.parent.mkdir(exist_ok=True,parents=True)
        atomic(path,lambda f:np.savez_compressed(f,**item))
        if i%50==0:print(f'rank={ctx.rank} cached {i+1}/{len(jobs)} slot={sim.slot} L={s}',flush=True)
    barrier()


class FineDataset(torch.utils.data.Dataset):
    def __init__(self,a,rows,protocol):
        self.files=[];keys=[]
        self.columns = ('x','origin','side','xyz','ids')
        if 'single_locator' not in protocol:
            self.columns += ('layers',)
        for i,row in enumerate(rows):
            for s in scales(protocol):
                path=feature_path(a,row['slot'],s)
                with np.load(path) as z:active=len(z['ids'])
                if active:self.files.append(path);keys.append((i,s))
        if not keys:raise ValueError('no training windows with a visible free/free interface; increase scene count')
        self.keys=np.array(keys)
    def __len__(self):return len(self.files)
    def __getitem__(self,i):
        with np.load(self.files[max(i,0)]) as z:
            return {k:z[k] for k in self.columns},i>=0


def identities(rows):return rows


@torch.no_grad()
def validation(model,arm,rows,a,ctx):
    # Load tuned weights into the ordinary inference backbone; truth enters only score().
    inference=Student().to(ctx.device).eval()
    inference.load_state_dict(model.state_dict())
    sums=torch.zeros(2,device=ctx.device,dtype=torch.float64)
    base=prior(ctx.device)
    for row in rows[ctx.rank::ctx.world]:
        with np.load(feature_path(a,row['slot'],a.side)) as z:
            f=[];o=z['origin'].tolist()
            if arm=='direct':
                f=[field(inference,torch.as_tensor(z['x'],device=ctx.device),o,a.side,ctx.device)]
            elif arm=='single':
                f=[field(inference,torch.as_tensor(m,device=ctx.device),o,a.side,ctx.device) for m in z['rds_layers']]
            track=Tracks(base,a.beta);track.update(f)
            sums[0]+=score(track.summary(),z['xyz'])['mass128'];sums[1]+=1
    return average(sums)[0]


def tune(a,folds,protocol,ctx):
    ds=FineDataset(a,folds['train'],protocol)
    batches=DataLoader(ds,batch_sampler=Batches(ds,a.batch_size,ctx.rank,ctx.world,True,a.seed),
                       collate_fn=identities,num_workers=a.workers)
    arms = ('direct',) if 'single_locator' in protocol else ('direct','single')
    for arm in arms:
        model=Tuned(ckpt=True).to(ctx.device)
        startfile=a.output/'pretrain'/arm/'best.pt'
        recipe=dict(pretrained=digest(startfile),protocol=protocol,global_batch=a.batch_size*ctx.world,lr=a.fine_lr)
        initial=checkpoint_load(startfile,ctx.device)['model']
        if arm=='direct':initial={k.removeprefix('locator.'):v for k,v in initial.items()}
        model.load_state_dict(initial)
        opt=torch.optim.AdamW(model.parameters(),lr=a.fine_lr)
        folder=a.output/'fine'/arm
        folder.mkdir(parents=True,exist_ok=True)
        last=folder/'latest.pt';start=0;best=-1
        if last.exists():
            st=checkpoint_load(last,ctx.device)
            if st.get('recipe')!=recipe:raise ValueError(f'{arm} fine checkpoint and pretraining recipe differ')
            model.load_state_dict(st['model']);opt.load_state_dict(st['optimizer'])
            start,best=st['epoch'],st['best']
        wrapped=wrap(model,ctx)
        for ep in range(start+1,a.epochs+1):
            tic=time.monotonic();batches.batch_sampler.epoch=ep;wrapped.train()
            totals=torch.zeros(2,device=ctx.device,dtype=torch.float64)
            for i,rows in enumerate(batches):
                opt.zero_grad(set_to_none=True)
                loss,valid=tensor_batch(a,rows,wrapped,ctx.device,arm)
                n=min(len(ds)-i*a.batch_size*ctx.world,a.batch_size*ctx.world)
                (loss*ctx.world/n).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step()
                totals+=torch.stack((loss.detach(),valid))
                if ctx.rank==0 and i%100==0:print(f'{arm} fine epoch={ep} batch={i+1}/{len(batches)}',flush=True)
            train_ce=average(totals)[0]
            mass=validation(model,arm,folds['val'],a,ctx)
            if ctx.rank==0:
                obj=dict(epoch=ep,model=model.state_dict(),recipe=recipe)
                if mass>best:atomic(folder/'best.pt',lambda f:torch.save(obj,f))
                best=max(best,mass);obj.update(best=best,optimizer=opt.state_dict())
                atomic(last,lambda f:torch.save(obj,f))
                save_json(a.output/'epochs'/f'fine_{arm}_{ep:03d}.json',
                          dict(coordinate_ce=train_ce,validation_mass128=mass,seconds=time.monotonic()-tic))
                print(f'{arm} fine epoch={ep} val Mass@128={mass:.6g}',flush=True)
        barrier()


def locator_checkpoint(output, arm, protocol):
    if 'frozen_students' in protocol:
        return output/'frozen'/f'{arm}.pt'
    if arm == 'single' and 'single_locator' in protocol:
        return output / 'archive_single.pt'
    return output / 'fine' / arm / 'best.pt'


def read_model(a,arm,device,protocol):
    m=Student().to(device).eval()
    state=checkpoint_load(locator_checkpoint(a.output,arm,protocol),device)['model']
    if 'frozen_students' in protocol and arm=='direct':
        state={k.removeprefix('locator.'):v for k,v in state.items()}
    m.load_state_dict(state)
    return m.requires_grad_(False)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def train_policy(a,folds,protocol,sim,ctx,*,decomposer=None):
    single=read_model(a,'single',ctx.device,protocol)
    budgets=protocol.get('budget_percents',[None])
    folder=a.output/'policy'
    folder.mkdir(exist_ok=True)
    recipe=dict(locator=digest(locator_checkpoint(a.output,'single',protocol)),protocol=protocol,
                episodes=a.episodes_per_rank*ctx.world,ppo_epochs=a.ppo_epochs,lr=a.policy_lr,
                validation_count=a.ppo_val_scenes,validation_every=a.ppo_valid_every)
    if decomposer is not None:
        recipe['world_size']=ctx.world
    torch.manual_seed(a.seed)
    policy=Policy(budget_conditioned=budgets!=[None]).to(ctx.device)
    optimizer=torch.optim.Adam(policy.parameters(),lr=a.policy_lr)
    last=folder/'latest.pt';start=0;best=-1.
    if last.exists():
        state=checkpoint_load(last,ctx.device)
        if state['recipe']!=recipe:raise ValueError('policy checkpoint uses a different frozen locator or training recipe')
        policy.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer'])
        start,best=state['update'],state['best']
    for update in range(start+1,a.ppo_updates+1):
        torch.manual_seed(a.seed+update*ctx.world+ctx.rank)
        rng=np.random.default_rng([a.seed,update,ctx.rank,918])
        steps=[]
        for i,idx in enumerate(rng.integers(len(folds['train']),size=a.episodes_per_rank),1):
            row=folds['train'][idx];sim.load(row)
            for group,pct in enumerate(budgets):
                _,_,rollout=episode(sim,single,policy,row,protocol,ctx.device,learn=True,
                                    decomposer=decomposer,budget_percent=pct)
                if ctx.rank==0 and decomposer is not None:
                    label=f'{pct}%' if pct is not None else f'{a.side}^3'
                    print(f'PPO {update}/{a.ppo_updates} rank0 scene={row["slot"]} budget={label} episode={i}/{a.episodes_per_rank} actions={len(rollout)}',flush=True)
                ret=0.
                for step in reversed(rollout):
                    ret=ret+step['reward']
                    step['ret']=ret.to(step['value'].dtype)
                    step['budget_index']=group
                    steps.append(step)
        adv=torch.stack([s['ret']-s['value'] for s in steps])
        group=torch.tensor([s['budget_index'] for s in steps],device=ctx.device)
        moments=adv.new_zeros(len(budgets),3)
        moments.index_add_(0,group,torch.stack((adv,adv.square(),torch.ones_like(adv)),1))
        if dist.is_initialized():dist.all_reduce(moments)
        counts=moments[:,2]
        mean,second=(moments[:,:2]/counts[:,None]).unbind(1)
        adv=(adv-mean[group])/(second-mean.square()).clamp_min(1e-8).sqrt()[group]
        weights=1/(counts[group]*len(budgets))
        batches=list(policy_batches(steps,torch.stack((adv,weights),1)))
        for _ in range(a.ppo_epochs):
            optimizer.zero_grad(set_to_none=True)
            for x,legal,action,old_lp,returns,terms in batches:
                advantages,weights=terms.unbind(1)
                distribution,value=policy(x,legal)
                ratio=(distribution.log_prob(action)-old_lp).exp()
                actor=-torch.minimum(ratio*advantages,ratio.clamp(.8,1.2)*advantages)
                objective=actor+.5*(value-returns).square()-.01*distribution.entropy()
                (objective*weights).sum().backward()
            if dist.is_initialized():
                gradients = [p.grad for p in policy.parameters()]
                flat = torch.cat([g.reshape(-1) for g in gradients])
                dist.all_reduce(flat)
                for grad, reduced in zip(gradients, flat.split([g.numel() for g in gradients])):
                    grad.copy_(reduced.view_as(grad))
            torch.nn.utils.clip_grad_norm_(policy.parameters(),1.,error_if_nonfinite=True)
            optimizer.step()
        val=None
        by_budget={}
        if update%a.ppo_valid_every==0 or update==a.ppo_updates or update==1:
            totals=torch.zeros(len(budgets)+1,device=ctx.device,dtype=torch.float64)
            for row in folds['val'][:a.ppo_val_scenes][ctx.rank::ctx.world]:
                sim.load(row)
                for j,pct in enumerate(budgets):
                    p,_,_=episode(sim,single,policy,row,protocol,ctx.device,decomposer=decomposer,budget_percent=pct)
                    totals[j]+=score(p,sim.xyz)['mass128']
                totals[-1]+=1
            values=average(totals)
            val=sum(values)/len(values)
            by_budget={str(pct):v for pct,v in zip(budgets,values) if pct is not None}
        if ctx.rank==0:
            obj=dict(update=update,model=policy.state_dict(),recipe=recipe)
            if val is not None and val>best:
                best=val
                atomic(folder/'best.pt',lambda f:torch.save(obj,f))
            obj.update(optimizer=optimizer.state_dict(),best=best)
            atomic(last,lambda f:torch.save(obj,f))
            actions=int(counts.sum())
            stats=dict(update=update,actions=actions,val_mass128=val,best_val_mass128=best)
            if budgets!=[None]:
                stats.update(actions_by_budget=dict(zip(map(str,budgets),map(int,counts.tolist()))),
                             val_mass128_by_budget=by_budget)
            save_json(a.output/'epochs'/f'ppo_{update:05d}.json',stats)
            print(f'PPO {update}/{a.ppo_updates} actions={actions} validation Mass@128={val} {by_budget}',flush=True)
        barrier()


def comparison(records,seed):
    arms=tuple(records[0]['scores'])
    keys=list(records[0]['scores'][arms[0]])
    def means(rows):
        return {arm:{k:float(np.mean([r['scores'][arm][k] for r in rows])) for k in keys} for arm in arms}
    diffs={}
    rng=np.random.default_rng(seed)
    for left,right in [('A','uniform'),('B','uniform'),('C','uniform'),('B','A'),('C','B'),
                       ('C','random'),('C','initial'),('random','initial')]:
        if left not in arms or right not in arms:
            continue
        delta=np.array([[r['scores'][left][k]-r['scores'][right][k] for k in keys] for r in records])
        draws=np.stack([delta[rng.integers(len(records),size=len(records))].mean(0) for _ in range(1000)])
        diffs[left+' minus '+right]={k:dict(mean=float(delta[:,i].mean()),ci95=np.quantile(draws[:,i],[.025,.975]).tolist())
                                     for i,k in enumerate(keys)}
    return dict(test_scenes=len(records),scene_means=means(records),paired_differences=diffs,
                by_K={str(k):dict(n=len(rs),means=means(rs)) for k in sorted(set(r['k'] for r in records))
                      for rs in [[r for r in records if r['k']==k]]})


@torch.no_grad()
def test(a,folds,protocol,sim,ctx,*,decomposer=None,budget_percent=None):
    budget=a.side**3 if budget_percent is None else voxel_budget(budget_percent)
    fixed=budget==a.side**3
    weights={s:digest(locator_checkpoint(a.output,s,protocol)) for s in ('direct','single')}
    policy=None
    if a.with_c:
        weights['ppo']=digest(a.output/'policy/best.pt')
        st=checkpoint_load(a.output/'policy/best.pt',ctx.device)
        if st['recipe']['locator']!=weights['single'] or st['recipe']['protocol']!=protocol:
            raise ValueError('policy/locator/protocol mismatch')
        policy=Policy(budget_conditioned=budget_percent is not None).to(ctx.device).eval()
        policy.load_state_dict(st['model'])
    direct=read_model(a,'direct',ctx.device,protocol) if fixed else None
    single=read_model(a,'single',ctx.device,protocol)
    tag_parts=[weights,protocol,AUDIT_VERSION,RDS_SHA256]
    if decomposer is not None:
        tag_parts.append('learned_rl_step_scores_v1')
    tag=hashlib.sha256(json.dumps(tag_parts,sort_keys=True).encode()).hexdigest()[:16]
    report_dir=a.output/'evaluation'
    if budget_percent is not None:
        report_dir=report_dir/f'budget_{budget_percent:02d}'
    if not a.with_c:
        report_dir=report_dir/'ab'
    folder=report_dir/tag;folder.mkdir(parents=True,exist_ok=True)
    base=prior(ctx.device)
    rows=folds['test']
    for i in range(ctx.rank,len(rows),ctx.world):
        row=rows[i];slot=row['slot']
        dest=folder/f'{slot:06d}.json';pic=dest.with_suffix('.npz')
        if dest.is_file() and (i>=a.save_examples or pic.is_file()):continue
        sim.load(row)
        start,o=setup_box(slot,a.seed,a.side,a.initial)
        maps=dict(uniform=base)
        rec=dict(slot=slot,id=row['id'],k=row['k'],sources_xyz=sim.xyz.tolist(),start=start,voxels_per_arm=budget)
        if budget_percent is not None:
            rec['budget_percent']=budget_percent
        if fixed:
            code=sim.read(o,a.side);lev,val=observed(code,sim.lut)
            pa=field(direct,observed_features(lev,val,ctx.device),o,a.side,ctx.device)
            if decomposer is None:
                decomposition=peel_window(lev,val)
                layers=locate_layers(single,decomposition,lev==len(val),o,ctx.device)
                audit=evaluate_peel(decomposition,code,[sim.lut[1 << j] for j in range(row['k'])])
                diagnostics=dict(static_rds=decomposition.locator_status,rds_audit=audit)
                del decomposition
            else:
                layers,status=student_fields(single,decomposer,lev,val,o,ctx.device)
                diagnostics=dict(static_decomposition_status=status)
            tracks=Tracks(base,a.beta);tracks.update(layers);pb=tracks.summary();layer_count=len(layers)
            del lev,layers,tracks,code
            maps.update(A=pa,B=pb)
            rec.update(fixed_origin=o,fixed_side=a.side,static_layers=layer_count,**diagnostics)
        if policy is not None:
            maps['C'],path,_=episode(sim,single,policy,row,protocol,ctx.device,decomposer=decomposer,
                                     record_scores=decomposer is not None,budget_percent=budget_percent)
            if path[-1]['used']!=budget:raise ValueError('unequal budget')
            rec['path']=path
            if decomposer is not None:
                rng=np.random.default_rng([a.seed,slot,311])
                maps['random'],path,_=episode(sim,single,None,row,protocol,ctx.device,
                                              decomposer=decomposer,random_rng=rng,record_scores=True,budget_percent=budget_percent)
                if path[-1]['used']!=budget:raise ValueError('unequal random control budget')
                rec['random_path']=path
        for name,p in maps.items():
            if (not torch.isfinite(p).all() or abs(float(p.double().sum())-1)>3e-5 or
                    p.reshape((GRID,)*3)[:ZONE//8,:ZONE//8,:ZONE//8].count_nonzero()):
                raise ValueError(f'invalid field or support for {slot} arm {name}')
        rec['scores']={arm:score(p,sim.xyz) for arm,p in maps.items()}
        if decomposer is not None:
            rec['scores']['initial']=rec['path'][0]['scores']
        if i<a.save_examples:
            atomic(pic,lambda f:np.savez_compressed(f,**{k:p.cpu().numpy().reshape((GRID,)*3) for k,p in maps.items() if k!='uniform'}))
        save_json(dest,rec)
        if i//ctx.world%10==0:print(f'test rank={ctx.rank} scene {i+1}/{len(rows)} slot={slot}',flush=True)
    barrier()
    if ctx.rank==0:
        records=[json.loads((folder/f'{r["slot"]:06d}.json').read_text()) for r in rows]
        report=comparison(records,a.seed)
        if decomposer is None:
            report['rds_audit'] = dict(version=AUDIT_VERSION, rds_sha256=RDS_SHA256,
                                   groups=rds_summary((r['fixed_side'], r['rds_audit']) for r in records))
        else:
            report['decomposition_status_counts']={
                arm:dict(Counter(step['decomposition_status'] for r in records for step in r[key]))
                for arm,key in [('C','path'),('random','random_path')]}
            if fixed:
                report['decomposition_status_counts']['fixed']=dict(Counter(r['static_decomposition_status'] for r in records))
        report.update(protocol=protocol,weights=weights,records=str(folder),voxels_per_arm=budget,
                      nominal_volume_fraction=budget_percent/100 if budget_percent else budget/RES**3,
                      actual_volume_fraction=budget/RES**3)
        if budget_percent is not None:
            report['budget_percent']=budget_percent
        save_json(folder/'report.json',report)
        save_json(report_dir/'summary.json',report)
        print(f'Paired test results: {report_dir}/summary.json',flush=True)
        return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('prepare','train','evaluate','all'))
    p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',choices=('cuda','cpu'),default='cuda')
    p.add_argument('--renderer',choices=('cuda','rows'),default='cuda')
    p.add_argument('--phase',choices=('all','pretrain','cache','finetune','policy','evaluate','learned-rl'),default='pretrain',
                   help='default trains only the two locators on the archived windows')
    p.add_argument('--with-c',action='store_true',help='also train/evaluate the active arm; default: fixed A and B')
    p.add_argument('--single-batch-size',type=int,help='per GPU during archive single-source training')
    p.add_argument('--direct-batch-size',type=int,help='per GPU during archive mixed-response training')
    p.add_argument('--archive-locator', type=Path, metavar='RUN_DIR',
                   help='freeze best.pt from run_3d_locator.sh for B and C; expects snapshot.npz beside it')
    p.add_argument('--locator-run',type=Path,help='finished budget pretraining run containing pretrain/locators.json')
    p.add_argument('--decomposition-run',type=Path,help='trained 3D decomposer with best.pt and inventory.json')
    budget_options=p.add_mutually_exclusive_group()
    budget_options.add_argument('--budget-percent',type=int,choices=DEFAULT_BUDGETS,nargs='+',
                                help='learned PPO world-volume budgets; default: 5 10 15')
    budget_options.add_argument('--side',type=int,help='single-budget cube side in voxels')
    for name,value in dict(epochs=20,pre_epochs=8,batch_size=2,patience=4,workers=2,threads=2,
                           initial=64,max_tile=256,seed=17,sample_limit=0,scene_limit=0,
                           save_examples=3,require_scenes=0,ppo_updates=64,ppo_epochs=4,
                           episodes_per_rank=2,ppo_valid_every=8,ppo_val_scenes=24).items():
        p.add_argument('--'+name.replace('_','-'),type=int,default=value)
    for name,value in dict(lr=.0003,fine_lr=.0001,policy_lr=.0003,beta=.5).items():
        p.add_argument('--'+name.replace('_','-'),type=float,default=value)
    a=p.parse_args()
    if a.budget_percent and (a.phase!='learned-rl' or len(set(a.budget_percent))!=len(a.budget_percent)):
        p.error('--budget-percent requires learned-rl and distinct percentages')
    if a.phase=='learned-rl' and a.side is None:
        a.budget_percent=sorted(a.budget_percent or DEFAULT_BUDGETS)
    if a.side is None:
        a.side=FIXED_SIDE
    if any(n is not None and n<1 for n in (a.single_batch_size,a.direct_batch_size)):
        p.error('per-locator batch sizes must be positive')
    if a.phase=='policy' and not a.with_c:
        p.error('policy training belongs to arm C and requires --with-c')
    if a.phase=='learned-rl' and not (a.with_c and a.locator_run and a.decomposition_run):
        p.error('learned-rl requires --with-c, --locator-run and --decomposition-run')
    if (a.side>ZONE or a.side%UNIT or a.initial not in (32,64,128,256) or a.initial>=a.side
            or a.max_tile not in (32,64,128,256) or a.initial>a.max_tile or a.max_tile>a.side
            or min(a.epochs,a.pre_epochs,a.batch_size,a.threads,a.patience,a.ppo_updates,a.ppo_epochs,
                   a.episodes_per_rank,a.ppo_valid_every,a.ppo_val_scenes)<1
            or min(a.scene_limit,a.sample_limit,a.seed,a.workers,a.save_examples,a.require_scenes)<0
            or not 0<a.beta<=1 or not all(0<lr<1 for lr in (a.lr,a.fine_lr,a.policy_lr))):
        p.error('invalid budget, acquisition scale or training parameter')
    a.output=a.output.resolve();a.root=a.root.resolve()
    rank=int(os.environ.get('RANK',0));local=int(os.environ.get('LOCAL_RANK',0));world=int(os.environ.get('WORLD_SIZE',1))
    device=torch.device('cuda',local) if a.device=='cuda' else torch.device('cpu')
    if device.type=='cuda':torch.cuda.set_device(device)
    torch.set_num_threads(a.threads)
    if world>1:dist.init_process_group('nccl' if device.type=='cuda' else 'gloo',timeout=timedelta(hours=8))
    ctx=SimpleNamespace(rank=rank,world=world,device=device,amp=device.type=='cuda' and torch.cuda.is_bf16_supported())
    try:
        with exclusive(a.output,rank):
            if a.phase=='learned-rl':
                from learned_rl import prepare,load_decomposer
                if rank==0:
                    prepare(a,freeze_scenes)
                barrier()
                if a.action=='prepare':
                    return
                manifest=json.loads((a.output/'scenes.json').read_text())
                protocol,folds=manifest['protocol'],manifest['folds']
                decomposer=load_decomposer(a.output,device)
                sim=Simulator(a.root,a.renderer,device)
                try:
                    if a.action in ('all','train'):
                        train_policy(a,folds,protocol,sim,ctx,decomposer=decomposer)
                    if a.action in ('all','evaluate'):
                        summaries={}
                        for pct in protocol.get('budget_percents',[None]):
                            report=test(a,folds,protocol,sim,ctx,decomposer=decomposer,budget_percent=pct)
                            if rank==0 and pct is not None:
                                summaries[str(pct)]={k:report[k] for k in (
                                    'actual_volume_fraction','voxels_per_arm','scene_means',
                                    'paired_differences','test_scenes')}
                                summaries[str(pct)]['report']=f'budget_{pct:02d}/summary.json'
                        if summaries:
                            save_json(a.output/'evaluation/summary.json',
                                      dict(by_budget=summaries,selection='mean validation Mass@128',
                                           weights=report['weights'],protocol=protocol))
                finally:
                    sim.close()
                return
            if a.phase=='pretrain' and a.action!='evaluate':
                if rank==0:
                    table,signature,_=snapshot(a)
                    choice=locator_choice(a,table)
                barrier()
                if a.action=='prepare':
                    return
                if rank!=0:
                    table,signature,_=snapshot(a)
                    pin=a.output/'archive_single.json'
                    choice={'single_locator':json.loads(pin.read_text())} if pin.exists() else {}
                pretrained(a,table,signature,ctx,choice)
                return
            if rank==0:freeze(a)
            barrier()
            if a.action=='prepare':return
            manifest=json.loads((a.output/'scenes.json').read_text())
            protocol,folds=manifest['protocol'],manifest['folds']
            phase='evaluate' if a.action=='evaluate' else a.phase
            sim=Simulator(a.root,a.renderer,device)
            try:
                if phase=='all':
                    # Fail early on native environment/layout problems, before expensive soft-label training.
                    if a.with_c:
                        check_row=folds['train'][ctx.rank%len(folds['train'])]
                        sim.load(check_row)
                        sim.read((0,0,0),UNIT)
                        barrier()
                    table,sig,_=snapshot(a)
                    pretrained(a,table,sig,ctx,protocol)
                if phase in ('all','cache','finetune'):cache_features(a,folds,protocol,sim,ctx)
                if phase in ('all','finetune'):tune(a,folds,protocol,ctx)
                if a.with_c and phase in ('all','policy'):train_policy(a,folds,protocol,sim,ctx)
                if phase=='evaluate' or (phase=='all' and a.action=='all'):test(a,folds,protocol,sim,ctx)
            finally:sim.close()
    finally:
        if dist.is_initialized():dist.destroy_process_group()


if __name__=='__main__':
    main()
