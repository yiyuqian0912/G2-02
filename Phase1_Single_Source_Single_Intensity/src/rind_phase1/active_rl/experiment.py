"""Train/evaluate a truth-blind PPO window policy with a frozen Phase1 locator."""
import argparse,copy,hashlib,json,math,os,random,re,time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from .core import TileEnv,Window,ActorCritic,advantages,potential,belief_metrics
from .locator import FrozenLocator,Belief,policy_inputs
from .frontier import make_env,make_policy,policy_names,boundary_actions
from .scene_schedule import make_schedule,coverage
from .runtime import RunLock,rank_zero_action,resume_checkpoint,merge_training_limits,training_limits
from .distributed_control import (initialize_control_group,close_control_group,gather_rows,gather_metadata,
    broadcast_metadata,control_barrier,communication_probe)
from .prepare import prepare,resolve,sha,write_json,geometry_hash
from rind_phase1.data import Phase1Dataset,PROJECT_ROOT


def log(message):print(time.strftime('[%Y-%m-%d %H:%M:%S] ')+message,flush=True)


def atomic_save(path,value):
    path=Path(path);tmp=path.with_suffix('.tmp.pt');torch.save(value,tmp);tmp.replace(path)


def load_config(args,base=None):
    c=copy.deepcopy(base) if base is not None else json.loads(resolve(args.config).read_text())
    c.setdefault('minimum_scene_visits',0)
    for item in args.set:
        key,sep,value=item.partition('=')
        if not sep or key not in c:raise ValueError('expected known KEY=JSON: '+item)
        c[key]=json.loads(value)
    if args.phase1_run:c['phase1_run']=args.phase1_run
    if args.data_root:c['data_root']=args.data_root
    if args.scene_counts:c['scene_counts']=dict(zip(('train','validation','test'),args.scene_counts))
    if getattr(args,'all_scenes',False):
        c['scene_counts']={k:'all' for k in ('train','validation','test')}
        c['minimum_scene_visits']=max(1,c['minimum_scene_visits'])
    for name in ('updates','num_envs','rollout_steps'):
        if getattr(args,name) is not None:c[name]=getattr(args,name)
    for k in ('seed','tile_size','initial_size','spacing','budget','max_steps','num_envs','rollout_steps','updates',
              'ppo_epochs','minibatch_size','hidden','eval_every','locator_batch_size','candidate_chunk','tile_cache_size','threads'):
        if type(c[k]) is not int or c[k]<(0 if k=='seed' else 1):raise ValueError('invalid '+k)
    if c.get('environment','window') not in ('window','frontier','connected_view'):raise ValueError('unknown acquisition environment')
    if c.get('fusion_method','product') not in ('product','minimum','peak_minimum'):raise ValueError('unknown fusion method')
    beta=c.get('consistency_threshold')
    if c.get('fusion_method')=='peak_minimum' and (type(beta) not in (int,float) or not 0<beta<=1):
        raise ValueError('peak_minimum fusion requires consistency_threshold in (0,1]')
    if c.get('reward_mode',default_reward(c)) not in ('mass','quality'):raise ValueError('unknown reward_mode')
    if c.get('environment')=='connected_view' and not quality_reward(c):raise ValueError('connected-view editing uses the quality reward')
    if type(c.get('state_uncertainty',False)) is not bool:raise ValueError('state_uncertainty must be boolean')
    if c.get('state_uncertainty') and c.get('environment')!='frontier':raise ValueError('state_uncertainty applies to the frontier environment')
    if c['spacing']>16 or c['tile_size']%c['spacing']:raise ValueError('spacing<=16 and tile divisible by spacing required')
    if c.get('environment') in ('frontier','connected_view'):
        if c['initial_size']!=c['tile_size']:raise ValueError('frontier starts with exactly one tile')
        budgets=c.get('train_budgets',[c['budget']])+c['evaluation_budgets']+[c['budget']]
        if any(type(b) is not int or b<c['tile_size']**2 or b%(c['tile_size']**2) for b in budgets):
            raise ValueError('frontier budgets must contain whole tiles')
        if c['max_steps']<max(budgets)//c['tile_size']**2-1:raise ValueError('max_steps would truncate the largest frontier budget')
        if not c.get('train_budgets',[c['budget']]):raise ValueError('empty training budget list')
        if any(b<=c['initial_size']**2 for b in c.get('train_budgets',[c['budget']])):
            raise ValueError('each training budget must allow an action after the initial tile')
    elif c['initial_size']<2*c['tile_size']:raise ValueError('window initial>=2*tile required')
    for key in ('evaluation_envs','evaluation_curve_stride','validation_probe_scenes'):
        if key in c and (type(c[key]) is not int or c[key]<1):raise ValueError('invalid '+key)
    if (set(c['scene_counts'])!={'train','validation','test'} or
            any(v!='all' and (type(v) is not int or v<1) for v in c['scene_counts'].values())):
        raise ValueError('each scene count must be a positive integer or all')
    if type(c.get('minimum_scene_visits',0)) is not int or c.get('minimum_scene_visits',0)<0:
        raise ValueError('minimum_scene_visits must be a nonnegative integer')
    if c['budget']<=c['initial_size']**2:raise ValueError('training budget must exceed the initial observation')
    if any(type(b) is not int or b<c['initial_size']**2 for b in c['evaluation_budgets']):raise ValueError('invalid evaluation budgets')
    if type(c['bootstrap_repetitions']) is not int or c['bootstrap_repetitions']<1:raise ValueError('positive bootstrap repetitions required')
    if type(c.get('plot_scenes',0)) is not int or c.get('plot_scenes',0)<0:raise ValueError('invalid plot_scenes')
    if c['fusion_discount']<=0 or c['fusion_discount']>1:raise ValueError('fusion discount in (0,1]')
    if not 0<c['gae_lambda']<=1 or not 0<c['clip_ratio']<1:raise ValueError('invalid PPO settings')
    for name,allow_zero in (('learning_rate',False),('grad_clip',False),('target_kl',False),
                             ('fusion_discount',False),('value_weight',True),('action_entropy_bonus',True)):
        value=c[name]
        if type(value) not in (int,float) or not math.isfinite(value) or value<0 or (value==0 and not allow_zero):
            raise ValueError('invalid finite numeric setting: '+name)
    if quality_reward(c):
        for key in ('reward_map_weight','reward_mass_weight','reward_distance_scale',step_cost_key(c)):
            value=c.get(key)
            if type(value) not in (int,float) or not math.isfinite(value) or value<0:
                raise ValueError('invalid '+key)
        if c['reward_map_weight']<=0 or c['reward_distance_scale']<=0:raise ValueError('positive precision reward settings required')
    if c.get('environment')=='connected_view':
        if c.get('fusion_method')!='minimum':raise ValueError('connected-view editing requires minimum fusion')
        if type(c.get('edit_step_multiplier')) is not int or c['edit_step_multiplier']<2:
            raise ValueError('edit_step_multiplier must be an integer >=2')
        plots=c.get('plot_budgets')
        if ((plots is not None and (not isinstance(plots,list) or not plots or any(b not in c['evaluation_budgets'] for b in plots))) or
                not c.get('plot_policies') or any(p not in policy_names(c) for p in c['plot_policies'])):
            raise ValueError('plot budgets/policies must be nonempty subsets of evaluated settings')
    return c


def new_context(scene,window,budget,c,locator):
    e=make_env(c,locator.world,Window(*window),budget)
    if getattr(e,'mode',None)=='connected_view':
        from .connected_view import RetainedBelief
        belief=RetainedBelief(locator,budget)
    else:belief=Belief(locator,c['fusion_discount'],c.get('fusion_method','product'),c.get('consistency_threshold'))
    return SimpleNamespace(scene=int(scene),env=e,belief=belief)


def acquire(contexts,tile_lists,locator):
    requests=[(c.scene,i) for c,tiles in zip(contexts,tile_lists) for i in tiles]
    answers=locator.query(requests)
    for c,tiles in zip(contexts,tile_lists):
        c.belief.update(c.scene,tiles,answers,finite_model_fields=True)
        if getattr(c.env,'mode',None)=='connected_view':c.belief.sync_retained(c.env.retained_ids,finite_model_fields=True)


def truth(dataset,scene):
    # Private scoring channel: no actor/critic input construction calls this.
    return np.array(dataset._base.drivers[scene,0],copy=True)


def reset_many(contexts,indices,rows,protocol,c,locator,rng):
    selected=[]
    for i in indices:
        scene=rows.next_scene() if hasattr(rows,'next_scene') else int(rng.choice(rows))
        w=protocol['initial_windows'][str(scene)]
        if c.get('randomize_train_start',False) and c.get('initial_pixel') is None:
            side=c['initial_size'];limit=(locator.world-side)//c['tile_size']+1
            w=[int(rng.integers(limit))*c['tile_size'],int(rng.integers(limit))*c['tile_size'],side]
        budget=int(rng.choice(c.get('train_budgets',[c['budget']])))
        contexts[i]=new_context(scene,w,budget,c,locator);selected.append(contexts[i])
    acquire(selected,[x.env.initial_tiles for x in selected],locator)


def collect(policy,contexts,protocol,c,locator,rng,training_rows=None):
    device=locator.device;data={k:[] for k in ('image','scalar','actions','legal','action','logp','value','reward','done')};episodes=[]
    for step in range(c['rollout_steps']):
        inputs=policy_inputs(contexts,locator)
        with torch.no_grad():distribution,value=policy(*inputs);action=distribution.sample();lp=distribution.log_prob(action)
        before=score_contexts(contexts,locator,c)
        tiles=[x.env.step(int(a)) for x,a in zip(contexts,action.cpu().tolist())]
        acquire(contexts,tiles,locator)
        after=score_contexts(contexts,locator,c)
        done=torch.tensor([x.env.done for x in contexts],device=device)
        for k,v in zip(('image','scalar','actions','legal'),inputs):data[k].append(v.detach())
        step_cost=action_cost(c)
        for k,v in (('action',action),('logp',lp),('value',value),('reward',after-before-step_cost),('done',done)):data[k].append(v.detach())
        finished=done.nonzero().flatten().cpu().tolist()
        if finished:
            for i,m in zip(finished,metric_rows([contexts[i] for i in finished],locator,c)):
                x=contexts[i];episodes.append(dict(scene_id=x.scene,spent=x.env.spent,steps=x.env.steps,**m))
                if hasattr(training_rows,'finish_scene'):training_rows.finish_scene(x.scene)
        if finished:reset_many(contexts,finished,training_rows or protocol['scene_splits']['train'],protocol,c,locator,rng)
    with torch.no_grad():_,bootstrap=policy(*policy_inputs(contexts,locator))
    data={k:torch.stack(v) for k,v in data.items()}
    adv,returns=advantages(data['reward'],data['value'],data['done'],bootstrap,lam=c['gae_lambda'])
    data['advantage']=adv;data['returns']=returns
    return {k:v.flatten(0,1) for k,v in data.items()},episodes


def default_reward(c):
    return 'quality' if c.get('environment')=='connected_view' else 'mass'


def quality_reward(c):
    """Methodology reward: distance and mass terms, and a cost for every action including stop."""
    return c.get('reward_mode',default_reward(c))=='quality'


def step_cost_key(c):
    return 'edit_step_cost' if c.get('environment')=='connected_view' else 'step_cost'


def action_cost(c):
    return c.get(step_cost_key(c),0.) if quality_reward(c) else 0.


def localization_score(p,distance,mass,c=None):
    score=(mass+1e-8).log().mean(-1)
    if c and quality_reward(c):
        map_distance=distance.gather(1,p.argmax(-1)[:,None])[:,0].sqrt()
        score=c['reward_mass_weight']*score-c['reward_map_weight']*torch.log1p(map_distance/c['reward_distance_scale'])
    return score


def episode_return(initial,final,steps,c):
    return final-initial-action_cost(c)*steps


def reward_description(c):
    if quality_reward(c):
        return (f'delta Q - {action_cost(c)} per action; Q = '
            f'-{c["reward_map_weight"]} log(1 + MAP_distance/{c["reward_distance_scale"]}) + '
            f'{c["reward_mass_weight"]} mean(log(M16+1e-8), log(M32+1e-8)); gamma=1')
    return 'delta(.5 log mass16 + .5 log mass32), gamma=1'


def score_contexts(contexts,locator,c=None):
    # Privileged reward channel. No policy-input code calls this function.
    source=torch.as_tensor(np.stack([truth(locator.dataset,x.scene) for x in contexts]),device=locator.device,dtype=locator.xy.dtype)
    distance=(locator.xy[None]-source[:,None]).square().sum(-1)
    p=torch.stack([x.belief.probability for x in contexts])
    mass=torch.stack([(p*(distance<=radius**2)).sum(-1) for radius in (16,32)],-1)
    return localization_score(p,distance,mass,c)


@torch.no_grad()
def metric_rows(contexts,locator,c=None):
    """Batch scoring on the device; one host transfer for all scalar metrics."""
    p=torch.stack([x.belief.probability for x in contexts])
    source=torch.as_tensor(np.stack([truth(locator.dataset,x.scene) for x in contexts]),device=locator.device,dtype=locator.xy.dtype)
    distance=(locator.xy[None]-source[:,None]).square().sum(-1).sqrt()
    m16=(p*(distance<=16)).sum(-1);m32=(p*(distance<=32)).sum(-1)
    ordered=p.sort(-1,descending=True).values
    index=(ordered.cumsum(-1)<.9).sum(-1).clamp_max(p.shape[1]-1)
    cut=ordered.gather(1,index[:,None]);core=p>=cut
    score=localization_score(p,distance.square(),torch.stack((m16,m32),-1),c)
    values=torch.stack((score,m16,m32,
        distance.gather(1,p.argmax(-1)[:,None])[:,0],(p*distance).sum(-1),
        -(p*p.clamp_min(1e-30).log()).sum(-1),core.sum(-1)*locator.spacing**2,
        core.gather(1,distance.argmin(-1)[:,None])[:,0].float()),-1).cpu().tolist()
    keys=('score','mass16','mass32','map_distance','expected_distance','entropy','core90_area','core90_covers_truth')
    rows=[dict(zip(keys,v)) for v in values]
    for row in rows:row['core90_covers_truth']=bool(row['core90_covers_truth'])
    if c and c.get('environment')=='connected_view':
        for row,x in zip(rows,contexts):row.update(retained_pixels=len(x.env.retained_ids)*locator.tile**2,
            measured_pixels=x.env.spent,removed_actions=x.env.removed_actions,
            reactivated_actions=x.env.reactivated_actions,
            final_connected=x.env.is_connected())
    if c and c.get('fusion_method')=='peak_minimum':
        for row,x in zip(rows,contexts):row.update(fusion_conflict=x.belief.conflict,consistency_peak=x.belief.relative.peak)
    return rows


def ppo_update(wrapped,buffer,optimizer,c,world):
    adv=buffer['advantage'];stats=torch.stack((adv.sum(),adv.square().sum(),adv.new_tensor(adv.numel())))
    if world>1:dist.all_reduce(stats)
    mean=stats[0]/stats[2];std=(stats[1]/stats[2]-mean.square()).clamp_min(1e-8).sqrt()
    buffer['advantage']=(adv-mean)/std
    totals=torch.zeros(5,device=adv.device);stopped=False
    for _ in range(c['ppo_epochs']):
        order=torch.randperm(len(adv),device=adv.device)
        for ids in order.split(c['minibatch_size']):
            distribution,value=wrapped(*(buffer[k][ids] for k in ('image','scalar','actions','legal')))
            logp=distribution.log_prob(buffer['action'][ids]);lr=logp-buffer['logp'][ids];ratio=lr.exp()
            a=buffer['advantage'][ids]
            policy_loss=-torch.minimum(ratio*a,ratio.clamp(1-c['clip_ratio'],1+c['clip_ratio'])*a).mean()
            value_loss=(value-buffer['returns'][ids]).square().mean()
            action_entropy=distribution.entropy().mean()
            loss=policy_loss+c['value_weight']*value_loss-c['action_entropy_bonus']*action_entropy
            if not torch.isfinite(loss):raise FloatingPointError('nonfinite PPO loss')
            optimizer.zero_grad(set_to_none=True);loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(wrapped.parameters(),c['grad_clip'])
            if not torch.isfinite(norm):raise FloatingPointError('nonfinite PPO gradient')
            optimizer.step()
            kl=((ratio-1)-lr).mean().detach()
            if world>1:dist.all_reduce(kl);kl/=world
            totals+=torch.stack((policy_loss.detach(),value_loss.detach(),action_entropy.detach(),kl,kl.new_tensor(1.)))
            # All ranks use the same reduced decision AFTER completing backward.
            if float(kl)>c['target_kl']:stopped=True;break
        if stopped:break
    if world>1:dist.all_reduce(totals)
    vals=(totals[:4]/totals[4]).cpu().tolist()
    return dict(zip(('policy_loss','value_loss','action_entropy','approx_kl'),vals))


def episode(policy,kind,scene,budget,protocol,c,locator,seed,trace=False):
    x=new_context(scene,protocol['initial_windows'][str(scene)],budget,c,locator)
    acquire([x],[x.env.initial_tiles],locator);source=truth(locator.dataset,scene)
    rows=[];fields=[];rng=np.random.default_rng(seed)
    def record():
        rows.append(dict(spent=x.env.spent,**metric_rows([x],locator,c)[0]))
        if trace:fields.append(x.belief.probability.detach().cpu().numpy())
    record();initial=rows[0]['score'];started=time.perf_counter()
    while not x.env.done:
        if kind in ('ppo','initial_policy'):
            with torch.no_grad():d,_=policy(*policy_inputs([x],locator));action=int(d.logits.argmax(1))
        elif kind=='boundary':action=boundary_actions([x],locator)[0]
        else:action=x.env.baseline(kind,rng)
        acquire([x],[x.env.step(action)],locator);record()
    row=dict(scene_id=scene,geometry_id=protocol.get('geometry_groups',{}).get(str(scene)) or geometry_hash(locator.dataset,scene),policy=kind,budget=budget,steps=x.env.steps,
        reason=x.env.reason,source_was_observed=bool(x.env.coverage[int(source[1])//c['tile_size'],int(source[0])//c['tile_size']]),initial_score=initial,return_value=episode_return(initial,rows[-1]['score'],x.env.steps,c),
        **rows[-1],curve=rows,seconds=time.perf_counter()-started)
    if trace:
        row['history']=x.env.history;row['seen_tiles']=sorted(x.belief.seen)
        if getattr(x.env,'mode',None)=='connected_view':row['retained_tiles']=sorted(x.env.retained_ids)
        row['_fields']=np.stack(fields)
    return row


def evaluate_rows(policy,protocol,c,locator,rank,world,*,split,baselines=False,initial=None):
    if c.get('environment') in ('frontier','connected_view'):
        return evaluate_frontier_rows(policy,protocol,c,locator,rank,world,split=split,baselines=baselines,initial=initial)
    rows=[];policies=policy_names(c) if baselines else ('ppo',)
    budgets=c['evaluation_budgets'] if baselines else [c['budget']]
    ids=protocol['scene_splits'][split][rank::world]
    for j,scene in enumerate(ids):
        for budget in budgets:
            for kind in policies:
                seed=int(np.random.SeedSequence([c['seed'],scene,budget,19]).generate_state(1)[0])
                rows.append(episode(initial if kind=='initial_policy' else policy,kind,scene,budget,protocol,c,locator,seed))
        if j%16==0:log(f'RL {split} rank={rank} scenes={j+1}/{len(ids)}')
    return gather_rows(rows,rank,world,'evaluation/'+split)


def evaluate_frontier_rows(policy,protocol,c,locator,rank,world,*,split,baselines=False,initial=None,full_validation=False,jobs_override=None):
    """Parallel environments share GPU Phase1 calls; no per-scene serial query loop."""
    scene_ids=protocol['scene_splits'][split]
    if split=='validation' and not full_validation:scene_ids=scene_ids[:c.get('validation_probe_scenes',len(scene_ids))]
    kinds=policy_names(c) if baselines else ('ppo',)
    budgets=c['evaluation_budgets'] if baselines or c.get('environment')=='connected_view' else [c['budget']]
    if jobs_override is not None:
        if world!=1:raise ValueError('Explicit durable jobs run without distributed collectives')
        jobs=list(jobs_override)
        allowed=set(scene_ids)
        if any(s not in allowed or b not in c['evaluation_budgets'] or k not in policy_names(c) for s,b,k in jobs):
            raise ValueError('Explicit job outside frozen evaluation protocol')
        kinds=tuple(dict.fromkeys(k for s,b,k in jobs))
    else:jobs=[(scene,budget,kind) for scene in scene_ids[rank::world] for budget in budgets for kind in kinds]
    rows=[];width=c.get('evaluation_envs',c['num_envs']);stride=c.get('evaluation_curve_stride',1)
    for start in range(0,len(jobs),width):
        batch=jobs[start:start+width]
        contexts=[new_context(s,protocol['initial_windows'][str(s)],b,c,locator) for s,b,k in batch]
        rngs=[np.random.default_rng(int(np.random.SeedSequence([c['seed'],s,b,19]).generate_state(1)[0])) for s,b,k in batch]
        acquire(contexts,[x.env.initial_tiles for x in contexts],locator)
        curves=[[dict(spent=x.env.spent,**m)] for x,m in zip(contexts,metric_rows(contexts,locator,c))]
        tick=time.perf_counter();last_heartbeat=tick
        while True:
            active=[i for i,x in enumerate(contexts) if not x.env.done]
            if not active:break
            steps=max(contexts[i].env.steps for i in active)
            if steps and (steps%128==0 or time.perf_counter()-last_heartbeat>=30):
                log(f'RL {split} rank={rank} batch={start//width+1}/{math.ceil(len(jobs)/width)} step={steps} active={len(active)} elapsed={time.perf_counter()-tick:.1f}s')
                last_heartbeat=time.perf_counter()
            actions={}
            for kind in kinds:
                ids=[i for i in active if batch[i][2]==kind]
                if not ids:continue
                selected=[contexts[i] for i in ids]
                if kind in ('ppo','initial_policy'):
                    with torch.no_grad():d,_=(initial if kind=='initial_policy' else policy)(*policy_inputs(selected,locator))
                    chosen=d.logits.argmax(1).cpu().tolist()
                elif kind=='boundary':chosen=boundary_actions(selected,locator)
                else:chosen=[x.env.baseline(kind,rngs[i]) for x,i in zip(selected,ids)]
                actions.update(zip(ids,chosen))
            acquire([contexts[i] for i in active],[contexts[i].env.step(actions[i]) for i in active],locator)
            record=[i for i in active if contexts[i].env.done or contexts[i].env.steps%stride==0]
            if record:
                for i,m in zip(record,metric_rows([contexts[i] for i in record],locator,c)):
                    curves[i].append(dict(spent=contexts[i].env.spent,**m))
        elapsed=time.perf_counter()-tick
        for (scene,budget,kind),x,curve in zip(batch,contexts,curves):
            source=truth(locator.dataset,scene)
            rows.append(dict(scene_id=scene,geometry_id=protocol['geometry_groups'][str(scene)],policy=kind,budget=budget,
                steps=x.env.steps,reason=x.env.reason,source_was_observed=bool(x.env.coverage[int(source[1])//c['tile_size'],int(source[0])//c['tile_size']]),
                initial_score=curve[0]['score'],return_value=episode_return(curve[0]['score'],curve[-1]['score'],x.env.steps,c),**curve[-1],curve=curve,
                acquired_tiles=[x.env.tiles(Window(*h['window']))[0] for h in x.env.history if h['window'] and h['new_pixels']>0],
                **(dict(retained_tiles=sorted(x.env.retained_ids)) if x.env.mode=='connected_view' else {}),
                seconds=elapsed/len(batch),timing='parallel batch amortized; shared cache'))
        if start%(width*8)==0:log(f'RL {split} rank={rank} episodes={min(start+width,len(jobs))}/{len(jobs)}')
    log(f'RL {split} rank={rank} local episodes={len(rows)} complete; '+
        ('returning local rows, no process group' if world==1 else 'gathering via CPU/Gloo'))
    return gather_rows(rows,rank,world,'evaluation/'+split)


def train(policy,protocol,c,locator,output,rank,world):
    log(f'RL rank={rank} DDP initialization start')
    wrapped=DistributedDataParallel(policy,device_ids=[locator.device.index] if locator.device.type=='cuda' else None) if world>1 else policy
    log(f'RL rank={rank} DDP initialization complete; checking checkpoint')
    optimizer=torch.optim.Adam(policy.parameters(),lr=c['learning_rate'],eps=1e-5)
    start=0;best=-float('inf');history=[];last=output/'last.pt';fingerprint=sha(output/'protocol.json');saved=None
    checkpoint=resume_checkpoint(output)
    if checkpoint is not None:
        saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
        if saved['protocol_sha256']!=fingerprint:raise ValueError('RL checkpoint/protocol mismatch')
        policy.load_state_dict(saved['policy']);optimizer.load_state_dict(saved['optimizer'])
        start=saved['update'];best=saved['best'] if saved['best'] is not None else -float('inf');history=saved['history']
        log(f'RL resume from {checkpoint.name} after update={start}; partial simulator episodes restart')
    elif (output/'initial.pt').is_file():
        initial=torch.load(output/'initial.pt',map_location='cpu',weights_only=True)
        if initial['protocol_sha256']!=fingerprint:raise ValueError('initial policy/protocol mismatch')
        policy.load_state_dict(initial['policy'])
    else:
        rank_zero_action(lambda:atomic_save(output/'initial.pt',dict(
            policy=policy.state_dict(),config=c,protocol_sha256=fingerprint)),rank,world,'initial-policy-save')
    merge_training_limits(c,output,fingerprint,saved.get('config') if saved else None)
    rank_zero_action(lambda:write_json(output/'training_schedule.json',training_limits(c,fingerprint)),rank,world,'training-limits-save')
    if world>1:control_barrier('training-start')
    torch.manual_seed(c['seed']+rank+1009*start)
    rng=np.random.default_rng(np.random.SeedSequence([c['seed'],rank,start,7]))
    training_rows=protocol['scene_splits']['train'][rank::world]
    if not training_rows:raise ValueError('more GPU ranks than training scenes')
    schedule=None
    if c.get('minimum_scene_visits',0):
        if len(protocol['scene_splits']['train'])//world<c['num_envs']:
            raise ValueError('reduce num_envs: full-coverage scheduling needs at least one distinct scene per environment on every GPU')
        schedule=make_schedule(training_rows,c['minimum_scene_visits'],np.random.SeedSequence([c['seed'],rank,719]),
            saved.get('scene_schedule_states') if saved else None)
        training_rows=schedule
    progress=coverage(schedule,locator.device,world)
    eligible_best=schedule is None
    if schedule is not None and (output/'best.pt').is_file():
        previous_best=torch.load(output/'best.pt',map_location='cpu',weights_only=True)
        if previous_best.get('protocol_sha256')!=fingerprint:raise ValueError('best policy/protocol mismatch')
        previous_progress=previous_best['history'][-1].get('training_scene_coverage')
        eligible_best=bool(previous_progress and previous_progress['minimum_completed_visits']>=schedule.required)
    if not eligible_best:best=-float('inf')
    if start>=c['updates'] and (progress is None or progress['coverage_complete']) and eligible_best:
        log(f'RL already complete after update={start}; scene coverage={progress}')
        return
    contexts=[None]*c['num_envs'];reset_many(contexts,list(range(len(contexts))),training_rows,protocol,c,locator,rng)
    extent='minimum transitions' if schedule else 'configured transitions'
    log(f'RL train | scenes={len(protocol["scene_splits"]["train"])} | ranks={world} | transitions/update={c["rollout_steps"]*c["num_envs"]*world:,} | {extent}={c["updates"]*c["rollout_steps"]*c["num_envs"]*world:,} | budgets={c.get("train_budgets",[c["budget"]])}')
    update=start
    while True:
        update+=1
        tick=time.perf_counter();policy.train()
        if locator.device.type=='cuda':torch.cuda.reset_peak_memory_stats(locator.device)
        buffer,episodes=collect(policy,contexts,protocol,c,locator,rng,training_rows)
        metrics=ppo_update(wrapped,buffer,optimizer,c,world)
        was_complete=bool(progress and progress['coverage_complete'])
        progress=coverage(schedule,locator.device,world)
        finished=update>=c['updates'] and (progress is None or progress['coverage_complete'])
        validation=None
        if update%c['eval_every']==0 or finished or (progress and progress['coverage_complete'] and not was_complete):
            log(f'RL rank={rank} validation start at update={update}')
            policy.eval();rows=evaluate_rows(policy,protocol,c,locator,rank,world,split='validation')
            value=float(np.mean([r['score'] for r in rows])) if rank==0 else 0.
            validation=float(broadcast_metadata(value,rank,world,f'validation-score/update-{update}'))
            log(f'RL rank={rank} validation complete at update={update}; score={validation:.6f}')
        improved=validation is not None and validation>best and (progress is None or progress['coverage_complete'])
        if improved:best=validation
        record=dict(update=update,seconds=time.perf_counter()-tick,validation_score=validation,
            mean_step_reward=float(buffer['reward'].mean()),completed_local_episodes=len(episodes),**metrics)
        record.update(phase1_queries=locator.queries,phase1_cache_hits=locator.hits,constant_tiles=locator.uniform,
            transitions=c['rollout_steps']*c['num_envs']*world,
            transitions_per_second=c['rollout_steps']*c['num_envs']*world/max(record['seconds'],1e-9),
            peak_allocated_gib=torch.cuda.max_memory_allocated(locator.device)/1024**3 if locator.device.type=='cuda' else 0.,
            training_scene_coverage=progress)
        history.append(record)
        states=None
        if schedule is not None:
            states=gather_metadata(schedule.state_dict(),rank,world,f'scene-schedule/update-{update}')
        def save_update():
            state=dict(schema='rind-active-rl-policy-v1',policy=policy.state_dict(),optimizer=optimizer.state_dict(),
                locator_snapshot_sha256=protocol['snapshot_sha256'],update=update,best=best if math.isfinite(best) else None,
                history=history,config=c,protocol_sha256=fingerprint,scene_schedule_states=states)
            atomic_save(last,state)
            if improved:atomic_save(output/'best.pt',state)
            write_json(output/'training.json',dict(history=history,best_validation_score=best if math.isfinite(best) else None,
                policy_parameters=sum(p.numel() for p in policy.parameters()),phase1_frozen=True,
                fusion_method=c.get('fusion_method','product'),environment=c.get('environment','window'),
                best_requires_complete_scene_coverage=schedule is not None,
                training_scene_coverage=progress,coverage_complete=progress['coverage_complete'] if progress else None,
                total_transitions=sum(h.get('transitions',c['rollout_steps']*c['num_envs']*world) for h in history),
                transitions_per_update=c['rollout_steps']*c['num_envs']*world,world_size=world,
                metadata_transport='cpu-gloo-bounded-v1' if world>1 else 'local'))
            label=f'{update} (minimum {c["updates"]})' if schedule else f'{update}/{c["updates"]}'
            log(f'RL update={label} reward={record["mean_step_reward"]:.4f} '
                f'val={validation} KL={metrics["approx_kl"]:.4f} seconds={record["seconds"]:.1f} '
                f'transitions/s={record["transitions_per_second"]:.1f} rank0 peak={record["peak_allocated_gib"]:.2f}GiB cache hits={locator.hits}')
            if progress:
                log(f'scene coverage | started={progress["started_unique_scenes"]:,}/{progress["training_scenes"]:,} '
                    f'completed={progress["completed_unique_scenes"]:,}/{progress["training_scenes"]:,} '
                    f'reached {progress["required_visits"]} visits={progress["scenes_reaching_target"]:,}/{progress["training_scenes"]:,} '
                    f'min visits={progress["minimum_completed_visits"]}; minimum updates={c["updates"]}, complete={finished}')
        rank_zero_action(save_update,rank,world,f'save-update/{update}')
        if finished:break


def save_trace(row,protocol,c,locator,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    fields=row.pop('_fields');scene=row['scene_id'];prefix=f'scene{scene}_b{row["budget"]}_{row["policy"]}'
    directory=output/'figures';directory.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(directory/(prefix+'.npz'),probability=fields,candidate_xy=locator.xy.cpu().numpy())
    write_json(directory/(prefix+'.json'),row)
    source=truth(locator.dataset,scene);world=locator.world;n=world//c['tile_size']
    response=np.full((world,world),np.nan,dtype=np.float32)
    patches=locator.pixels(scene,row['seen_tiles']).to(torch.uint8).cpu().numpy()
    for tile,patch in zip(row['seen_tiles'],patches):
        x,y=(tile%n)*c['tile_size'],(tile//n)*c['tile_size']
        response[y:y+c['tile_size'],x:x+c['tile_size']]=patch
    if c.get('environment') in ('frontier','connected_view'):
        from .trajectory_view import save_view
        answers=locator.query([(scene,tile) for tile in row['seen_tiles']])
        raw=[];raw_log=[];flags=[]
        for h in row['history']:
            if h['window'] is None:
                raw_log.append(locator.prior.cpu().numpy());raw.append(locator.prior.exp().cpu().numpy());flags.append(False)
            else:
                x,y,size=h['window'];key=(scene,y//size*n+x//size)
                answer=answers[key];raw_log.append(answer[0].cpu().numpy());raw.append(answer[0].exp().cpu().numpy());flags.append(bool(answer[2]))
        raw=np.stack(raw)
        np.savez_compressed(directory/(prefix+'.npz'),probability=fields,raw_probability=raw,
            raw_log_probability=np.stack(raw_log),
            candidate_xy=locator.xy.cpu().numpy(),informative=np.array(flags),
            **(dict(retained_mask=trace_retained_masks(row,n)) if c.get('environment')=='connected_view' else {}))
        save_view(directory/(prefix+'.html'),row,fields,raw,patches,truth(locator.dataset,scene),
            locator.world,c['tile_size'],locator.grid,c.get('fusion_method','product'),flags)
    fig,axes=plt.subplots(1,4,figsize=(18,4),layout='constrained')
    cmap=plt.get_cmap('inferno').copy();cmap.set_bad('#b9c7d4')
    axes[0].imshow(response,extent=(0,world,world,0),cmap=cmap,vmin=0,vmax=1)
    if c.get('environment')=='connected_view':
        active=np.zeros((n,n),dtype=bool);active.flat[row['retained_tiles']]=True
        removed=np.isfinite(response)&~active.repeat(c['tile_size'],0).repeat(c['tile_size'],1)
        overlay=np.zeros((world,world,4));overlay[removed]=(.7,.76,.82,.75)
        axes[0].imshow(overlay,extent=(0,world,world,0))
    centers=[]
    for h in row['history']:
        if h['window']:
            x,y,s=h['window'];centers.append((x+s/2,y+s/2))
    if centers:axes[0].plot(*np.array(centers).T,'o-',color='cyan',ms=2)
    axes[0].set_title('Acquired response and path')
    vmax=max(float(fields[0].max()),float(fields[-1].max()))
    for ax,p,label in zip(axes[1:3],(fields[0],fields[-1]),('Initial belief','Final belief')):
        im=ax.imshow(p.reshape(locator.grid,locator.grid),extent=(0,world,world,0),cmap='inferno',vmin=0,vmax=vmax)
        ax.set_title(label);fig.colorbar(im,ax=ax,shrink=.75)
    for ax in axes[:3]:
        ax.scatter(*source,marker='+',c='lime',s=65);ax.set(xlim=(0,world),ylim=(world,0))
    curve=row['curve'];axes[3].plot([r['spent'] for r in curve],[r['mass16'] for r in curve],label='Truth mass @16')
    axes[3].plot([r['spent'] for r in curve],[r['mass32'] for r in curve],label='Truth mass @32')
    axes[3].set(xlabel='Unique native pixels',ylabel='Probability mass',ylim=(0,1));axes[3].legend()
    fig.suptitle(f'Scene {scene} | {row["policy"]} | MAP error {row["map_distance"]:.1f}px | truth annotation only')
    fig.savefig(directory/(prefix+'.png'),dpi=130);plt.close(fig)


def trace_retained_masks(row,n):
    active=np.zeros((n,n),dtype=bool);masks=[]
    for h in row['history']:
        if h['window']:
            x,y,size=h['window'];tile=y//size*n+x//size
            active.flat[tile]=h.get('kind')!='remove'
        masks.append(active.copy())
    return np.stack(masks)


def summarize(rows,c,output,protocol,checkpoint):
    expected={(s,b,p) for s in protocol['scene_splits']['test'] for b in c['evaluation_budgets'] for p in policy_names(c)}
    actual=[(r['scene_id'],r['budget'],r['policy']) for r in rows]
    if len(actual)!=len(expected) or set(actual)!=expected:raise ValueError('missing/duplicated locked-test episodes')
    groups={};rng=np.random.default_rng(c['seed']);keys=('mass16','mass32','map_distance','expected_distance','core90_area','core90_covers_truth','spent','score','return_value')
    for budget in c['evaluation_budgets']:
        selected=[r for r in rows if r['budget']==budget];group={}
        for policy in policy_names(c):
            values=[r for r in selected if r['policy']==policy]
            group[policy]={key:float(np.mean([r[key] for r in values])) for key in keys}
            group[policy].update(windows=len(values),recall16=float(np.mean([r['map_distance']<=16 for r in values])),
                recall32=float(np.mean([r['map_distance']<=32 for r in values])),
                recall8=float(np.mean([r['map_distance']<=8 for r in values])),
                median_map_distance=float(np.median([r['map_distance'] for r in values])),
                p90_map_distance=float(np.quantile([r['map_distance'] for r in values],.9)))
            if c.get('environment')=='connected_view':
                for key in ('retained_pixels','measured_pixels','removed_actions','reactivated_actions','final_connected'):
                    group[policy][key]=float(np.mean([r[key] for r in values]))
        paired={};ours={r['scene_id']:r for r in selected if r['policy']=='ppo'}
        for baseline in policy_names(c)[1:]:
            other={r['scene_id']:r for r in selected if r['policy']==baseline}
            if set(ours)!=set(other):raise ValueError('unpaired evaluation scenes')
            differences=np.array([[ours[s][key]-other[s][key] for key in ('mass32','map_distance','score')] for s in sorted(ours)])
            scene_order=sorted(ours);clusters={}
            for j,s in enumerate(scene_order):clusters.setdefault(ours[s]['geometry_id'],[]).append(j)
            blocks=[np.array(v,dtype=int) for v in clusters.values()];boots=[]
            for _ in range(c['bootstrap_repetitions']):
                ix=np.concatenate([blocks[j] for j in rng.integers(len(blocks),size=len(blocks))]);boots.append(differences[ix].mean(0))
            interval=np.quantile(boots,[.025,.975],axis=0) if boots else np.full((2,3),np.nan)
            paired[baseline]={key:dict(mean_change=float(differences[:,j].mean()),ci95=interval[:,j].tolist()) for j,key in enumerate(('mass32','map_distance','score'))}
        groups[str(budget)]=dict(policies=group,paired_change_vs_baseline=paired)
    result=dict(schema='rind-active-rl-evaluation-v1',budget_unit='unique acquired native pixels, initial included',
        groups=groups,implementation_sha256={p.name:sha(p) for p in Path(__file__).parent.glob('*.py')},
        metadata_transport='cpu-gloo-bounded-v1 (distributed); local for one rank',
        policy_checkpoint=checkpoint,bootstrap_unit='exact obstacle geometry group (paired)',
        scenes=len(protocol['scene_splits']['test']),test_geometry_groups=len({r['geometry_id'] for r in rows}),source_epoch=protocol['source_epoch'],
        source_sha256=protocol['source_sha256'],reward=reward_description(c),
        location_entropy_reward=False,source_containing_windows_filtered=False,constant_tiles='neutral evidence; cost counted',
        fusion=protocol['inference_fusion'],environment=c.get('environment','window'),fusion_method=c.get('fusion_method','product'),
        selected_scene_counts={k:len(v) for k,v in protocol['scene_splits'].items()},
        training_scene_coverage=checkpoint.get('training_scene_coverage'),
        tile_size=c['tile_size'],timing='shared locator cache; wall times are not a cold-cache latency benchmark')
    directory=output/'evaluation';write_json(directory/'metrics.json',result)
    write_json(directory/'episodes.json',rows)
    lines=['# 单源主动选窗测试','',f'固定测试场景：{result["scenes"]}；RL best update：{checkpoint["update"]}；冻结Phase1 epoch：{protocol["source_epoch"]}。',
        f'实际训练/验证/测试场景：{result["selected_scene_counts"]}；所选权重的训练覆盖：{result["training_scene_coverage"]}。',
        '','奖励：'+reward_description(c)+'。概率场熵不进入奖励；策略动作熵仅用于PPO探索。',
        '','| 预算 | 策略 | M16 | M32 | MAP距离 | Recall@32 | 90%区域面积 | 真源覆盖率 | 实际像素 |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for budget,v in groups.items():
        for name,m in v['policies'].items():lines.append(f'| {budget} | {name} | {m["mass16"]:.4f} | {m["mass32"]:.4f} | {m["map_distance"]:.1f} | {m["recall32"]:.1%} | {m["core90_area"]:.0f} | {m["core90_covers_truth"]:.1%} | {m["spent"]:.0f} |')
    lines+=['','差值与按几何组配对bootstrap区间见metrics.json。MAP距离越低越好，真源质量/Recall越高越好；区域缩小应结合真源覆盖率解释。',
        '',f'观测方式：{c.get("environment","window")}；每块{c["tile_size"]}×{c["tile_size"]}；融合：{c.get("fusion_method","product")}。',
        '最小值融合取各个有效小窗原始预测的逐点最小值，然后归一化；全亮/全暗块作为中性证据，不参与最小值，但照常收费。它是共识分布，不是精确后验。'
        if c.get('fusion_method')=='minimum' else '融合先把每个有效窗的概率场除以自身峰值，再对不包含该候选位置的窗逐点取最小值并归一化；全亮/全暗块不参与，但照常收费。'
        if c.get('fusion_method')=='peak_minimum' else '融合为去重后的温和乘积近似，共享未知几何导致的证据相关性尚未被完全消除。',
        '包含真源的块可能超出Phase1原训练分布，不做真值筛除。',
        '','这是策略与固定定位/融合系统的对比，不表示所有场景可唯一定位，也不表示已在真实未知场验证。']
    if c.get('environment')=='connected_view':
        lines+=['','## 保留视窗与探索成本','',
            '预算按所有曾经测量的唯一像素计费，删除不退款；概率只融合当前保留的连通块。',
            '','| 预算 | 策略 | 定位误差中位数 | P90误差 | Recall@8 | 保留像素 | 删除次数 | 连通率 |',
            '|---|---|---:|---:|---:|---:|---:|---:|']
        for budget,v in groups.items():
            for name,m in v['policies'].items():lines.append(
                f'| {budget} | {name} | {m["median_map_distance"]:.2f} | {m["p90_map_distance"]:.2f} | '
                f'{m["recall8"]:.1%} | {m["retained_pixels"]:.0f} | {m["removed_actions"]:.1f} | {m["final_connected"]:.1%} |')
    (directory/'report.zh-CN.md').write_text('\n'.join(lines)+'\n')
    links=[f'<li><a href="figures/{p.name}">{p.name}</a></li>' for p in sorted((output/'figures').glob('*'))
           if p.suffix in ('.html','.png')] if (output/'figures').exists() else []
    (output/'index.html').write_text('<meta charset="utf-8"><title>RIND active windows</title><h1>Single-source RL</h1><p><a href="evaluation/report.zh-CN.md">Report</a></p><ul>'+''.join(links)+'</ul>')
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('prepare','train','evaluate','all'))
    parser.add_argument('--config');parser.add_argument('--run-name',default='single_source_rl_v1')
    parser.add_argument('--phase1-run');parser.add_argument('--data-root');parser.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    def scene_count(value):
        if value=='all':return value
        try:count=int(value)
        except ValueError:raise argparse.ArgumentTypeError('scene count must be a positive integer or all')
        if count<1:raise argparse.ArgumentTypeError('scene count must be positive')
        return count
    selection=parser.add_mutually_exclusive_group()
    selection.add_argument('--scene-counts',type=scene_count,nargs=3)
    selection.add_argument('--all-scenes',action='store_true')
    parser.add_argument('--updates',type=int)
    parser.add_argument('--num-envs',type=int);parser.add_argument('--rollout-steps',type=int)
    parser.add_argument('--set',action='append',default=[])
    parser.add_argument('--check-communication',action='store_true',help='test distributed tensor/metadata transport without training or reading data')
    args=parser.parse_args()
    if args.run_name in ('.','..') or not re.fullmatch(r'[A-Za-z0-9_.-]+',args.run_name):parser.error('invalid run name')
    output=PROJECT_ROOT/'outputs/active_rl'/args.run_name
    if args.config is None and (output/'protocol.json').exists():
        base=json.loads((output/'protocol.json').read_text())['config']
        c=load_config(args,base)
    else:
        args.config=args.config or 'configs/active_rl.json';c=load_config(args)
    rank=int(os.environ.get('RANK',0));world=int(os.environ.get('WORLD_SIZE',1));local=int(os.environ.get('LOCAL_RANK',0))
    if args.command=='prepare':
        if args.check_communication:parser.error('use train --check-communication for the communication-only test')
        if world!=1:parser.error('prepare must run in a single process')
        with RunLock(output,'prepare'):prepare(c,output)
        return
    device=torch.device(f'cuda:{local}' if args.device=='cuda' else 'cpu')
    if device.type=='cuda':
        if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable; choose --device cpu explicitly')
        torch.cuda.set_device(device);torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.benchmark=True
    torch.set_num_threads(max(1,c['threads']//world));torch.manual_seed(c['seed'])
    if world>1:
        log(f'RL rank={rank}/{world} initializing model process group ({"NCCL" if device.type=="cuda" else "Gloo"})')
        dist.init_process_group('nccl' if device.type=='cuda' else 'gloo')
    lock=RunLock(output,args.command)
    try:
        if world>1:
            log(f'RL rank={rank}/{world} initializing CPU/Gloo control group')
            initialize_control_group()
        log(f'RL rank={rank}/{world} communication ready | tensors={device.type} | metadata={"CPU/Gloo checked chunks" if world>1 else "local"}')
        if args.check_communication:
            communication_probe(device,rank,world)
            return
        rank_zero_action(lock.acquire,rank,world,'run-lock')
        rank_zero_action(lambda:prepare(c,output),rank,world,'prepare-protocol')
        protocol=json.loads((output/'protocol.json').read_text())
        checkpoint=resume_checkpoint(output)
        settings=torch.load(checkpoint,map_location='cpu',weights_only=True).get('config',{}) if checkpoint else None
        merge_training_limits(c,output,sha(output/'protocol.json'),settings)
        dataset=Phase1Dataset(protocol['data_root'])
        if sha(Path(protocol['data_root'])/'manifest.json')!=protocol['data_manifest_sha256']:raise ValueError('data changed after preparation')
        locator=FrozenLocator(dataset,output/'phase1_frozen.pt',device,tile=c['tile_size'],spacing=c['spacing'],
            chunk=c['candidate_chunk'],batch_size=c['locator_batch_size'],cache_size=c['tile_cache_size'])
        policy=make_policy(c).to(device)
        log(f'environment={c.get("environment","window")} | tile={c["tile_size"]} | fusion={c.get("fusion_method","product")} | rank={rank}/{world} | policy parameters={sum(p.numel() for p in policy.parameters()):,}')
        if args.command in ('train','all'):train(policy,protocol,c,locator,output,rank,world)
        if args.command in ('evaluate','all'):
            metadata=[None]
            def freeze_policy():
                if not (output/'best.pt').is_file():
                    raise FileNotFoundError('best.pt missing; finish the requested training/scene coverage before evaluation')
                raw=(output/'best.pt').read_bytes();fingerprint=hashlib.sha256(raw).hexdigest()
                snapshot=output/'evaluation/policy_snapshots'/(fingerprint+'.pt');snapshot.parent.mkdir(parents=True,exist_ok=True)
                if not snapshot.exists():snapshot.write_bytes(raw)
                metadata[0]=dict(snapshot=str(snapshot),sha256=fingerprint)
            rank_zero_action(freeze_policy,rank,world,'freeze-evaluation-policy')
            checkpoint=broadcast_metadata(metadata[0],rank,world,'evaluation-policy-metadata')
            if sha(checkpoint['snapshot'])!=checkpoint['sha256']:raise ValueError('evaluation policy snapshot changed')
            saved=torch.load(checkpoint['snapshot'],map_location='cpu',weights_only=True)
            checkpoint['update']=saved['update']
            checkpoint['training_scene_coverage']=saved['history'][-1].get('training_scene_coverage')
            if c.get('minimum_scene_visits',0) and (not checkpoint['training_scene_coverage'] or
                    checkpoint['training_scene_coverage']['minimum_completed_visits']<c['minimum_scene_visits']):
                raise RuntimeError('best policy has not met the requested full-scene coverage; resume training first')
            if saved['protocol_sha256']!=sha(output/'protocol.json'):raise ValueError('policy/protocol mismatch')
            policy.load_state_dict(saved['policy']);policy.eval()
            initial=make_policy(c).to(device)
            initial.load_state_dict(torch.load(output/'initial.pt',map_location='cpu',weights_only=True)['policy']);initial.eval()
            if c.get('environment') in ('frontier','connected_view'):
                validation_rows=evaluate_frontier_rows(policy,protocol,c,locator,rank,world,split='validation',full_validation=True)
                def save_validation():
                    write_json(output/'evaluation/validation_final.json',dict(
                        scenes=len(protocol['scene_splits']['validation']),episode_count=len(validation_rows),
                        selection_probe_scenes=min(c['validation_probe_scenes'],len(protocol['scene_splits']['validation'])),
                        policy_checkpoint=checkpoint,selected_using_test=False,
                        mean={k:float(np.mean([r[k] for r in validation_rows])) for k in ('score','mass16','mass32','map_distance','core90_area','core90_covers_truth')},
                        recall32=float(np.mean([r['map_distance']<=32 for r in validation_rows])),episodes=validation_rows))
                rank_zero_action(save_validation,rank,world,'save-final-validation')
            rows=evaluate_rows(policy,protocol,c,locator,rank,world,split='test',baselines=True,initial=initial)
            def save_evaluation():
                for scene in protocol['scene_splits']['test'][:c['plot_scenes']]:
                    for budget in (c.get('plot_budgets') or (c['evaluation_budgets'] if c.get('environment')=='connected_view' else [c['budget']])):
                        for kind in c.get('plot_policies',[p for p in policy_names(c) if p!='initial_policy']):
                            p=initial if kind=='initial_policy' else policy if kind=='ppo' else None
                            seed=int(np.random.SeedSequence([c['seed'],scene,budget,19]).generate_state(1)[0])
                            trace=episode(p,kind,scene,budget,protocol,c,locator,seed,trace=True)
                            save_trace(trace,protocol,c,locator,output)
                result=summarize(rows,c,output,protocol,checkpoint);log(f'RL evaluation saved: {output/"evaluation/report.zh-CN.md"}')
            rank_zero_action(save_evaluation,rank,world,'save-final-evaluation')
    finally:
        try:
            if world>1 and dist.is_initialized():
                try:close_control_group()
                finally:dist.destroy_process_group()
        finally:
            if rank==0:lock.release()


if __name__=='__main__':main()
