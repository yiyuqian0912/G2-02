#!/usr/bin/env python3
"""Frozen learned decomposition -> per-layer locator -> tracks -> active views.

Experimental single-source-PPO transfer to complete square measurements. Each
window is independently decomposed; only unambiguous layer associations receive
minimum fusion. No teacher labels, geometry or true source count enter inference.
"""
import os
os.environ.setdefault('NUMBA_CACHE_DIR','/tmp/rind-active-numba')
os.environ.setdefault('MPLCONFIGDIR','/tmp/rind-active-mpl')
import argparse
import base64
import hashlib
import io
import json
import math
from pathlib import Path
import sys
import time
import zlib
import numpy as np
import torch
from torch.nn import functional as F
from rind_assets_decomposition import _modules,load_decomposer,infer_decomposition,sha256_file
from rind_assets_localization import load_locator,predict_layers
from export_server_sample import checkpoint_path,choose_device

PROJECT=Path(__file__).resolve().parents[1]


def connected(mask):
    cells=set(map(tuple,np.argwhere(mask)))
    if not cells:return False
    stack=[next(iter(cells))];seen=set(stack)
    while stack:
        r,c=stack.pop()
        for q in ((r-1,c),(r+1,c),(r,c-1),(r,c+1)):
            if q in cells and q not in seen:seen.add(q);stack.append(q)
    return seen==cells


def tiles(window,n,tile=16):
    x,y,size=map(int,window)
    if x<0 or y<0 or size<=0 or x+size>n*tile or y+size>n*tile or any(v%tile for v in (x,y,size)):
        raise ValueError('Window must be an aligned square inside the scene')
    m=np.zeros((n,n),bool)
    m[y//tile:(y+size)//tile,x//tile:(x+size)//tile]=True
    return m


def union(frames,active,n):
    out=np.zeros((n,n),bool)
    for i in active:out|=tiles(frames[i]['window'],n)
    return out


def proposals(frames,active,measured,patch,budget,spent):
    n=len(measured);kept=union(frames,active,n);border=kept.copy()
    border[1:]|=kept[:-1];border[:-1]|=kept[1:];border[:,1:]|=kept[:,:-1];border[:,:-1]|=kept[:,1:]
    known={tuple(f['window']):i for i,f in enumerate(frames)};out=[dict(kind='stop',window=None,cost=0)]
    for y in range(0,n*16,patch):
        for x in range(0,n*16,patch):
            w=(x,y,patch);mask=tiles(w,n);old=known.get(w)
            if old in active or not (mask&border).any():continue
            cost=int((mask&~measured).sum())*256
            if spent+cost>budget or (cost==0 and old is None):continue
            out.append(dict(kind='add',window=list(w),cost=cost,frame=old))
    if len(active)>1:
        for i in sorted(active):
            if connected(union(frames,active-{i},n)):out.append(dict(kind='remove',window=frames[i]['window'],cost=0,frame=i))
    return out


def policy_state(policy,config,response,measured,kept,probability,entropy,current,budget,spent,step,max_steps):
    """Measured tensors only. No dataset, geometry or truth arguments."""
    n=len(measured);device=response.device;world=response.shape[0]
    coarse=F.avg_pool2d(response[None,None],16)[0,0]
    coarse=coarse/response.max().clamp_min(1e-12)
    grid=int(math.isqrt(len(probability)));p=F.adaptive_avg_pool2d(probability.reshape(1,1,grid,grid),(n,n))[0,0]*(grid/n)**2
    logp=(p.clamp_min(1e-30).log()+math.log(n*n)).clamp(-20,20)/20
    u=torch.tensor(measured,device=device,dtype=torch.float32);a=torch.tensor(kept,device=device,dtype=torch.float32)
    recent=torch.zeros_like(a);recent[min(n-1,current[1]//16),min(n-1,current[0]//16)]=1
    axis=(torch.arange(n,device=device)+.5)/n*2-1;yy,xx=torch.meshgrid(axis,axis,indexing='ij')
    if config['environment']=='connected_view':
        image=torch.stack((coarse,u,a,logp.float(),entropy,recent,xx,yy))[None]
        scalar=[(budget-spent)/budget,spent/budget,step/max_steps,float(a.sum())*256/budget,
                budget/world**2,float((entropy<1).logical_and(a.bool()).sum())/max(1,float(a.sum())),current[0]/world,current[1]/world]
        size=1+2*n*n
    else:
        image=torch.stack((coarse,u,logp.float(),recent,xx,yy))[None]
        scalar=[(budget-spent)/budget,spent/budget,step/max_steps,current[0]/world,current[1]/world,16/world]
        size=1+n*n
    legal=torch.ones(1,size,device=device,dtype=torch.bool)
    with torch.inference_mode():d,_=policy(image,torch.tensor([scalar],device=device,dtype=torch.float32),torch.empty(1,0,7,device=device),legal)
    return d.logits[0].cpu().numpy()


def choose_action(actions,kind,rng,logits,n,seed):
    if kind in ('random','compact'):
        valid=[i for i,a in enumerate(actions) if a['kind']=='add' and a['cost']>0]
        if not valid:return 0
        if kind=='random':return int(rng.choice(valid))
        return min(valid,key=lambda i:((actions[i]['window'][0]-seed[0])**2+(actions[i]['window'][1]-seed[1])**2,i))
    if kind=='random_edit':return int(rng.integers(len(actions)))
    scores=[float(logits[0])]
    for a in actions[1:]:
        x,y,size=a['window'];offset=1+(n*n if a['kind']=='remove' else 0)
        if offset+n*n>len(logits):scores.append(-math.inf);continue
        field=logits[offset:offset+n*n].reshape(n,n)
        scores.append(float(field[y//16:(y+size)//16,x//16:(x+size)//16].mean()))
    return int(np.argmax(scores))


def track_metrics(probabilities,xy,truth,assignment,world):
    """Privileged evaluation only, called after acquisition/decision."""
    count=0 if probabilities is None else len(probabilities);k=len(truth);s=max(count,k)
    if not count:return dict(track_count=0,source_count=k,map_coordinates=[],matched_map_distances=[math.sqrt(2)*world]*k,
        mean_matched_map_distance=math.sqrt(2)*world,recall8=0.,recall16=0.,recall32=0.,precision32=0.,all_sources_within32=False,exact_count_and_all_within32=False)
    maps=xy[probabilities.argmax(1)]
    distances=torch.cdist(torch.tensor(truth,device=xy.device,dtype=xy.dtype),maps)
    cost=torch.full((1,s,s),math.sqrt(2)*world,device=xy.device,dtype=xy.dtype);cost[0,:k,:count]=distances
    mapping=assignment(cost)[0,:k];errors=[float(distances[i,j]) if j<count else math.sqrt(2)*world for i,j in enumerate(mapping)]
    correct=sum(x<=32 for x in errors)
    return dict(track_count=count,source_count=k,map_coordinates=maps.cpu().tolist(),matched_map_distances=errors,
                mean_matched_map_distance=float(np.mean(errors)),recall8=sum(x<=8 for x in errors)/k,recall16=sum(x<=16 for x in errors)/k,recall32=correct/k,precision32=correct/count,
                all_sources_within32=correct==k,exact_count_and_all_within32=correct==k and count==k)


def run_episode(args,dataset,policy,config,decomposer,locator,locator_meta,xy,assignment,kind,budget,initial):
    from rind_phase1.active_rl.contribution_tracks import ContributionTracks
    from rind_phase1.active_rl.field_fusion import HypothesisTracks,inside_box
    beta=getattr(args,'consistency_threshold',None)
    device=xy.device;world=int(dataset.manifest['global_size']);n=world//16
    response=torch.zeros(world,world,device=device);measured=np.zeros((n,n),bool);frames=[];active=set();spent=0
    entropy=torch.ones(n,n,device=device);rng=np.random.default_rng(args.seed+budget)
    directory=args.output/f'{kind}_budget{budget}';directory.mkdir(parents=True,exist_ok=True)
    if (directory/'metadata.json').exists():
        previous=json.loads((directory/'metadata.json').read_text())
        if previous.get('experiment_contract')!=args.experiment_contract:raise ValueError('Existing episode inputs differ; choose a different --output')
        if (directory/'trajectory.npz').is_file() and (directory/'index.html').is_file():
            print('Reusing completed episode:',directory,flush=True);return previous
    def acquire(window):
        nonlocal spent
        started=time.perf_counter()
        print(f'[{kind} budget={budget}] acquire {list(window)} | spent={spent}',flush=True)
        mask=tiles(window,n);cost=int((mask&~measured).sum())*256
        if spent+cost>budget:raise ValueError('Acquisition exceeds unique-pixel budget')
        x,y,size=window
        observed=dataset.get_region(args.scene,x,y,size)['response']
        # Hidden geometry never enters either neural encoder. Both selected
        # checkpoints must be geometry-blind; obstacle zeros are in measured y.
        no_geometry=np.zeros((size,size),bool)
        informative=None
        if np.max(observed)-np.min(observed)<=1e-12:
            result=None;status='constant_neutral';fields=None
        else:
            result=infer_decomposition(args.decomposer,observed,no_geometry,np.array(window),device=str(device),loaded=decomposer)
            status=result['metadata']['status'];fields=None
            count=len(result['arrays']['masks'])
            if status=='accepted' and count>0 and (beta is not None or count<=args.max_tracks):
                masks=result['arrays']['masks'];informative=masks.max((1,2))!=masks.min((1,2))
                fields=torch.full((count,len(xy)),1/len(xy),device=device,dtype=torch.float64)
                if informative.any():
                    prediction=predict_layers(locator,masks[informative],no_geometry,np.array(window),xy.cpu().numpy(),chunk=args.chunk)
                    fields[torch.tensor(informative,device=device)]=torch.tensor(prediction['probability'],device=device,dtype=torch.float64)
            elif status=='accepted':status='layer_capacity_unresolved'
        response[y:y+size,x:x+size]=torch.tensor(observed,dtype=torch.float32,device=device)
        measured[:]|=mask;spent+=cost
        index=len(frames);active.add(index)
        arrays={'response':observed,'window':np.array(window)}
        if result is not None:arrays.update(result['arrays'])
        if fields is not None:
            arrays['position_probabilities']=fields.cpu().numpy();arrays['position_informative']=informative
        np.savez_compressed(directory/f'window_{index:03d}.npz',**arrays)
        frame=dict(window=list(window),status=status,fields=fields,informative=informative,
                   masks=None if result is None else result['arrays']['masks'],
                   strengths=None if result is None else result['arrays']['strengths'],
                   metadata=None if result is None else result['metadata'])
        frames.append(frame)
        if fields is not None:
            h=(-(fields*fields.clamp_min(1e-300).log()).sum(1)/math.log(len(xy))).mean()
            entropy[y//16:(y+size)//16,x//16:(x+size)//16]=h.float()
        print(f'[{kind} budget={budget}] window={index} {status} | layers={0 if fields is None else len(fields)} | spent={spent} | {time.perf_counter()-started:.2f}s',flush=True)
        return cost
    def rebuild():
        # The methodology rule needs its threshold; without one, the earlier rule stays reproducible.
        tracks=(HypothesisTracks(beta) if beta is not None else
                ContributionTracks(assignment,maximum=args.max_tracks,min_overlap=args.association_overlap,margin=args.association_margin))
        for index in sorted(active):
            if frames[index]['fields'] is not None:
                x,y,size=frames[index]['window']
                extra=(inside_box(xy,(x,y),size),) if beta is not None else ()
                for event in tracks.update(frames[index]['fields'],frames[index]['informative'],*extra):event['frame']=index
        return tracks
    acquire(initial);history=[];beliefs=[];coverage=[];kept_history=[];track_history=[]
    current=initial;reason='max_steps';latest_action='initial'
    for step in range(args.max_steps+1):
        tracks=rebuild();belief=tracks.combined(len(xy),device);kept=union(frames,active,n)
        assert connected(kept) and not (kept&~measured).any() and spent==int(measured.sum())*256
        # Evaluation labels are read only after state construction, never
        # passed to policy, decomposition, association or stopping rules.
        truth=dataset.get_source_params(args.scene)[:,:2]
        metric=track_metrics(tracks.probabilities(),xy,truth,assignment,world)
        history.append(dict(step=step,action=latest_action,window=list(current),spent=spent,retained_pixels=int(kept.sum())*256,
                            active_frames=sorted(active),ambiguous_fields=len(tracks.ambiguous),association_events=tracks.events,**metric))
        beliefs.append(belief.cpu().numpy());coverage.append(measured.copy());kept_history.append(kept)
        p=tracks.probabilities()
        track_history.append(np.zeros((0,len(xy))) if p is None else p.cpu().numpy())
        if step==args.max_steps:break
        actions=proposals(frames,active,measured,args.patch_size,budget,spent)
        logits=policy_state(policy,config,response,measured,kept,belief,entropy,current,budget,spent,step,args.max_steps) if kind=='ppo' else None
        choice=choose_action(actions,kind,rng,logits,n,initial);action=actions[choice]
        if action['kind']=='stop':reason='policy_stop' if choice==0 and len(actions)>1 else 'no_legal_acquisition';break
        current=action['window'];latest_action=action['kind']
        if action['kind']=='remove':active.remove(action['frame'])
        elif action['frame'] is not None:active.add(action['frame']);latest_action='reactivate'
        else:acquire(current)
    width=max([args.max_tracks]+[len(p) for p in track_history])
    track_history=[np.pad(p,((0,width-len(p)),(0,0))) for p in track_history]
    # Ensure metadata decisions are independent of truth-based convergence.
    metadata=dict(scene=args.scene,view=args.view,policy=kind,budget=budget,reason=reason,history=history,
        experiment_contract=args.experiment_contract,
        world=world,grid=int(math.isqrt(len(xy))),tile=16,patch_size=args.patch_size,initial_window=initial,
        source_positions_evaluation_only=truth.tolist(),
        mode='experimental single-source PPO transfer; macro square observations; no retraining',
        action_scoring='mean existing per16tile actor logits over proposed full square; removal similarly pooled',
        association=(dict(rule='mutually unique consistency c(P,P\')>=threshold; ambiguous=no veto',threshold=beta) if beta is not None else
            dict(rule='one-to-one maximum Bhattacharyya overlap; mutual margin; ambiguous=no veto',threshold=args.association_overlap,margin=args.association_margin,maximum=args.max_tracks)),
        fusion=('minimum of peak-normalized fields over windows that do not contain the candidate, inside uniquely associated hypotheses; maximum summary across hypotheses and ambiguous fields'
            if beta is not None else 'minimum of RAW normalized fields inside uniquely associated tracks, maximum summary across contributions/unresolved fields'),
        fusion_conflicts=tracks.conflicts() if beta is not None else None,
        frame_statuses=[dict(index=i,window=f['window'],status=f['status'],position_informative=None if f['informative'] is None else f['informative'].tolist(),decomposition=f['metadata']) for i,f in enumerate(frames)],
        initial_selection='requested actual dataset window; illustrative transfer, not a population estimate',
        policy_input_adapter='observed additive response normalized by largest measured value; 16px pooling; no hidden data',
        benchmark_controls='same initial view/budget/simulator; random and compact append-only, random_edit shares add/remove/stop set',
        final_association_events=tracks.events,locator=locator_meta,
        decomposition_checkpoint_sha256=decomposer['sha256'],policy_checkpoint_sha256=args.policy_sha,
        limitations=['Transferred policy uses a different observation/action distribution; not validated multisource RL',
                     'Association is heuristic; ambiguity retained, not guaranteed true source identity',
                     'Constant individual layers have unknown uniform location, never veto another track; count and localized-track count can differ',
                     'Fully observed square windows only; unobserved pixels are never inserted as zero observations',
                     'Source-containing/constant/all-positive active windows are not filtered using truth; static training distribution differs',
                     'Illustrative scene selection and no independent cross-dataset geometry audit; not a held-out benchmark'])
    np.savez_compressed(directory/'trajectory.npz',probability=np.stack(beliefs),track_probability=np.stack(track_history),candidate_xy=xy.cpu().numpy(),coverage=np.stack(coverage),retained=np.stack(kept_history),observed_response=response.cpu().numpy(),final_tracks=np.empty((0,len(xy))) if tracks.probabilities() is None else tracks.probabilities().cpu().numpy())
    save_view(directory,metadata,np.stack(beliefs),np.stack(coverage),np.stack(kept_history),response.cpu().numpy(),np.stack(track_history),frames)
    temporary=directory/'metadata.tmp';temporary.write_text(json.dumps(metadata,indent=2,allow_nan=False)+'\n');temporary.replace(directory/'metadata.json')
    print(kind,budget,'final',history[-1],flush=True)
    return metadata


def save_view(directory,metadata,fields,coverage,retained,response,track_fields,frames):
    if fields.shape!=(len(metadata['history']),metadata['grid']**2):raise ValueError('Viewer grid/history mismatch')
    # Lossless compression keeps long eight-track HTML trajectories practical.
    def packed(a,dtype):return base64.b64encode(zlib.compress(np.asarray(a,dtype=dtype).tobytes(),6)).decode()
    d=dict(metadata,fields=packed(fields,'<f4'),tracks=packed(track_fields,'<f4'),maximum_tracks=track_fields.shape[1],
           coverage=packed(coverage,'u1'),retained=packed(retained,'u1'),response=packed(response,'<f4'),
           frames=[dict(window=f['window'],status=f['status'],strengths=[] if f['strengths'] is None else f['strengths'].tolist(),
                        masks=None if f['masks'] is None else packed(f['masks'],'u1')) for f in frames])
    page='''<!doctype html><meta charset="utf-8"><title>RIND 多源主动观测</title>
<style>body{font:16px system-ui;background:#edf2f6;margin:24px;color:#17334a}.panels{display:flex;gap:20px;flex-wrap:wrap}section{background:white;padding:16px;flex:1;min-width:260px}canvas{width:100%;image-rendering:pixelated}input[type=range]{width:45%}p{line-height:1.7}select{padding:6px}</style>
<h1>学生分层 → 单层定位 → 跨窗关联 → 主动观测</h1><p>迁移实验，不能预先宣称收敛。灰色为尚未测量；青色为当前保留观测区域。真源只用于离线标注与误差计算。</p>
<button id="play">播放</button> <input id="step" type="range" min="0" value="0"> <label><input id="truth" type="checkbox">显示真源</label> <label><input id="log" type="checkbox">对数色阶</label>
<div class="panels"><section><h2>已观测响应 / 保留区域</h2><canvas id="obs" width="512" height="512"></canvas></section><section><h2>位置场</h2><select id="track"><option value="-1">所有贡献汇总（非联合后验）</option></select><canvas id="field" width="512" height="512"></canvas><div style="height:9px;background:linear-gradient(to right,#000004,#420a68,#932667,#dd513a,#fca50a,#fcffa4)"></div><small id="scale"></small></section><section><h2>当前保留视窗的学生分层</h2><select id="window"></select> <select id="layer"></select><canvas id="mask" width="512" height="512"></canvas><p id="maskinfo"></p></section></div><p id="status">正在解压轨迹…</p><section><h2>匹配真源的平均 MAP 误差（仅离线诊断，越低越好）</h2><canvas id="curve" width="1200" height="220" style="max-height:220px"></canvas><p>横轴为动作步数，纵轴为像素距离；缺失贡献按场景对角线处罚。细竖线为当前步。误差上升时，即使位置场更尖，也不能解释为定位改善。</p></section>
<script id="data" type="application/json">PAYLOAD</script><script>
(async()=>{const d=JSON.parse(document.getElementById('data').textContent),$=x=>document.getElementById(x);async function decode(s,T){let b=Uint8Array.from(atob(s),c=>c.charCodeAt(0));let raw=await new Response(new Blob([b]).stream().pipeThrough(new DecompressionStream('deflate'))).arrayBuffer();return new T(raw)}
const [f,tracks,u,a,y]=await Promise.all([decode(d.fields,Float32Array),decode(d.tracks,Float32Array),decode(d.coverage,Uint8Array),decode(d.retained,Uint8Array),decode(d.response,Float32Array)]);const N=d.grid*d.grid,n=d.world/16;let timer=null;
for(let i=0;i<d.maximum_tracks;i++)$('track').add(new Option('关联贡献轨迹 '+(i+1),i));
const masks=await Promise.all(d.frames.map(x=>x.masks?decode(x.masks,Uint8Array):null));
$('step').max=d.history.length-1;let responseMax=0;for(let v of y)responseMax=Math.max(responseMax,v);const palette=[[0,0,4],[66,10,104],[147,38,103],[221,81,58],[252,165,10],[252,255,164]];function color(v){v=Math.max(0,Math.min(1,v));let z=v*5,i=Math.min(4,Math.floor(z)),f=z-i;return palette[i].map((a,k)=>Math.round(a*(1-f)+palette[i+1][k]*f))}
function marker(ctx){if(!$('truth').checked)return;ctx.strokeStyle='#13e84a';for(const [x,y]of d.source_positions_evaluation_only){let X=x/d.world*512,Y=y/d.world*512;ctx.beginPath();ctx.moveTo(X-5,Y);ctx.lineTo(X+5,Y);ctx.moveTo(X,Y-5);ctx.lineTo(X,Y+5);ctx.stroke()}}
function draw(){let k=+$('step').value,r=d.history[k],ctx=$('obs').getContext('2d'),small=document.createElement('canvas');small.width=small.height=d.world;let q=small.getContext('2d'),im=q.createImageData(d.world,d.world);for(let yy=0;yy<d.world;yy++)for(let xx=0;xx<d.world;xx++){let t=Math.floor(yy/16)*n+Math.floor(xx/16),v=y[yy*d.world+xx]/(responseMax||1),rgb=u[k*n*n+t]?color(v):[185,199,212];if(u[k*n*n+t]&&!a[k*n*n+t])rgb=rgb.map(v=>Math.round(.25*v+170));im.data.set([...rgb,255],4*(yy*d.world+xx))}q.putImageData(im,0,0);ctx.imageSmoothingEnabled=false;ctx.drawImage(small,0,0,512,512);ctx.strokeStyle='#00bacc';ctx.lineWidth=.4;for(let t=0;t<n*n;t++)if(a[k*n*n+t])ctx.strokeRect(t%n*512/n,Math.floor(t/n)*512/n,512/n,512/n);marker(ctx);
let track=+$('track').value,chosen=track<0?f.subarray(k*N,(k+1)*N):tracks.subarray((k*d.maximum_tracks+track)*N,(k*d.maximum_tracks+track+1)*N);let mx=0;for(let v of chosen)mx=Math.max(mx,v);let c=$('field').getContext('2d');small.width=small.height=d.grid;q=small.getContext('2d');im=q.createImageData(d.grid,d.grid);for(let i=0;i<N;i++){let v=chosen[i]/(mx||1);if($('log').checked)v=Math.log1p(999*v)/Math.log(1000);im.data.set([...color(v),255],4*i)}q.putImageData(im,0,0);c.imageSmoothingEnabled=false;c.drawImage(small,0,0,512,512);marker(c);$('scale').textContent='0 → '+mx.toPrecision(4)+'（候选点概率质量；零场表示该轨迹尚未建立）';
let previous=$('window').value;$('window').replaceChildren();for(let i of r.active_frames)$('window').add(new Option('视窗 '+i+' · '+d.frames[i].window.join(','),i));if(previous!==''&&r.active_frames.includes(+previous))$('window').value=previous;else $('window').value=r.active_frames.at(-1);drawLayer();
$('status').textContent=`Scene ${d.scene} · ${d.policy} · 步骤${k} · ${r.action} · 累计像素${r.spent}/${d.budget} · 保留${r.retained_pixels} · 贡献轨迹${r.track_count} · 歧义字段${r.ambiguous_fields} · 真源Recall@32=${(100*r.recall32).toFixed(1)}% · 匹配误差(px)：${r.matched_map_distances.map(v=>v.toFixed(1)).join(', ')}。以上真源指标仅离线评价。位置场色条按当前面板最大值缩放，仅便于观察形状；原始归一化概率保存在 NPZ。`;
let chart=$('curve').getContext('2d'),top=Math.max(32,...d.history.map(h=>h.mean_matched_map_distance)),W=1120,H=160;chart.clearRect(0,0,1200,220);chart.strokeStyle='#9aaab7';chart.strokeRect(60,15,W,H);chart.fillStyle='#17334a';chart.fillText(top.toFixed(0)+' px',5,25);chart.fillText('0',35,175);chart.strokeStyle='#246b94';chart.lineWidth=2;chart.beginPath();d.history.forEach((h,i)=>{let x=60+i/Math.max(1,d.history.length-1)*W,y=15+(1-h.mean_matched_map_distance/top)*H;if(i)chart.lineTo(x,y);else chart.moveTo(x,y)});chart.stroke();chart.strokeStyle='#f06b35';chart.lineWidth=1;chart.beginPath();let X=60+k/Math.max(1,d.history.length-1)*W;chart.moveTo(X,15);chart.lineTo(X,175);chart.stroke();chart.fillText('step 0',60,203);chart.fillText('step '+(d.history.length-1),1110,203)}
function drawLayer(){let idx=+$('window').value,frame=d.frames[idx],sel=$('layer'),old=sel.value;sel.replaceChildren();sel.add(new Option('原始测量响应',-1));for(let i=0;i<frame.strengths.length;i++)sel.add(new Option('学生层 '+(i+1)+' · 强度 '+frame.strengths[i].toFixed(4),i));if(old!==''&&+old>=-1&&+old<frame.strengths.length)sel.value=old;else sel.value='-1';let L=frame.window[2],layer=+sel.value,small=document.createElement('canvas');small.width=small.height=L;let q=small.getContext('2d'),im=q.createImageData(L,L);for(let j=0;j<L;j++)for(let i=0;i<L;i++){let rgb;if(layer<0)rgb=color(y[(frame.window[1]+j)*d.world+frame.window[0]+i]/(responseMax||1));else{let value=masks[idx][layer*L*L+j*L+i];rgb=[255*value,255*value,255*value]}im.data.set([...rgb,255],4*(j*L+i))}q.putImageData(im,0,0);let ctx=$('mask').getContext('2d');ctx.imageSmoothingEnabled=false;ctx.drawImage(small,0,0,512,512);$('maskinfo').textContent=frame.status+' · 仅 accepted 层参与定位；层编号为本视窗学生原始次序，不代表跨窗真实源编号。'}
$('step').oninput=draw;$('truth').onchange=draw;$('log').onchange=draw;$('track').onchange=draw;$('window').onchange=drawLayer;$('layer').onchange=drawLayer;$('play').onclick=()=>{if(timer){clearInterval(timer);timer=null;return}if(+$('step').value===+$('step').max)$('step').value=0;timer=setInterval(()=>{if(+$('step').value>=+$('step').max){clearInterval(timer);timer=null;return}$('step').value=+$('step').value+1;draw()},350)};draw();})().catch(e=>document.getElementById('status').textContent='载入失败：'+e.message+'。请使用支持 DecompressionStream 的 Chrome/Safari。');</script>'''
    (directory/'index.html').write_text(page.replace('PAYLOAD',json.dumps(d,separators=(',',':'),allow_nan=False)))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--policy-run',type=Path,default=PROJECT/'outputs/active_rl/single_source_rl_connected_view_full')
    parser.add_argument('--phase2-root',type=Path,default=PROJECT.parent/'Phase2_Multi_Source/outputs/masks_implicit_v6_best16')
    parser.add_argument('--decomposer',type=Path);parser.add_argument('--data-root',type=Path)
    parser.add_argument('--scene',type=int,default=3017);parser.add_argument('--view',type=int,default=12)
    parser.add_argument('--budgets',type=int,nargs='+',default=[16384,65536,262144])
    parser.add_argument('--policies',nargs='+',choices=('ppo','random','compact','random_edit'),default=['ppo','random','compact','random_edit'])
    parser.add_argument('--patch-size',type=int,choices=(64,128),default=64)
    parser.add_argument('--max-steps',type=int,default=256);parser.add_argument('--max-tracks',type=int,default=8)
    parser.add_argument('--association-overlap',type=float,default=.5);parser.add_argument('--association-margin',type=float,default=.05)
    parser.add_argument('--consistency-threshold',type=float,help='beta of the methodology association/fusion; omit for the earlier Bhattacharyya rule')
    parser.add_argument('--chunk',type=int,default=256);parser.add_argument('--seed',type=int,default=20261113)
    parser.add_argument('--device',default='auto');parser.add_argument('--output',type=Path)
    args=parser.parse_args();_modules()
    from dataset_update import open_dataset
    from decomposition_model import exact_batched_assignment
    from rind_phase1.active_rl.frontier import make_policy
    from rind_phase1.sampling import grid_coordinates,require_resolved_sampling
    args.device=choose_device(args.device);device=torch.device(args.device)
    if device.type=='cuda':
        torch.cuda.set_device(device);torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.benchmark=True
    torch.manual_seed(args.seed)
    args.decomposer=checkpoint_path(args.phase2_root,args.decomposer)
    decomposer=load_decomposer(args.decomposer,args.device)
    if decomposer['saved']['config']['model'].get('use_local_obstacle'):raise ValueError('Requires geometry-blind decomposer')
    data_root=args.data_root or Path(decomposer['saved']['config']['data_root'])
    if not data_root.is_absolute():data_root=PROJECT.parent/'Phase2_Multi_Source'/data_root
    dataset=open_dataset(data_root)
    protocol=json.loads((args.policy_run/'protocol.json').read_text());config=protocol['config']
    if config.get('environment')!='connected_view' or config['tile_size']!=16:raise ValueError('Requires the connected-view 16px PPO checkpoint')
    model_file=args.policy_run/'phase1_frozen.pt'
    if sha256_file(model_file)!=protocol['snapshot_sha256']:raise ValueError('Frozen locator changed')
    locator,_,meta=load_locator(model_file,args.device)
    if locator.use_obstacle or locator.use_scene_geometry or locator.normalization_support!='world':raise ValueError('Requires geometry-blind world-normalized locator')
    if int(locator.coordinate_scale)!=int(dataset.manifest['global_size']):raise ValueError('Locator/dataset world size mismatch')
    require_resolved_sampling(dataset.manifest['global_size'],config['spacing'],locator.xy.frequencies)
    policy_raw=(args.policy_run/'best.pt').read_bytes()
    saved=torch.load(io.BytesIO(policy_raw),map_location='cpu',weights_only=True)
    if saved['protocol_sha256']!=sha256_file(args.policy_run/'protocol.json'):raise ValueError('PPO protocol mismatch')
    policy=make_policy(config).to(device);policy.load_state_dict(saved['policy']);policy.eval().requires_grad_(False)
    args.policy_sha=hashlib.sha256(policy_raw).hexdigest()
    initial=list(map(int,dataset.get_scene(args.scene)['local_views'][args.view]))
    if initial[2] not in (64,128):raise ValueError('Choose a complete64/128 initial view')
    if any(b<initial[2]**2 or b>dataset.manifest['global_size']**2 or b%256 for b in args.budgets):raise ValueError('Invalid budget for initial view; use multiples of256')
    if args.consistency_threshold is not None and not 0<args.consistency_threshold<=1:raise ValueError('Invalid consistency threshold')
    if args.max_steps<1 or args.chunk<1:raise ValueError('Invalid step/chunk size')
    if len(set(args.budgets))!=len(args.budgets) or len(set(args.policies))!=len(args.policies):raise ValueError('Duplicate budget/policy')
    if not 1<=args.max_tracks<=8:raise ValueError('Prototype supports1..8track capacity; never reads true K')
    coords,_=grid_coordinates(dataset.manifest['global_size'],config['spacing']);xy=torch.tensor(coords,device=device,dtype=torch.float64)
    args.output=(args.output or PROJECT/f'outputs/multisource_active_scene{args.scene}_view{args.view}').resolve();args.output.mkdir(parents=True,exist_ok=True)
    snapshot=args.output/f'policy_{args.policy_sha}.pt'
    if not snapshot.exists():snapshot.write_bytes(policy_raw)
    del saved,policy_raw
    args.experiment_contract=dict(policy=args.policy_sha,decomposer=decomposer['sha256'],locator=meta['sha256'],
        dataset_manifest=hashlib.sha256(json.dumps(dataset.manifest,sort_keys=True).encode()).hexdigest(),
        scene=args.scene,view=args.view,initial=initial,patch=args.patch_size,spacing=config['spacing'],
        max_steps=args.max_steps,max_tracks=args.max_tracks,chunk=args.chunk,seed=args.seed,
        association_overlap=args.association_overlap,association_margin=args.association_margin,
        consistency_threshold=args.consistency_threshold,
        code_sha256={str(p.relative_to(PROJECT.parent)):sha256_file(p) for p in
            [Path(__file__),PROJECT/'src/rind_phase1/active_rl/contribution_tracks.py',PROJECT/'src/rind_phase1/active_rl/field_fusion.py',PROJECT/'scripts/rind_assets_decomposition.py',
             PROJECT/'scripts/rind_assets_localization.py',*(PROJECT/'src/rind_phase1').glob('*.py'),
             *(PROJECT.parent/'Phase2_Multi_Source/research/implicit_slots').glob('*.py')]})
    from rind_phase1.active_rl.runtime import RunLock
    rows=[]
    with RunLock(args.output,'multisource-frozen-chain'):
        for budget in args.budgets:
            for kind in args.policies:rows.append(run_episode(args,dataset,policy,config,decomposer,locator,meta,xy,exact_batched_assignment,kind,budget,initial))
    (args.output/'summary.json').write_text(json.dumps([dict(policy=r['policy'],budget=r['budget'],reason=r['reason'],initial=r['history'][0],final=r['history'][-1]) for r in rows],indent=2)+'\n')
    table=''.join(f'<tr><td><a href="{r["policy"]}_budget{r["budget"]}/index.html">{r["policy"]}</a></td><td>{r["budget"]}</td><td>{r["history"][-1]["spent"]}</td><td>{r["history"][0]["mean_matched_map_distance"]:.1f}</td><td>{r["history"][-1]["mean_matched_map_distance"]:.1f}</td><td>{r["history"][-1]["recall32"]:.1%}</td><td>{r["history"][-1]["track_count"]}</td><td>{r["reason"]}</td></tr>' for r in rows)
    (args.output/'index.html').write_text('<meta charset="utf-8"><style>body{font:16px system-ui;padding:24px}td,th{padding:10px;border:1px solid #ddd}table{border-collapse:collapse}</style><h1>RIND 多源迁移实验</h1><p>真实冻结模型；未重训策略。不同预算、相同起点和观测接口；这是个案，不预先宣称收敛。点击策略查看逐步播放。</p><table><tr><th>策略</th><th>预算</th><th>实际花费</th><th>初始误差(px)</th><th>最终误差(px)</th><th>Recall@32</th><th>轨迹数</th><th>停止原因</th></tr>'+table+'</table>')
    print('Visualization:',args.output/'index.html')


if __name__=='__main__':main()
