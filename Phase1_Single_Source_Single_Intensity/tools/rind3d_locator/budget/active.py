"""Connected, equally budgeted acquisitions. No privileged data enters action features."""
import numpy as np
import torch
from torch import nn

from scene import ZONE,UNIT,RES,GRID,observed,layer_features
from window_data import boundary
from peeling import RunGraph, peel_window
from metrics import local_ball
from student import full_logmass


DEFAULT_BUDGETS = (5,10,15)
FIXED_SIDE = 544


def voxel_budget(percent):
    """Count full acquisition tiles; keep the registered 15% fixed-window control exact."""
    if percent not in DEFAULT_BUDGETS:
        raise ValueError(f'unsupported world-volume budget: {percent}')
    if percent==15:
        return FIXED_SIDE**3
    return ((RES//UNIT)**3*percent//100)*UNIT**3


def batch_fields(locator,features,origin,side,device):
    o=torch.as_tensor(origin,device=device).expand(len(features),3)
    s=torch.full((len(features),),side,device=device,dtype=torch.long)
    with torch.autocast(device.type,dtype=torch.bfloat16,enabled=device.type=='cuda' and torch.cuda.is_bf16_supported()):
        out=locator(features,o,s)
    # Embeddings encode the actual window; global legal support uses the a priori source-free zone.
    return full_logmass(locator,out,torch.zeros_like(o),torch.full_like(s,ZONE)).exp()


def field(locator,features,origin,side,device):
    return batch_fields(locator,features[None],origin,side,device)[0]


def prior(device):
    p=torch.ones((GRID,)*3,device=device)
    p[:ZONE//8,:ZONE//8,:ZONE//8]=0
    return p.flatten()/p.sum()


class Tracks:
    def __init__(self,base,beta):
        self.base,self.beta=base,beta
        self.hyp=[];self.ambiguous_max=None

    def update(self,fields):
        new=[f/f.max() for f in fields]
        if not new:return
        if not self.hyp:
            self.hyp=new
            return
        scores=torch.stack([torch.stack([torch.minimum(a,b).amax() for b in self.hyp]) for a in new])
        match=scores.ge(self.beta).cpu().numpy()
        for a,row in zip(new,match):
            ids=np.flatnonzero(row)
            if not len(ids):
                self.hyp.append(a)
            elif len(ids)==1 and match[:,ids[0]].sum()==1:
                # Store the raw consensus of peak-normalised individual fields; never re-peak the history.
                h=ids[0];self.hyp[h]=torch.minimum(self.hyp[h],a)
            else:
                mass=a/a.sum()
                self.ambiguous_max=mass if self.ambiguous_max is None else torch.maximum(self.ambiguous_max,mass)

    def summary(self):
        out=self.ambiguous_max
        for h in self.hyp:
            p=h/h.sum()
            out=p if out is None else torch.maximum(out,p)
        return self.base if out is None else out/out.sum()


def locate_layers(locator, result, solid, origin, device):
    return locate_masks(locator,result.graph,(result.masks[i] for i in result.locator_indices),
                        solid,origin,device)


def locate_masks(locator, graph, masks, solid, origin, device):
    from itertools import islice
    fields=[]
    masks=iter(masks)
    while group:=list(islice(masks,4)):
        features=torch.stack([layer_features(graph.expand(mask),solid,device) for mask in group])
        fields.extend(batch_fields(locator,features,origin,len(solid),device).unbind())
    return fields


def rds_fields(locator,levels,values,origin,device):
    result = peel_window(levels,values)
    return locate_layers(locator,result,levels==len(values),origin,device), result.locator_status


def student_fields(locator,decomposer,levels,values,origin,device):
    if len(values)<2 or np.ptp(values)<=1e-9:
        return [],'constant_response'
    graph=RunGraph(levels,values)
    result=decomposer.decompose_graph(graph)
    if result['status']!='complete':
        return [],result['reason']
    masks=[m for m in result['masks'] if graph.interface(m)]
    return locate_masks(locator,graph,masks,levels==len(values),origin,device),('complete' if masks else 'no_interface')


def edge_fraction(levels,values,device):
    # Equal-volume pooling cells give the same mean as a single whole-tile reduction.
    indices=torch.as_tensor(levels,device=device)
    lut=torch.as_tensor(np.r_[values,0.],device=device)
    edges=boundary(lut[indices.long()],indices==len(values))
    return float(edges.sum(dtype=torch.int64)/edges.numel())


def source_neighborhoods(xyz,device):
    neighborhoods = []
    for point in xyz:
        coords,d2=local_ball(point,device)
        ix=(coords[:,0]*GRID+coords[:,1])*GRID+coords[:,2]
        disks = torch.stack([d2 <= r*r for r in (32,64,128)])
        neighborhoods.append((ix,disks))
    return neighborhoods


def neighborhood_masses(p,neighborhoods):
    return torch.stack([(p[ix] * disks).sum(1,dtype=torch.float64) for ix,disks in neighborhoods])


def score(p,xyz):
    return mass_scores(p,source_neighborhoods(xyz,p.device))


def mass_scores(p,neighborhoods):
    masses=neighborhood_masses(p,neighborhoods)
    mean,worst=torch.stack((masses.mean(0),masses.amin(0))).tolist()
    return {key+str(r):v for key,row in (('mass',mean),('worst',worst)) for r,v in zip((32,64,128),row)}


class Frontier:
    def __init__(self,budget,max_side):
        n=ZONE//UNIT
        self.seen=np.zeros((n,)*3,bool)
        self.edges=np.zeros_like(self.seen,dtype=np.float32)
        self.budget,self.max_side=budget,max_side
        self.used=0

    def add(self,o,s,edge):
        if s<=0 or s%UNIT or len(o)!=3 or any(v%UNIT or v<0 or v+s>ZONE for v in o):
            raise ValueError('observation is off-grid or outside the declared zone')
        sl=tuple(slice(v//UNIT,(v+s)//UNIT) for v in o)
        if self.seen[sl].any() or self.used+s**3>self.budget:raise ValueError('invalid budget or overlap')
        self.seen[sl]=True;self.edges[sl]=edge;self.used+=s**3

    def candidates(self):
        # Face-neighbour shell and edge evidence from already acquired blocks.
        shell=np.zeros_like(self.seen); strength=np.zeros_like(self.edges)
        for axis in range(3):
            for shift in (-1,1):
                src=[slice(None)]*3;dst=src.copy()
                src[axis]=slice(1,None) if shift==1 else slice(None,-1)
                dst[axis]=slice(None,-1) if shift==1 else slice(1,None)
                shell[tuple(dst)] |= self.seen[tuple(src)]
                np.maximum(strength[tuple(dst)],self.edges[tuple(src)],out=strength[tuple(dst)])
        side=self.max_side
        while side>=UNIT:
            if side**3<=self.budget-self.used:
                n=side//UNIT;m=len(shell)//n
                def blocks(a):
                    return a[:m*n,:m*n,:m*n].reshape(m,n,m,n,m,n)
                axes=(1,3,5)
                touch=blocks(shell).sum(axes)
                coords=np.argwhere((touch>0)&~blocks(self.seen).any(axes))
                if len(coords):
                    ii=tuple(coords.T)
                    return coords*side,side,touch[ii]/(6*n*n),blocks(strength).max(axes)[ii]
            side//=2
        raise ValueError('no connected action under remaining budget')


class Policy(nn.Module):
    def __init__(self,budget_conditioned=False):
        super().__init__()
        self.encoder=nn.Sequential(nn.Linear(16 if budget_conditioned else 15,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh())
        self.actor=nn.Linear(64,1)
        self.critic=nn.Linear(64,1)

    def forward(self,features,legal=None):
        h=self.encoder(features)
        logits = self.actor(h).squeeze(-1)
        if legal is None:
            pooled = h.mean(dim=-2)
        else:
            logits = logits.masked_fill(~legal, -torch.inf)
            pooled = (h * legal.unsqueeze(-1)).sum(-2) / legal.sum(-1, keepdim=True)
        distribution = torch.distributions.Categorical(logits=logits, validate_args=False)
        return distribution, self.critic(pooled).squeeze(-1)


def policy_batches(steps, advantages, max_actions=16384):
    """Group variable frontiers by length and cap the number of padded action rows."""
    device = advantages.device
    order = sorted(range(len(steps)), key=lambda i: len(steps[i]['features']))
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and (end-start+1)*len(steps[order[end]]['features']) <= max_actions:
            end += 1
        indices = order[start:end]
        rows = [steps[i] for i in indices]
        features = torch.nn.utils.rnn.pad_sequence([r['features'] for r in rows], batch_first=True).to(device)
        lengths = torch.tensor([len(r['features']) for r in rows], device=device)
        legal = torch.arange(features.size(1), device=device)[None] < lengths[:, None]
        yield (features, legal, torch.tensor([r['action'] for r in rows], device=device),
               torch.stack([r['logp'] for r in rows]), torch.stack([r['ret'] for r in rows]),
               advantages[indices])
        start = end


def action_features(cover,p,budget_conditioned=False):
    coords,side,touch,edge=cover.candidates()
    vol=p.reshape((GRID,)*3)
    grid=(torch.arange(GRID,device=p.device)+.5)/GRID
    center=torch.stack([(vol.sum(tuple(i for i in range(3) if i!=j))*grid).sum() for j in range(3)])
    ix=p.argmax()
    peak=(torch.stack((ix//GRID**2, (ix//GRID)%GRID, ix%GRID))+.5)/GRID
    entropy=torch.special.entr(p).sum()/np.log(len(p))
    local = torch.as_tensor(np.column_stack(((coords+side*.5)/RES,touch,edge)), dtype=p.dtype, device=p.device)
    pos = local[:, :3]
    feat = torch.cat((pos, pos-center, pos-peak, local[:, 3:],
                      pos.new_full((len(pos),1),side/RES),pos.new_full((len(pos),1),1-cover.used/cover.budget),
                      entropy.expand(len(pos),1),torch.linalg.vector_norm(pos-center,dim=1,keepdim=True)),dim=1)
    if budget_conditioned:
        feat=torch.cat((feat,pos.new_full((len(pos),1),cover.budget/RES**3)),dim=1)
    return coords,side,feat


def quality(p,neighborhoods):
    masses=neighborhood_masses(p,neighborhoods)
    # Improvements telescope to terminal localisation quality. Include the least supported source.
    return (.5*(masses[:,0].mean()+1e-9).log()+.25*(masses[:,2].mean()+1e-9).log()
            +.25*(masses[:,2].amin()+1e-9).log())


@torch.no_grad()
def episode(sim,locator,policy,row,protocol,device,learn=False,*,decomposer=None,random_rng=None,
            record_scores=False,budget_percent=None):
    from scene import setup_box
    start,_=setup_box(row['slot'],protocol['seed'],protocol['side'],protocol['initial'])
    if budget_percent is None and protocol.get('budget_percents'):
        raise ValueError('multi-budget episode needs an explicit budget')
    budget=protocol['side']**3 if budget_percent is None else voxel_budget(budget_percent)
    cover=Frontier(budget,protocol['max_tile'])
    tracks=Tracks(prior(device),protocol['beta'])
    p=tracks.base
    path=[];samples=[]
    neighborhoods=source_neighborhoods(sim.xyz,device) if learn or record_scores else None
    origin,side=start,protocol['initial']
    while True:
        code=sim.read(origin,side)
        lev,val=observed(code,sim.lut)
        if decomposer is None:
            fields,status=rds_fields(locator,lev,val,origin,device)
        else:
            fields,status=student_fields(locator,decomposer,lev,val,origin,device)
        tracks.update(fields)
        p=tracks.summary()
        # Frontier sees a statistic of the observed total response only.
        edge=edge_fraction(lev,val,device)
        cover.add(origin,side,edge)
        step=dict(origin=list(map(int,origin)),side=side,used=cover.used,layers=len(fields))
        step['rds' if decomposer is None else 'decomposition_status']=status
        if record_scores:
            step['scores']=mass_scores(p,neighborhoods)
        path.append(step)
        if learn:
            q=quality(p,neighborhoods)
            if samples:samples[-1]['reward']=q-prev
            prev=q
        if cover.used==cover.budget:break
        if random_rng is not None:
            if learn:
                raise ValueError('random control is evaluation only')
            coords,side,_,_=cover.candidates()
            index=int(random_rng.integers(len(coords)))
        else:
            coords,side,features=action_features(cover,p,budget_conditioned=budget_percent is not None)
            distribution,v=policy(features)
            action=distribution.sample() if learn else distribution.probs.argmax()
            index = int(action)
            if learn:
                samples.append(dict(features=features,action=index,logp=distribution.log_prob(action),value=v))
        origin=tuple(map(int,coords[index]))
    return p,path,samples
