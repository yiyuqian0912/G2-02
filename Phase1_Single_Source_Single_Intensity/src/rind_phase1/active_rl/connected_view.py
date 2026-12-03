"""Connected measured-view editing, with reversible minimum fusion.

Measured coverage pays for each native pixel once. Retained coverage is the
nonempty connected subset used for localization. Deletion never refunds cost.
"""
import math
import numpy as np
import torch
from torch.nn import functional as F
from .frontier import FrontierEnv, SpatialActorCritic
from .locator import FusionConflictError


def articulation_points(vertices, neighbours):
    """Iterative Tarjan traversal: O(vertices + edges), without recursion depth limits."""
    vertices=set(vertices)
    if not vertices:return set()
    first=next(iter(vertices));seen={first:0};low={first:0};parent={first:None}
    children={first:0};cut=set();stack=[(first,iter(neighbours(first)))]
    while stack:
        u,edges=stack[-1]
        try:v=next(edges)
        except StopIteration:
            stack.pop();p=parent[u]
            if p is None:
                if children[u]>1:cut.add(u)
            else:
                low[p]=min(low[p],low[u])
                if parent[p] is not None and low[u]>=seen[p]:cut.add(p)
            continue
        if v not in vertices or v==parent[u]:continue
        if v in seen:low[u]=min(low[u],seen[v])
        else:
            seen[v]=low[v]=len(seen);parent[v]=u;children[v]=0;children[u]+=1
            stack.append((v,iter(neighbours(v))))
    if len(seen)!=len(vertices):raise ValueError('retained view is disconnected')
    return cut


class EditProposals:
    def __init__(self,env):self.env=env
    def __len__(self):return 1+2*self.env.coverage.size
    def __getitem__(self,action):
        if action==0:return None
        if not 0<action<len(self):raise IndexError(action)
        from .core import Window
        tile=(action-1)%self.env.coverage.size;n=self.env.world//self.env.tile
        return Window(tile%n*self.env.tile,tile//n*self.env.tile,self.env.tile)


class ConnectedViewEnv(FrontierEnv):
    mode='connected_view'

    def __init__(self,world,tile,initial,budget,max_steps=2048):
        super().__init__(world,tile,initial,budget,max_steps)
        self.done=False;self.reason=None
        self.retained=self.coverage.copy()
        self.retained_ids=set(self.initial_tiles);self.observed_ids=set(self.initial_tiles)
        self.removed_actions=0;self.reactivated_actions=0
        self.history[0].update(kind='add',tile=self.initial_tiles[0],retained_count=1,observed_count=1)
        self._legal=None

    def proposals(self):return EditProposals(self)

    def is_connected(self):
        if not self.retained_ids:return False
        seen={next(iter(self.retained_ids))};queue=list(seen)
        while queue:
            for tile in self.neighbours(queue.pop()):
                if tile in self.retained_ids and tile not in seen:seen.add(tile);queue.append(tile)
        return seen==self.retained_ids

    def action_kind(self,action):
        return 'stop' if action==0 else ('remove' if action>self.coverage.size else 'add')

    def action_name(self,action):
        return 'stop' if action==0 else f'{self.action_kind(action)}_{(action-1)%self.coverage.size}'

    def legal(self):
        if self._legal is None:
            size=self.coverage.size;mask=np.zeros(1+2*size,dtype=bool);mask[0]=True
            if not self.done:
                for tile in self.frontier:
                    if tile in self.observed_ids or self.spent+self.tile**2<=self.budget:
                        mask[1+tile]=True
                if len(self.retained_ids)>1:
                    removable=self.retained_ids-articulation_points(self.retained_ids,self.neighbours)
                    for tile in removable:mask[1+size+tile]=True
            mask.flags.writeable=False;self._legal=mask
        return self.proposals(),self._legal

    def step(self,action):
        action=int(action)
        if self.done or not 0<=action<len(self.proposals()) or not self.legal()[1][action]:
            raise ValueError('illegal connected-view action')
        self.steps+=1;new=[];kind=self.action_kind(action)
        if kind=='stop':
            self.done=True;self.reason='policy_stop';window=None;tile=None
        else:
            tile=(action-1)%self.coverage.size;window=self.proposals()[action];self.window=window
            if kind=='remove':
                self.retained_ids.remove(tile);self.retained.flat[tile]=False
                self.removed_actions+=1
            else:
                self.retained_ids.add(tile);self.retained.flat[tile]=True
                if tile not in self.observed_ids:
                    self.observed_ids.add(tile);self.coverage.flat[tile]=True
                    self.spent+=self.tile**2;new=[tile]
                else:self.reactivated_actions+=1
            self.frontier={j for i in self.retained_ids for j in self.neighbours(i) if j not in self.retained_ids}
        self.history.append(dict(action=self.action_name(action),kind=kind,tile=tile,
            window=[window.x,window.y,window.size] if window else None,
            new_pixels=len(new)*self.tile**2,spent=self.spent,
            retained_count=len(self.retained_ids),observed_count=len(self.observed_ids)))
        # Exhausting acquisition budget still permits pruning/reactivation.
        if not self.done and self.steps>=self.max_steps:self.done=True;self.reason='max_steps'
        self._legal=None
        return new

    def baseline(self,kind,rng):
        if self.done:return 0
        if kind=='random_edit':return int(rng.choice(np.flatnonzero(self.legal()[1])))
        candidates=[j for j in sorted(self.frontier) if j not in self.observed_ids and self.legal()[1][1+j]]
        if not candidates:return 0
        if kind=='random':return int(rng.choice(candidates))+1
        if kind not in ('compact','grow'):raise ValueError('unknown connected-view baseline')
        n=self.world//self.tile;sx,sy=self.seed.x//self.tile,self.seed.y//self.tile
        return min(candidates,key=lambda j:((j%n-sx)**2+(j//n-sy)**2,j))+1


class RetainedBelief:
    """Minimum tree over retained fields; additions/deletions cost O(N log B).

    The raw field from every acquired tile remains available for free
    reactivation, independently of the locator's global LRU cache.
    """
    def __init__(self,locator,budget):
        self.locator=locator;self.method='minimum';self.seen=set();self.retained=set()
        self.answers={};self.positions={};self.informative_tiles=0
        capacity=max(1,budget//locator.tile**2)
        self.capacity=1<<(capacity-1).bit_length()
        self.tree=torch.full((2*self.capacity,len(locator.prior)),torch.inf,device=locator.device,dtype=locator.prior.dtype)
        self.response=torch.zeros(locator.grid,locator.grid,device=locator.device)
        self.entropy=torch.zeros(locator.world//locator.tile,locator.world//locator.tile,device=locator.device)
        self.probability=locator.prior.exp().clone()

    @torch.no_grad()
    def update(self,scene,tiles,answers,*,finite_model_fields=False):
        side=self.locator.tile//self.locator.spacing;n=self.locator.world//self.locator.tile
        for tile in tiles:
            if tile in self.seen:continue
            if len(self.seen)>=self.capacity:raise ValueError('observed tile capacity exceeded')
            lp,response,informative=answers[(scene,tile)]
            if lp.shape!=self.locator.prior.shape:raise ValueError('single-window candidate grid mismatch')
            if not finite_model_fields and (bool(torch.isnan(lp).any()) or bool(torch.isposinf(lp).any()) or not bool(torch.isfinite(lp).any())):
                raise FusionConflictError('invalid single-window field')
            self.positions[tile]=len(self.seen);self.seen.add(tile)
            self.answers[tile]=(lp.detach(),response.detach(),bool(informative))
            x,y=tile%n*side,tile//n*side;self.response[y:y+side,x:x+side]=response
            self.entropy[tile//n,tile%n]=(-(lp.exp()*torch.where(torch.isfinite(lp),lp,0.)).sum()/math.log(len(lp))
                if informative else 1.)

    def _leaf(self,tile,enabled):
        pos=self.capacity+self.positions[tile];lp,_,informative=self.answers[tile]
        if enabled and informative:self.tree[pos].copy_(lp)
        else:self.tree[pos].fill_(torch.inf)
        while pos>1:
            pos//=2;torch.minimum(self.tree[2*pos],self.tree[2*pos+1],out=self.tree[pos])

    @torch.no_grad()
    def sync_retained(self,tiles,*,finite_model_fields=False):
        wanted=set(tiles)
        if not wanted or not wanted<=self.seen:raise ValueError('nonempty retained evidence must have been acquired')
        changed=self.retained^wanted
        if not changed:return self.probability
        informative_changed=[tile for tile in changed if self.answers[tile][2]]
        if not informative_changed:
            self.retained=wanted;return self.probability
        for tile in informative_changed:self._leaf(tile,tile in wanted)
        count=self.informative_tiles+sum(1 if tile in wanted else -1 for tile in informative_changed)
        if count and not finite_model_fields and not bool(torch.isfinite(self.tree[1]).any()):
            for tile in informative_changed:self._leaf(tile,tile in self.retained)
            raise FusionConflictError('retained fields have no common nonzero support')
        self.retained=wanted;self.informative_tiles=count
        self.probability=self.tree[1].softmax(0) if count else self.locator.prior.exp().clone()
        return self.probability


def connected_inputs(contexts,locator):
    device=locator.device;n=locator.world//locator.tile;factor=locator.tile//locator.spacing
    measured=torch.as_tensor(np.stack([c.env.coverage for c in contexts]),device=device).float()
    retained=torch.as_tensor(np.stack([c.env.retained for c in contexts]),device=device).float()
    response=torch.stack([c.belief.response for c in contexts])
    p=torch.stack([c.belief.probability for c in contexts]).reshape(-1,locator.grid,locator.grid)
    if factor>1:
        response=F.avg_pool2d(response[:,None],factor)[:,0]
        p=F.avg_pool2d(p[:,None],factor)[:,0]*factor**2
    log_field=(p.clamp_min(1e-30).log()+math.log(n*n)).clamp(-20,20)/20
    axis=(torch.arange(n,device=device)+.5)/n*2-1;yy,xx=torch.meshgrid(axis,axis,indexing='ij')
    current=torch.zeros_like(measured)
    for i,c in enumerate(contexts):current[i,c.env.window.y//locator.tile,c.env.window.x//locator.tile]=1
    entropy=torch.stack([c.belief.entropy for c in contexts])
    image=torch.stack((response,measured,retained,log_field,entropy,current,xx.expand_as(current),yy.expand_as(current)),1)
    scalar=torch.tensor([[(c.env.budget-c.env.spent)/c.env.budget,c.env.spent/c.env.budget,
        c.env.steps/c.env.max_steps,len(c.env.retained_ids)*locator.tile**2/c.env.budget,
        c.env.budget/locator.world**2,c.belief.informative_tiles/len(c.env.retained_ids),
        c.env.window.x/locator.world,c.env.window.y/locator.world] for c in contexts],device=device,dtype=torch.float32)
    legal=torch.as_tensor(np.stack([c.env.legal()[1] for c in contexts]),device=device)
    return image,scalar,torch.empty(len(contexts),0,7,device=device),legal


def connected_policy(hidden):
    model=SpatialActorCritic(hidden,channels=8,scalars=8,action_types=2)
    # Start by exploring; the removal head learns from quality deltas.
    with torch.no_grad():model.tile_score[-1].bias[1]=-2.
    return model


@torch.no_grad()
def boundary_actions(contexts,locator):
    """Append-only control, ranked using already acquired neighbours."""
    image,_,_,legal=connected_inputs(contexts,locator)
    response,known=image[:,0:1],image[:,1:2]
    kernel=response.new_tensor([[0,1,0],[1,0,1],[0,1,0]])[None,None]
    count=F.conv2d(known,kernel,padding=1).clamp_min(1)
    mean=F.conv2d(response*known,kernel,padding=1)/count
    second=F.conv2d(response.square()*known,kernel,padding=1)/count
    score=F.conv2d(4*response*(1-response)*known,kernel,padding=1)/count+4*(second-mean.square()).clamp_min(0)
    n=locator.world//locator.tile;ids=torch.arange(n*n,device=locator.device)
    seed=torch.tensor([[c.env.seed.x//locator.tile,c.env.seed.y//locator.tile] for c in contexts],device=locator.device)
    distance=(ids[None]%n-seed[:,0,None]).square()+(ids[None]//n-seed[:,1,None]).square()
    score=score.flatten(1)-distance.float()/(2*n*n)*1e-6-ids[None].float()/(n*n)*1e-9
    allowed=legal[:,1:1+n*n]&~image[:,1].flatten(1).bool()
    chosen=score.masked_fill(~allowed,-1e9).argmax(1)+1
    return torch.where(allowed.any(1),chosen,0).tolist()
