"""3D graph encoder and recurrent unordered layer decoder on native response atoms."""
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from graph_data import FEATURES, RunGraph, TOL, collate, observation_features
from matching import match


class Decomposer(nn.Module):
    def __init__(self, slots, hidden=96):
        super().__init__()
        self.slots = slots
        self.embed = nn.Linear(FEATURES,hidden)
        self.messages = nn.ModuleList(nn.Sequential(nn.Linear(2*hidden,hidden),nn.SiLU(),
                                                     nn.LayerNorm(hidden)) for _ in range(3))
        self.context = nn.Sequential(nn.Linear(2*hidden+4,hidden),nn.LayerNorm(hidden),nn.SiLU())
        self.count = nn.Linear(hidden,slots)
        self.step_embedding = nn.Embedding(slots,hidden)
        self.step = nn.GRUCell(2*hidden,hidden)
        self.residual = nn.Sequential(nn.Linear(3,hidden),nn.SiLU(),nn.Linear(hidden,hidden))
        self.key = nn.Linear(hidden,hidden)
        self.query = nn.Linear(hidden,hidden)
        self.bias = nn.Linear(hidden,1)

    def forward(self, x, y, volume, desc, edge, faces):
        b,n = volume.shape
        seen = volume>0
        weight = volume.float()/volume.sum(1,keepdim=True).clamp_min(1)
        h = self.embed(x)
        src,dst = torch.cat((edge,edge.flip(0)),1)
        weights = faces.repeat(2)
        degree = weights.new_zeros(b*n).index_add_(0,dst,weights)
        weights = weights / degree[dst].clamp_min(1)
        for layer in self.messages:
            h0 = h.flatten(0,1)
            neighbor = torch.zeros_like(h0).index_add_(0,dst,h0[src]*weights[:,None].to(h.dtype))
            h = h + layer(torch.cat((h,neighbor.reshape_as(h)),-1))
        pooled = (h * weight[:,:,None]).sum(1)
        peak = h.masked_fill(~seen[:,:,None],torch.finfo(h.dtype).min).amax(1)
        state = self.context(torch.cat((pooled,peak,desc),1))
        counts = self.count(state).float()
        active = counts.argmax(1)+1
        # Fixed training horizon decouples learning shapes from an initially inaccurate count head.
        horizon = self.slots if self.training else int(active.max())
        y0 = y.float()
        rem = y0
        read = pooled
        logits, masks = [], []
        for i in range(horizon):
            state = self.step(torch.cat((self.step_embedding.weight[i].expand(b,-1),read),1),state)
            local = h + self.residual(torch.stack((y0,rem,y0-rem),-1))
            z = ((self.query(state)[:,None]*self.key(local)).sum(-1)/math.sqrt(h.shape[-1])
                 + self.bias(local).squeeze(-1)).float()
            z = z.masked_fill(~seen | (y<=TOL),-30.)
            p = z.sigmoid()
            hard = z>=0
            debit = torch.where(hard,rem,torch.inf).amin(1)
            debit = torch.where(hard.any(1),debit,0.).detach()
            gate = hard.float()+(p-p.detach())
            rem = rem - debit[:,None]*gate
            attn = z.masked_fill(~seen,-torch.inf).softmax(1)
            read = (local*attn[:,:,None]).sum(1)
            logits.append(z)
            masks.append(hard)
        return counts,torch.stack(logits,1),torch.stack(masks,1)

    @torch.no_grad()
    def decompose_window(self, response, obstacle):
        """Native Z,Y,X inference. Failed proposals cannot be consumed as verified layers."""
        self.eval()
        y = np.asarray(response,dtype=np.float64)
        obstacle = np.asarray(obstacle,dtype=bool)
        if (y.ndim!=3 or y.shape!=obstacle.shape or len(set(y.shape))!=1 or not y.size
                or not np.isfinite(y).all() or (y < -TOL).any() or (np.abs(y[obstacle])>TOL).any()):
            raise ValueError('expected a finite cubic response with zero inside obstacles')
        values, inverse = np.unique(y[~obstacle],return_inverse=True)
        if not len(values) or np.ptp(values)<=TOL:
            return dict(status='skip',reason='constant_response')
        if len(values)>255:
            raise ValueError('expected the discrete levels of a noiseless RIND window')
        levels = np.full(y.shape,len(values),np.uint8)
        levels[~obstacle] = inverse.reshape(-1)
        graph = RunGraph(levels,values)
        out = self.decompose_graph(graph)
        if out['status']=='complete':
            out['masks'] = np.stack([graph.expand(mask) for mask in out['masks']])
        return out

    @torch.no_grad()
    def decompose_graph(self, graph):
        """Predict on the observation graph; keep masks compact until a locator needs one."""
        self.eval()
        if not len(graph.value) or np.ptp(graph.value)<=TOL:
            return dict(status='skip',reason='constant_response')
        batch = {k:v.to(next(self.parameters()).device) for k,v in collate([observation_features(graph)]).items()}
        counts,_,masks = self(*inputs(batch))
        count = counts.argmax(1)+1
        amps, ok = verify(masks,count,batch['y'],batch['volume'])
        if not bool(ok[0]):
            return dict(status='unresolved',predicted_count=int(count[0]),reason='nonconserving_or_degenerate')
        return dict(status='complete',predicted_count=count.item(),masks=masks[0,:count.item()].cpu().numpy(),
                    intensities=amps[0,:count.item()].cpu().numpy())


def inputs(batch):
    return tuple(batch[k] for k in ('x','y','volume','desc','edge','faces'))


@torch.no_grad()
def verify(masks, count, y, volume):
    """Fit one scalar per fixed binary support. Accept only positive, nonempty, conservative layers."""
    with torch.autocast(device_type=y.device.type,enabled=False):
        active = torch.arange(masks.shape[1],device=y.device)[None] < count[:,None]
        m = (masks & active[:,:,None] & (volume>0)[:,None]).double()
        # Each atom is one equality; if all equalities hold, all native free voxels are reconstructed.
        gram = m @ m.transpose(1,2)
        rhs = m @ y.double().unsqueeze(2)
        inverse = torch.linalg.pinv(gram,hermitian=True)
        fit = (inverse @ rhs).squeeze(2)
        # A dependent set can have a positive solution even when its minimum-norm fit is nonpositive.
        if ((fit<=0)&active).any():
            floor = y.amax(1,keepdim=True)*64*torch.finfo(torch.float64).eps
            for _ in range(32):
                fit = torch.maximum(fit,floor)*active
                fit = fit + (inverse @ (rhs - gram @ fit[:,:,None])).squeeze(2)
        fit = fit.clamp_min(0)*active
        total = (m*fit[:,:,None]).sum(1)
        scale = torch.where(total>0,y/total.clamp_min(torch.finfo(torch.float64).tiny),1.).amin(1).clamp(0,1)
        fit *= (scale * (1-4*m.shape[1]*torch.finfo(torch.float64).eps))[:,None]
        error = y - (m*fit[:,:,None]).sum(1)
        sizes = gram.diagonal(dim1=1,dim2=2)
        duplicates = (sizes[:,:,None]+sizes[:,None,:]==2*gram) & active[:,:,None] & active[:,None,:]
        ok = ((error.abs().amax(1)<=TOL) & (error.amin(1)>=0) & ~duplicates.triu(1).any(dim=(1,2))
              & (~active | ((fit>0)&m.bool().any(-1))).all(1))
        return fit,ok


def shape_cost(logits, target, volume):
    # Matrix products only over compressed atoms. Weighting recovers the dense free-voxel objective.
    z = logits.float()
    t = target.float()
    w = volume.float()/volume.sum(1,keepdim=True).clamp_min(1)
    wt = t*w[:,None]
    bce = (F.softplus(z)*w[:,None]).sum(2)[:,None] - wt @ z.transpose(1,2)
    p = z.sigmoid()
    inter = wt @ p.transpose(1,2)
    denom = wt.sum(2)[:,:,None] + (p*w[:,None]).sum(2)[:,None]
    dice = (2*inter+1e-10)/(denom+1e-10)
    return .5*bce/math.log(2)+.5*(1-dice)


def loss(counts, z, batch):
    r = (batch['amp']>0).sum(1)
    cost = shape_cost(z,batch['target'],batch['volume'])
    assignment = match(cost,r,r)
    matched = cost.gather(2,assignment[:,:,None]).squeeze(2)
    teacher = batch['amp']>0
    shape = (matched*teacher).sum(1)/r
    count_loss = F.cross_entropy(counts,r-1,reduction='none')/math.log(max(2,counts.shape[1]))
    return (.5*count_loss+.5*shape)*batch['valid']


@torch.no_grad()
def metric_totals(counts, masks, batch):
    r = (batch['amp']>0).sum(1)
    n = counts.argmax(1)+1
    v = batch['volume'].float()
    t = batch['target'].float()*v[:,None]
    m = masks.float()
    inter = t @ m.transpose(1,2)
    union = t.sum(2)[:,:,None] + (m*v[:,None]).sum(2)[:,None] - inter
    iou = inter / union.clamp_min(1)
    chosen = match(1-iou,r,n)
    idx = chosen.clamp_max(m.shape[1]-1)
    matched = iou.gather(2,idx[:,:,None]).squeeze(2)
    real = batch['amp']>0
    matched *= real & (chosen<n[:,None])
    amp, accepted = verify(masks,n,batch['y'],batch['volume'])
    amp_pairs = real & (chosen<n[:,None]) & accepted[:,None]
    amp_error = ((amp.gather(1,idx)-batch['amp']).abs()*amp_pairs).sum(1)
    one = torch.ones_like(r)
    per = torch.stack((one,n==r,r,(matched>=.90).sum(1),matched.sum(1),accepted,amp_error,
                       amp_pairs.sum(1)),1).double()*batch['valid'][:,None]
    return torch.zeros(33,8,dtype=torch.float64,device=r.device).index_add_(0,r,per)
