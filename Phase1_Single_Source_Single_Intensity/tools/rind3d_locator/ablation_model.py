"""Matched locator backbones for decomposed and direct window-level inference."""
from itertools import permutations

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from window_data import acquire, mixed_input
from student import Student, full_logmass, target_ce


def observation_batch(rows, device, supervised=False):
    observations, layers = [], []
    for row in rows:
        response, solid, targets = acquire(row, device, with_layer_targets=supervised)
        observations.append(mixed_input(response, solid))
        layers.append(targets)
        del response, solid
    origin = torch.tensor([r['origin'] for r in rows], device=device)
    side = torch.tensor([r['side'] for r in rows], device=device)
    return torch.stack(observations), origin, side, layers


class LayerDecoder(nn.Module):
    """Unordered predictions of the four possible interface-bearing sources on the local 32³ grid."""
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Conv3d(4, 24, 3, padding=1), nn.GroupNorm(4, 24), nn.GELU(),
                                     nn.Conv3d(24, 24, 3, dilation=2, padding=2), nn.GroupNorm(4, 24), nn.GELU())
        self.maps = nn.Conv3d(24, 8, 1)
        self.global_heads = nn.Sequential(nn.Linear(48, 48), nn.GELU(), nn.Linear(48, 8))
        self.register_buffer('permutations', torch.tensor(list(permutations(range(4)))), persistent=False)

    def forward(self, x):
        local = self.encoder(x / 255)
        head = self.global_heads(torch.cat((local.mean((2,3,4)), local.amax((2,3,4))), dim=1)).float()
        logits = self.maps(local).float().unflatten(1, (4,2))
        free = (1 - x[:,None,2:3] / 255).clamp(0,1)
        light, edge = (free * logits.sigmoid()).unbind(2)
        solid = (1-free.squeeze(2)).expand_as(light)
        features = torch.stack((light, free.squeeze(2)-light, solid, edge), dim=2) * 255
        return features, head[:,:4], head[:,4:]

    def supervision(self, predicted, presence, count, targets):
        losses = []
        for i, layers in enumerate(targets):
            # Pooled fractions in free space. Compare unordered (light, boundary) maps,
            # giving sparse boundary voxels their own overlap term.
            truth = torch.stack(layers)[:,[0,3]].flatten(2) / 255
            pred = predicted[i][:,[0,3]].flatten(2) / 255
            overlap = torch.einsum('scp,tcp->stc', pred, truth)
            dice = 1-(2*overlap+1)/(pred.sum(2)[:,None] + truth.sum(2)[None] + 1)
            cost = dice.mean(2) + (pred[:,None]-truth[None]).abs().mean((2,3))
            r = len(layers)
            labels = torch.arange(r, device=cost.device)
            with torch.no_grad():
                candidates = self.permutations[:,:r]
                order = candidates[cost[candidates,labels].sum(1).argmin()]
            present = torch.zeros_like(presence[i]).scatter_(0, order, 1.)
            losses.append(cost[order,labels].mean() + F.binary_cross_entropy_with_logits(presence[i], present)
                          + F.cross_entropy(count[i:i+1], labels[-1:]))
        return torch.stack(losses)


def sparse_batch(parts, device):
    ids = np.repeat(np.arange(len(parts)), [len(c) for c, _ in parts])
    return (torch.as_tensor(ids, device=device, dtype=torch.long),
            torch.as_tensor(np.concatenate([c for c,_ in parts]), device=device, dtype=torch.long),
            torch.as_tensor(np.concatenate([q for _,q in parts]), device=device, dtype=torch.float32))


class WindowLocator(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.locator = Student(ckpt=True)
        self.arm = arm
        if arm == 'decomposed':
            self.decoder = LayerDecoder()
        elif arm != 'direct':
            raise ValueError(arm)

    def forward(self, x, origin, side, layers, targets, amp=False):
        # A trains the autonomous decoder on unordered physical targets and the locator
        # on clean individual layers. B has only window-level field supervision.
        device = x.device
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
            if self.arm == 'decomposed':
                maps, presence, count = self.decoder(x)
        if self.arm == 'decomposed':
            extra = self.decoder.supervision(maps, presence, count, layers)
            features = torch.stack([layer for window in layers for layer in window])
        else:
            extra = x.new_zeros(len(x))
            features = x
        parent = torch.as_tensor([i for i, window in enumerate(targets) for _ in window], device=device)
        o, s = origin[parent], side[parent]
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
            embedded = self.locator(features, o, s)
        source_ce = target_ce(self.locator, embedded, o, s, *sparse_batch([p for w in targets for p in w], device))
        ce = torch.zeros_like(extra).index_add_(0, parent, source_ce) / torch.tensor([len(w) for w in targets],device=device)
        return ce + extra, ce

    @torch.no_grad()
    def predict(self, x, origin, side, amp=False):
        """Only observations and window coordinates cross the inference boundary."""
        if len(x) != 1:
            raise ValueError('decode one full window field at a time')
        with torch.autocast(device_type=x.device.type, dtype=torch.bfloat16, enabled=amp):
            if self.arm == 'decomposed':
                features, presence, count = self.decoder(x)
                n = int(count[0].argmax())+1
                x = features[0, presence[0].topk(n).indices]
        combined = None
        for layer in x.split(1):
            with torch.autocast(device_type=x.device.type, dtype=torch.bfloat16, enabled=amp):
                embedded = self.locator(layer, origin, side)
            lp = full_logmass(self.locator, embedded, origin, side)[0]
            combined = lp if combined is None else torch.maximum(combined, lp)
        return combined - torch.logsumexp(combined, dim=0), len(x)
