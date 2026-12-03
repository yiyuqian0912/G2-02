"""Exact unordered matching. Large sets use the Phase2 sequential trainer's Hungarian kernel."""
from functools import lru_cache
from itertools import combinations

import torch


def exact_batched_assignment(cost: torch.Tensor) -> torch.Tensor:
    """Exact square Hungarian assignment on GPU or CPU, no host tensor copies.

    Returns [B,S] teacher-row -> predicted-slot indices. All S rows include
    explicit empty targets, so positive and negative presence costs both take
    part in the global assignment. Fixed O(S^3) loops support up to 32 slots.
    """
    if cost.ndim != 3 or cost.shape[1] != cost.shape[2] or cost.shape[1] < 1:
        raise ValueError("cost must be nonempty square [B,S,S]")
    if not bool(torch.isfinite(cost).all()):
        raise ValueError("matching cost must be finite")
    cost = cost.detach().float()
    batch, slots, _ = cost.shape
    rows = torch.arange(batch, device=cost.device)
    u = cost.new_zeros(batch, slots + 1)
    v = cost.new_zeros(batch, slots + 1)
    p = torch.zeros(batch, slots + 1, dtype=torch.long, device=cost.device)
    way = torch.zeros_like(p)
    for teacher in range(1, slots + 1):
        p[:, 0] = teacher
        minimum = cost.new_full((batch, slots + 1), torch.inf)
        used = torch.zeros(batch, slots + 1, dtype=torch.bool, device=cost.device)
        column = torch.zeros(batch, dtype=torch.long, device=cost.device)
        active = torch.ones(batch, dtype=torch.bool, device=cost.device)
        for _ in range(slots):
            used[rows, column] |= active
            row = p[rows, column]
            reduced = cost[rows, (row - 1).clamp_min(0)] - u[rows, row, None] - v[:, 1:]
            available = (~used[:, 1:]) & active[:, None]
            improve = available & (reduced < minimum[:, 1:])
            minimum[:, 1:] = torch.where(improve, reduced, minimum[:, 1:])
            way[:, 1:] = torch.where(improve, column[:, None], way[:, 1:])
            selection = minimum[:, 1:].masked_fill(~available, torch.inf)
            delta, next_column = selection.min(dim=1)
            delta = torch.where(active, delta, torch.zeros_like(delta))
            next_column = next_column + 1
            u.scatter_add_(1, p, used.to(cost.dtype) * delta[:, None])
            v -= used.to(cost.dtype) * delta[:, None]
            minimum[:, 1:] -= available.to(cost.dtype) * delta[:, None]
            column = torch.where(active, next_column, column)
            active = active & (p[rows, column] != 0)
        active = torch.ones(batch, dtype=torch.bool, device=cost.device)
        for _ in range(slots):
            previous = way[rows, column]
            p[rows, column] = torch.where(active, p[rows, previous], p[rows, column])
            column = torch.where(active, previous, column)
            active = active & (column != 0)
    result = torch.empty(batch, slots, dtype=torch.long, device=cost.device)
    result.scatter_(1, p[:, 1:] - 1, torch.arange(slots, device=cost.device)[None].expand(batch, -1))
    return result


@lru_cache(maxsize=64)
def subset_tables(width, device):
    """Parent state and last column for every subset of a given cardinality."""
    previous = {():0}
    tables = []
    for k in range(1,width+1):
        states = list(combinations(range(width),k))
        parent = [[previous[s[:j]+s[j+1:]] for j in range(k)] for s in states]
        tables.append((torch.tensor(parent,device=device),torch.tensor(states,device=device)))
        previous = {s:i for i,s in enumerate(states)}
    return tables


@torch.no_grad()
def match(cost, truth_count, enabled_count):
    """Return teacher-to-prediction indices; dummy matches mark missing predictions."""
    b, targets, slots = cost.shape
    width = max(targets, int(enabled_count.max()))
    square = cost.new_zeros(b,width,width)
    square[:,:targets,:min(slots,width)] = cost.detach()[:,:,:width]
    axis = torch.arange(width,device=cost.device)[None]
    real = axis < truth_count[:,None]
    on = axis < enabled_count[:,None]
    square = square * (real[:,:,None] & on[:,None,:])
    square += (square.amax((1,2))[:,None,None]*width+1) * (real[:,:,None] != on[:,None,:])
    if width > 11:
        return exact_batched_assignment(square)[:,:targets]
    tables = subset_tables(width,cost.device)
    best = cost.new_zeros(b,1)
    choices = []
    for j,(parent,col) in enumerate(tables):
        best, which = (best[:,parent]+square[:,j,col]).min(-1)
        choices.append(which)
    rows = torch.arange(b,device=cost.device)
    state = torch.zeros_like(rows)
    assignment = torch.empty(b,width,dtype=torch.long,device=cost.device)
    for j in reversed(range(width)):
        parent,col = tables[j]
        k = choices[j][rows,state]
        assignment[:,j] = col[state,k]
        state = parent[state,k]
    return assignment[:,:targets]
