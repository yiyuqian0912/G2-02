"""Exact RDS region graph via X runs. Face contacts retain their voxel multiplicities."""
from dataclasses import dataclass
from hashlib import sha256
import sys
from pathlib import Path
import numpy as np
from numba import njit
from locator_data import HERE
if not (HERE/'rds.py').is_file():
    sys.path.insert(0,str(HERE.parents[2]/'Phase2_Multi_Source/src/rind_phase2'))
import rds
from rds import _find, _next_layer

RDS_SHA256 = sha256(Path(rds.__file__).read_bytes()).hexdigest()


@njit(cache=True)
def _runs(levels):
    z,y,x = levels.shape
    a=levels.reshape(z*y,x)
    offsets=np.zeros(z*y+1,np.int32)
    for i in range(len(a)):
        n=1
        for j in range(1,x):
            n+=int(a[i,j]!=a[i,j-1])
        offsets[i+1]=offsets[i]+n
    ends=np.empty(offsets[-1],np.int32)
    val=np.empty(offsets[-1],np.uint8)
    for i in range(len(a)):
        k=offsets[i]
        for j in range(1,x+1):
            if j==x or a[i,j]!=a[i,j-1]:
                ends[k]=j;val[k]=a[i,j-1];k+=1
    return offsets,ends,val


@njit(cache=True)
def _faces(offset,end,v,ny,solid):
    parent=np.arange(len(v),dtype=np.int32)
    counts={np.int64(-1):np.int64(0)}
    base=np.int64(len(v))
    for collect in (False,True):
        for row in range(len(offset)-1):
            i0=offset[row]; i1=offset[row+1]
            if collect:
                for i in range(i0+1,i1):
                    if v[i]!=solid and v[i-1]!=solid:
                        a=parent[i];b=parent[i-1]
                        key=np.int64(min(a,b))*base+max(a,b)
                        counts[key]=counts.get(key,0)+1
            for neighbor in (row-1 if row%ny else -1, row-ny):
                if neighbor<0:continue
                i=i0;j=offset[neighbor];pos=0
                while i<i1:
                    stop=min(end[i],end[j])
                    if v[i]!=solid and v[j]!=solid:
                        if not collect and v[i]==v[j]:
                            a=_find(parent,i);b=_find(parent,j)
                            parent[max(a,b)]=min(a,b)
                        elif collect and v[i]!=v[j]:
                            a=parent[i];b=parent[j]
                            key=np.int64(min(a,b))*base+max(a,b)
                            counts[key]=counts.get(key,0)+(stop-pos)
                    ii=end[i]==stop;jj=end[j]==stop
                    if ii:i+=1
                    if jj:j+=1
                    pos=stop
        if not collect:
            for i in range(len(v)):parent[i]=_find(parent,i)
    del counts[-1]
    keys=np.empty(len(counts),np.int64);weights=np.empty_like(keys)
    for i,(k,n) in enumerate(counts.items()):
        keys[i]=k;weights[i]=n
    return parent,keys,weights


@njit(cache=True)
def _expand(offset,ends,runs,side):
    out=np.zeros((side*side,side),np.bool_)
    for row in range(len(offset)-1):
        start=0
        for i in range(offset[row],offset[row+1]):
            if runs[i]:out[row,start:ends[i]]=True
            start=ends[i]
    return out.reshape((side,side,side))


class RunGraph:
    def __init__(self,levels,values):
        self.side=len(levels)
        self.offset,self.end,v=_runs(levels)
        parent,keys,self.count=_faces(self.offset,self.end,v,self.side,len(values))
        roots=np.unique(parent[v!=len(values)])
        self.free=v!=len(values)
        self.region=np.searchsorted(roots,parent[self.free])
        self.value=values[v[roots]]
        self.low=np.searchsorted(roots,keys//len(v))
        self.high=np.searchsorted(roots,keys%len(v))

    def interface(self,mask):
        return np.any(mask[self.low]!=mask[self.high])

    def expand(self,inside):
        runs=np.zeros(len(self.end),bool);runs[self.free]=inside[self.region]
        return _expand(self.offset,self.end,runs,self.side)


@dataclass
class Decomposition:
    graph: RunGraph
    masks: list               # All extracted layers, including layers with no free/free interface.
    intensities: list
    boundary_scores: list
    locator_indices: list
    status: str
    reason: str
    reconstruction_error: float | None

    @property
    def locator_status(self):
        if self.status == 'complete':
            return 'complete' if self.locator_indices else 'no_interface'
        return 'no_evidence' if self.status == 'skip' else self.reason


def peel_window(levels, values, tol=1e-9, max_layers=32):
    """Run the report's rise-seeded, face-weighted RDS on observed atoms."""
    if levels.ndim != 3 or not levels.size or len(set(levels.shape)) != 1 or levels.dtype != np.uint8:
        raise ValueError('expected a cubic uint8 level grid')
    values = np.asarray(values, dtype=np.float64)
    if (values.ndim != 1 or len(values) > 255 or levels.max() > len(values)
            or not np.isfinite(values).all() or (values < -tol).any()
            or not np.isfinite(tol) or tol <= 0 or max_layers < 1):
        raise ValueError('invalid response alphabet or RDS parameters')
    graph = RunGraph(levels, values)

    def stopped(status, reason):
        return Decomposition(graph, [], [], [], [], status, reason, None)

    if not graph.value.size:
        return stopped('skip', 'no_free_voxels')
    residual = graph.value.copy()
    residual[np.abs(residual) <= tol] = 0.
    if not residual.any():
        return stopped('skip', 'all_dark')
    masks, strengths, scores = [], [], []
    while residual.any():
        if len(masks) == max_layers:
            return stopped('incomplete', 'layer_capacity_exceeded')
        best, _ = _next_layer(graph, residual, tol)
        if best is None:
            return stopped('incomplete', 'no_nonempty_candidate')
        hits, total, amplitude, inside = best
        residual -= amplitude * inside
        residual[np.abs(residual) <= tol] = 0.
        if residual.min() < 0:
            return stopped('incomplete', 'negative_residual')
        masks.append(inside)
        strengths.append(float(amplitude))
        scores.append(hits / total)
    reconstructed = sum(a * m for a, m in zip(strengths, masks))
    error = float(np.max(np.abs(graph.value - reconstructed)))
    if error > tol * (1 + 1e-6) + 1e-14:
        return stopped('incomplete', 'reconstruction_failure')
    active = [i for i, mask in enumerate(masks) if graph.interface(mask)]
    return Decomposition(graph, masks, strengths, scores, active, 'complete', '', error)


def decompose(levels, values, tol=1e-9):
    """Existing locator interface, restricted to layers with a free/free boundary."""
    result = peel_window(levels, values, tol)
    return result.graph, [result.masks[i] for i in result.locator_indices], result.locator_status
