"""Geometry is private to the simulator. RDS receives only an observed scalar alphabet + obstacle mask."""
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import zlib

import numpy as np
import torch
from numba import njit

from locator_data import SERVER
from fields import strengths
from v3_windows import STRENGTH_SEED
from rind3d_100k.storage import scene_path
from window_data import boundary

ZONE=704
RES=1024
GRID=128
UNIT=32


def source_positions(z):
    return np.array([[float.fromhex(str(v)) for v in point] for point in z['sources_hex']])*RES


def qualified(xyz):
    # The declared closed box is identical for every scene, arm and action.
    return not np.any(np.all(xyz <= ZONE,axis=1))


def setup_box(slot,seed,side,tile):
    rng=np.random.default_rng([int(slot),int(seed),856])
    # Sample a legal start block independently of sources and observations.
    start=tuple((rng.integers(0,ZONE//tile,size=3)*tile).tolist())
    origin=tuple(np.clip(np.array(start)+tile//2-side//2,0,ZONE-side).tolist())
    return start,origin


@njit(cache=True)
def diagnostic_rows(P,K,sources,origin,side):
    # CPU smoke reference using stored binary64 solver rows, as distinct from the native certified renderer.
    out=np.zeros((side,side,side),np.uint8)
    for z in range(side):
        for y in range(side):
            for x in range(side):
                q=( (origin[0]+x+.5)/RES,(origin[1]+y+.5)/RES,(origin[2]+z+.5)/RES )
                bits=(1<<len(sources))-1
                for b in range(len(K)):
                    inside=True
                    for j in range(len(sources)):
                        lo=0.;hi=1.
                        for n in range(K[b]):
                            a=P[b,n]
                            end=a[3]+a[0]*q[0]+a[1]*q[1]+a[2]*q[2]
                            start=a[3]+a[0]*sources[j,0]+a[1]*sources[j,1]+a[2]*sources[j,2]
                            if end>0:inside=False
                            if start>0 and end>0:lo=2.;break
                            if start>0:lo=max(lo,start/(start-end))
                            elif end>0:hi=min(hi,start/(start-end))
                        if lo<=hi:bits &= ~(1<<j)
                    if inside:bits=16;break
                out[z,y,x]=bits
    return out


class Simulator:
    def __init__(self,root,backend,device):
        self.root,self.backend,self.proc=root,backend,None
        self.slot=None
        if backend=='cuda':
            worker=Path(__file__).with_name('render_worker.py')
            # Isolate the native renderer's CPython/CUDA dependencies from the training venv.
            env=os.environ.copy()
            visible=env.get('CUDA_VISIBLE_DEVICES','').split(',')
            idx=device.index if device.index is not None else 0
            env['CUDA_VISIBLE_DEVICES']=visible[idx] if visible[0] else str(idx)
            self.proc=subprocess.Popen(['bash','-c','source "$1" >&2 && exec "$2" -u "$3" "$4"',
                'renderer',str(SERVER/'r3d_env.sh'),str(SERVER/'.runtime_reuse/bin/python'),str(worker),str(root)],
                stdin=subprocess.PIPE,stdout=subprocess.PIPE,env=env)

    def load(self,row):
        if self.slot==row['slot']:return
        path=scene_path(self.root,row['slot'])
        if hashlib.sha256(path.read_bytes()).hexdigest()!=row['sha']:
            raise ValueError(f'frozen scene changed: {path}')
        with np.load(path,allow_pickle=False) as z:
            if ('balls' in z and z['balls'].size) or json.loads(z['meta'].tobytes())['scene_id']!=row['id']:
                raise ValueError('unexpected geometry type or scene identity')
            self.xyz=source_positions(z)
            self.P,self.K=z['P'],z['K']
        self.slot=row['slot']
        amp=strengths(STRENGTH_SEED,self.slot,len(self.xyz))
        self.lut=np.array([sum(a for j,a in enumerate(amp) if c & (1<<j)) for c in range(16)]+[0.])

    def read(self,origin,side):
        if side%UNIT or min(origin)<0 or max(origin)+side>ZONE:
            raise ValueError('query outside declared sensor region')
        if self.proc is None:
            return diagnostic_rows(self.P,self.K,self.xyz/RES,np.array(origin),side)
        self.proc.stdin.write((json.dumps([self.slot,list(map(int,origin)),side])+'\n').encode())
        self.proc.stdin.flush()
        header=self.proc.stdout.read(8)
        if len(header)!=8:raise RuntimeError('native renderer exited; see preceding stderr')
        blob=self.proc.stdout.read(struct.unpack('<Q',header)[0])
        return np.frombuffer(zlib.decompress(blob),np.uint8).reshape((side,)*3)

    def close(self):
        if self.proc is not None:
            self.proc.stdin.close()
            rc=self.proc.wait()
            if rc:raise RuntimeError(f'renderer exited {rc}')


@njit(cache=True)
def _observed_codes(code):
    seen = np.zeros(256, np.bool_)
    for value in code.flat:
        seen[value] = True
    return seen


def observed(code,lut):
    # Only measured scalar levels cross the simulator boundary. States with equal sums have one ID.
    if code.dtype != np.uint8 or np.shape(lut) != (17,):
        raise ValueError('expected byte visibility codes and a 17-entry response table')
    seen = _observed_codes(code)
    if seen[17:].any():
        raise ValueError('invalid visibility code')
    states = np.flatnonzero(seen[:16])
    values,inverse=np.unique(np.asarray(lut)[states],return_inverse=True)
    mapping=np.full(17,len(values),dtype=np.uint8)
    mapping[states]=inverse
    return mapping[code],values


def observed_features(levels,values,device):
    idx=torch.from_numpy(levels).to(device)
    solid=idx==len(values)
    # Process XYZ pooling in thin Z slabs; the one-plane halo keeps seam edges exact.
    side=len(levels); step=side//32
    table=torch.as_tensor(np.r_[values,0.],device=device)
    output=torch.empty((4,32,32,32),device=device)
    import torch.nn.functional as F
    for z in range(0,side,step*4):
        end=min(z+step*4,side); lo=max(0,z-1); hi=min(side,end+1)
        block=table[idx[lo:hi].long()]; obs=solid[lo:hi]
        edge=boundary(block,obs)
        sl=slice(z-lo,end-lo)
        for j,v in enumerate((block[sl]*.25,block[sl].square()/16,obs[sl],edge[sl])):
            output[j,:,:,z//step:end//step]=F.avg_pool3d(v[None,None].float(),step)[0,0].transpose(0,2)*255
    return output


def layer_features(mask,solid,device):
    # Split large tensors along pooling boundaries; all boundary comparisons include the halo.
    import torch.nn.functional as F
    m=torch.from_numpy(mask).to(device); s=torch.from_numpy(solid).to(device)
    side=len(mask); step=side//32
    out=torch.empty((4,32,32,32),device=device)
    for z in range(0,side,4*step):
        end=min(z+4*step,side); lo=max(0,z-1); hi=min(side,end+1)
        sl=slice(z-lo,end-lo); mm=m[lo:hi]; ss=s[lo:hi];edge=boundary(mm,ss)
        for j,v in enumerate(((mm & ~ss)[sl],(~mm & ~ss)[sl],ss[sl],edge[sl])):
            out[j,:,:,z//step:end//step]=(F.avg_pool3d(v[None,None].float(),step)[0,0].transpose(0,2)*255+.5).floor()
    return out
