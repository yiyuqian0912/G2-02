"""Native-resolution RDS supervision, compressed on equal-response connected regions."""
from collections import Counter, OrderedDict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import multiprocessing as mp
from pathlib import Path
import sys

import numpy as np
import torch
from numba import njit

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent/'budget')]
from locator_data import SPLITS, records
from rind3d_100k.storage import SceneFile, scene_path
from v3_windows import STRENGTH_SEED
from fields import strengths, file_sha
from scene import observed
from peeling import RDS_SHA256, RunGraph, peel_window
from train import atomic, save_json

TOL = 1e-9
CAPACITY = 32
SHARD_SCENES = 32
FEATURES = 12


@njit(cache=True)
def geometry(offsets, ends, free, regions, n, side):
    volume = np.zeros(n, np.int64)
    center = np.zeros((n, 3), np.float64)
    lo = np.full((n, 3), side, np.int32)
    hi = np.zeros((n, 3), np.int32)
    k = 0
    for row in range(len(offsets)-1):
        z, y = divmod(row, side)
        x = 0
        for run in range(offsets[row], offsets[row+1]):
            stop = np.int64(ends[run])
            if free[run]:
                i = regions[k]
                k += 1
                width = stop-x
                volume[i] += width
                for axis, a, b in ((0,x,stop), (1,y,y+1), (2,z,z+1)):
                    center[i,axis] += (a+b)*.5*width
                    lo[i,axis] = min(lo[i,axis], a)
                    hi[i,axis] = max(hi[i,axis], b)
            x = stop
    return volume, center, lo, hi


def observation_features(g):
    """Only features of the measured scalar field and free-space geometry."""
    n = len(g.value)
    side = g.side
    vol, center, lo, hi = geometry(g.offset,g.end,g.free,g.region,n,side)
    f = np.column_stack((g.value/4, np.log1p(vol)/np.log1p(side**3), vol/side**3,
                         center/(vol[:,None]*side), lo/side, hi/side)).astype(np.float32)
    edge = np.stack((g.low, g.high), axis=1).astype(np.int32)
    desc = np.array([np.log1p(n), np.log1p(len(np.unique(g.value))), g.value.max()/4,
                     side/256], np.float32)
    return dict(x=f, y=g.value, volume=vol.astype(np.int32), edge=edge, faces=g.count.astype(np.int32), desc=desc)


def scene_windows(root, rec):
    slot, scene_id, digest, fold = rec
    path = scene_path(root, slot)
    if file_sha(path) != digest:
        raise ValueError(f'physical archive hash mismatch at slot {slot}')
    scene = SceneFile(path)
    if scene.meta['scene_id'] != scene_id or not 1 <= scene.k <= 4:
        raise ValueError(f'invalid scene at slot {slot}')
    amps = strengths(STRENGTH_SEED, slot, scene.k)
    lut = np.array([sum(a for j,a in enumerate(amps) if bits & (1<<j)) for bits in range(16)] + [0.])
    for w, window in enumerate(scene.W):
        side = int(window['L'])
        code = np.zeros((side,)*3, np.uint8)
        for j in range(scene.k):
            code |= scene.crop(w,j).astype(np.uint8) << j
        code[scene.crop(w,-1)] = 16
        levels, values = observed(code,lut)
        del code
        if not len(values) or np.ptp(values) <= TOL:
            yield 'constant_response', None
            continue
        result = peel_window(levels, values, TOL, CAPACITY)
        if result.status != 'complete':
            yield result.reason, None
            continue
        item = observation_features(result.graph)
        # One membership bit per extracted mask. Uniform layers inside mixed windows count too.
        bits = np.zeros(len(item['y']), np.uint32)
        for j, mask in enumerate(result.masks):
            bits |= mask.astype(np.uint32) << j
        a = np.zeros(CAPACITY, np.float64)
        a[:len(result.masks)] = result.intensities
        item.update(bits=bits, a=a, row=(slot,w,side,fold,len(result.masks)))
        yield 'complete', item


def shard_job(job):
    root, path, rows, signature = job
    if not path.exists():
        items, reasons = [], Counter()
        for rec in rows:
            for reason, item in scene_windows(root, rec):
                reasons[reason] += 1
                if item is not None:
                    items.append(item)
        cols = {}
        for key in ('x','y','volume','bits','edge','faces'):
            if items:
                cols[key] = np.concatenate([i[key] for i in items])
        for key in ('a','desc'):
            if items:
                cols[key] = np.stack([i[key] for i in items])
        for key,ptr in [('y','node_ptr'),('edge','edge_ptr')]:
            cols[ptr] = np.cumsum([0]+[len(i[key]) for i in items])
        cols['rows'] = np.asarray([i['row'] for i in items],np.int32).reshape(-1,5)
        atomic(path, lambda f: np.savez_compressed(f, **cols, signature=signature, reasons=json.dumps(reasons)))
    with np.load(path, allow_pickle=False) as z:
        if str(z['signature']) != signature:
            raise ValueError(f'incompatible RDS shard {path}')
        return z['rows'], json.loads(str(z['reasons']))


def shard_path(out, i):
    return out/'shards'/f'{i:05d}.npz'


def physical_records(root,limit):
    slots, ids = {}, set()
    for r in records(root/'manifest'/'physical.jsonl'):
        if r['status'] != 'accepted':
            continue
        slot, identity = int(r['slot']), r['scene_id']
        bucket = int(sha256(identity.encode()).hexdigest(),16) % 100
        record = (slot,identity,r['sha256'],0 if bucket < 80 else int(bucket >= 90)+1)
        if slot in slots and slots[slot] == record:
            continue
        if slot in slots or identity in ids:
            raise ValueError(f'duplicate scene identity or conflicting slot {slot}')
        slots[slot] = record
        ids.add(identity)
    rows = sorted(slots.values())
    return rows[:limit] if limit else rows


def physical_signature(rows):
    return sha256(json.dumps(rows,separators=(',',':')).encode()).hexdigest()


def prepare(args):
    root, out = args.root, args.output
    rows = physical_records(root,args.scene_limit)
    if len(rows) < args.require_scenes or not rows:
        raise ValueError(f'found {len(rows)} accepted scenes, require {args.require_scenes}')
    manifest_sha = physical_signature(rows)
    recipe = dict(schema=1, physical=manifest_sha, scenes=len(rows), strength_seed=STRENGTH_SEED,
                  tolerance=TOL, rds_sha256=RDS_SHA256, shard_scenes=SHARD_SCENES)
    protocol = out/'labels_protocol.json'
    if protocol.exists() and json.loads(protocol.read_text()) != recipe:
        raise ValueError('label snapshot or protocol changed; use a separate output directory')
    if not protocol.exists():
        save_json(protocol, recipe)
    signature = sha256(json.dumps(recipe,sort_keys=True).encode()).hexdigest()
    (out/'shards').mkdir(exist_ok=True)
    jobs = [(root,shard_path(out,i),rows[j:j+SHARD_SCENES],signature)
            for i,j in enumerate(range(0,len(rows),SHARD_SCENES))]
    inventory = out/'inventory.json'
    index = out/'windows.npy'
    if inventory.is_file() and index.is_file():
        published = json.loads(inventory.read_text())
        if (published['signature']==signature and published.get('index_sha256')==file_sha(index)
                and all(path.is_file() for _,path,_,_ in jobs)):
            print(f"Reusing RDS cache | scenes={len(rows)} | windows={published['status']['complete']}",flush=True)
            return
    pool = (ProcessPoolExecutor(args.label_workers, mp_context=mp.get_context('spawn'))
            if args.label_workers>1 and len(jobs)>1 else None)
    parts, totals = [], Counter()
    try:
        for shard,(data,reasons) in enumerate((pool.map if pool else map)(shard_job, jobs)):
            keys = np.column_stack((np.full(len(data),shard),np.arange(len(data)),data)).astype(np.int32)
            parts.append(keys)
            totals.update(reasons)
            if shard % 10 == 0 or shard+1 == len(jobs):
                print(f'RDS shards {shard+1}/{len(jobs)} | usable windows={totals["complete"]}',flush=True)
    finally:
        if pool:
            pool.shutdown()
    table = np.concatenate(parts)
    groups = {}
    for fold,name in enumerate(SPLITS):
        part = table[table[:,5]==fold]
        groups[name] = dict(scenes=len(np.unique(part[:,2])), windows=len(part),
                            by_layers=dict(Counter(map(int,part[:,6]))), by_side=dict(Counter(map(int,part[:,4]))))
        if not len(part):
            raise ValueError(f'{name} has no usable windows; increase --scene-limit')
    atomic(index, lambda f: np.save(f,table))
    save_json(inventory, dict(**recipe,signature=signature,index_sha256=file_sha(index),status=dict(totals),splits=groups))
    print(json.dumps(groups), flush=True)


class GraphDataset(torch.utils.data.Dataset):
    def __init__(self,out,table,fold):
        self.out = out
        self.keys = table[table[:,5]==fold]
        self.cache = OrderedDict()

    def __len__(self):
        return len(self.keys)

    def __getitem__(self,idx):
        shard, w, _, _, _, _, count = self.keys[max(idx,0)]
        if shard not in self.cache:
            with np.load(shard_path(self.out,shard),allow_pickle=False) as f:
                self.cache[shard] = {k:f[k] for k in ('node_ptr','edge_ptr','x','y','volume','edge','faces','bits','a','desc')}
            if len(self.cache)>16:
                self.cache.popitem(last=False)
        self.cache.move_to_end(shard)
        z = self.cache[shard]
        ns = slice(*z['node_ptr'][w:w+2])
        es = slice(*z['edge_ptr'][w:w+2])
        return dict(x=z['x'][ns],y=z['y'][ns],volume=z['volume'][ns],edge=z['edge'][es],faces=z['faces'][es],
                    desc=z['desc'][w],bits=z['bits'][ns],a=z['a'][w,:count],valid=idx>=0)


def collate(items):
    b = len(items)
    n = max(len(i['y']) for i in items)
    r = max(len(i.get('a',())) for i in items)
    x = np.zeros((b,n,FEATURES),np.float32)
    y = np.zeros((b,n),np.float64)
    volume = np.zeros((b,n),np.int32)
    targets = np.zeros((b,r,n),bool)
    amp = np.zeros((b,r),np.float64)
    edges, faces = [], []
    for j,i in enumerate(items):
        m = len(i['y'])
        x[j,:m], y[j,:m], volume[j,:m] = i['x'],i['y'],i['volume']
        edges.append(i['edge']+j*n)
        faces.append(i['faces'])
        if 'a' in i:
            num = len(i['a'])
            targets[j,:num,:m] = ((i['bits'][None] >> np.arange(num,dtype=np.uint32)[:,None]) & 1).astype(bool)
            amp[j,:num] = i['a']
    return {k:torch.from_numpy(v) for k,v in dict(x=x,y=y,volume=volume,desc=np.stack([i['desc'] for i in items]),
            edge=np.concatenate(edges).T.astype(np.int64),faces=np.concatenate(faces).astype(np.float32),
            target=targets,amp=amp,valid=np.array([i.get('valid',True) for i in items])).items()}


def microbatches(items, node_budget):
    """Group similar graphs inside one optimizer batch. Each window is used exactly once."""
    sorted_items = sorted(items,key=lambda i:len(i['y']))
    groups = []
    start = 0
    for j,item in enumerate(sorted_items):
        n = len(item['y'])
        if j>start and ((j-start+1)*n>node_budget or n>max(16,4*len(sorted_items[start]['y']))):
            groups.append(collate(sorted_items[start:j]))
            start = j
    groups.append(collate(sorted_items[start:]))
    return groups
