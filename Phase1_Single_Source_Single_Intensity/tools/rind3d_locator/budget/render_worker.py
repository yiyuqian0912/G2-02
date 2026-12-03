"""Persistent certified simulator. Sent boxes are the only measurements returned."""
import itertools
import json
import struct
import sys
import zlib
from pathlib import Path
import numpy as np


def render_bound(sources, origin, size):
    # Native 32 and 64 outputs both have a 64³ padded little-endian ZYX layout.
    core = size // 64 * 64
    blocks = [(64, list(itertools.product(range(0,core,64), repeat=3)))]
    if core < size:
        blocks.append((32, [o for o in itertools.product(range(0,size,32), repeat=3) if max(o)>=core]))
    code = np.zeros((size,)*3,np.uint8)
    for tile, boxes in blocks:
        offsets = np.asarray(boxes,np.int32)
        for j,source in enumerate(sources):
            for start in range(0,len(offsets),32):
                off = offsets[start:start+32]
                pairs = source.packed_batch(off+origin,tile,1024)
                for (x,y,z),(lit,solid) in zip(off,pairs,strict=True):
                    part = code[z:z+tile,y:y+tile,x:x+tile]
                    def unpack(buf):
                        bits=np.unpackbits(np.frombuffer(buf,np.uint8),bitorder='little')
                        return bits.reshape((64,)*3)[:tile,:tile,:tile]
                    part |= unpack(lit) << j
                    if j==0:
                        part |= unpack(solid) << 4
    return code


def serve(root):
    from rind3d.rendering.backends import BackendFactory
    from rind3d_1k.physical import POLICY
    from rind3d_100k.storage import SceneFile, scene_path
    factory=BackendFactory(cuda_batch=32,geometry_cache=1)
    checked=False
    slot=None
    bound=[]
    for line in sys.stdin:
        new_slot,origin,size=json.loads(line)
        if slot!=new_slot:
            for source in bound:
                source.close()
            scene=SceneFile(scene_path(root,new_slot))
            geom=scene.geometry()
            bound=[factory.source(geom,s,'cuda_certified',POLICY) for s in scene.sources()]
            if any(s.backend!='cuda_certified' for s in bound):
                raise RuntimeError('certified CUDA renderer required')
            if not checked:
                # Validate axes, bit order, all sources and SOLID against a saved observation.
                w=int(np.argmin(scene.W['L']))
                edge=int(scene.W[w]['L'])
                actual=render_bound(bound,scene.origin(w),edge)
                expected=scene.crop(w,-1).astype(np.uint8)<<4
                for j in range(scene.k):
                    expected |= scene.crop(w,j).astype(np.uint8)<<j
                if not np.array_equal(actual,expected):
                    raise ValueError(f'native render differs from archived scene {new_slot}, window {w}')
                print(f'CUDA render verified on archived slot={new_slot}, window={w}, side={edge}',file=sys.stderr)
                checked=True
            slot=new_slot
        code=render_bound(bound,np.asarray(origin,np.int32),size)
        blob=zlib.compress(memoryview(code),1)
        sys.stdout.buffer.write(struct.pack('<Q',len(blob))+blob)
        sys.stdout.buffer.flush()


if __name__=='__main__':
    serve(Path(sys.argv[1]))
