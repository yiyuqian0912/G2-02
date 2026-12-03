"""Bounded CPU/Gloo metadata transport, separate from NCCL model collectives.

Only trusted ranks in this job exchange pickle payloads. Header exchange uses
fixed-size CPU tensors; lengths and phase order are checked BEFORE allocating
payload storage. Evaluation rows travel in batches, not one padded CUDA blob.
"""
from datetime import timedelta
import hashlib
import math
import os
import pickle
import torch
import torch.distributed as dist

CHUNK_BYTES=4*1024*1024
MAX_PAYLOAD_BYTES=512*1024*1024
ROW_BATCH=512
_group=None
_default=None
_sequence=0


def initialize_control_group():
    global _group,_default,_sequence
    if not dist.is_initialized():raise RuntimeError('distributed process group is not initialized')
    if _group is not None and _default is dist.group.WORLD:return _group
    if not dist.is_gloo_available():raise RuntimeError('CPU/Gloo support is required for RL metadata transport')
    minutes=int(os.environ.get('RIND_RL_CONTROL_TIMEOUT_MINUTES','60'))
    if minutes<1:raise ValueError('RIND_RL_CONTROL_TIMEOUT_MINUTES must be positive')
    _group=dist.new_group(backend='gloo',timeout=timedelta(minutes=minutes))
    _default=dist.group.WORLD;_sequence=0
    return _group


def close_control_group():
    global _group,_default,_sequence
    group=_group;same=_default is dist.group.WORLD
    _group=None;_default=None;_sequence=0
    if group is not None and same and dist.is_initialized():dist.destroy_process_group(group)


def _digest(data):return int.from_bytes(hashlib.sha256(data).digest()[:8],'little')&((1<<63)-1)


def validate_headers(headers,operation,sequence,phase):
    expected=[operation,sequence,_digest(phase.encode())]
    for rank,row in enumerate(headers):
        if len(row)!=6 or row[:3]!=expected:
            raise RuntimeError(f'RL control phase mismatch at {phase!r}: expected {expected}, rank {rank} sent {row}')
        if not 0<=row[3]<=MAX_PAYLOAD_BYTES:
            raise RuntimeError(f'RL control invalid payload length at {phase!r}: rank {rank} bytes={row[3]}')
    failed=[rank for rank,row in enumerate(headers) if row[4]]
    if failed:raise RuntimeError(f'RL control serialization/transfer failed at {phase!r} on ranks {failed}')


def _headers(operation,phase,payload=b'',error=False):
    global _sequence
    group=initialize_control_group();sequence=_sequence;_sequence+=1
    header=torch.tensor([operation,sequence,_digest(phase.encode()),len(payload),int(error),_digest(payload)],dtype=torch.int64,device='cpu')
    received=[torch.empty_like(header) for _ in range(dist.get_world_size())]
    dist.all_gather(received,header,group=group)
    rows=[x.tolist() for x in received]
    validate_headers(rows,operation,sequence,phase)
    return rows,group


def _encode(value):
    try:
        data=pickle.dumps(value,protocol=4)
        if len(data)>MAX_PAYLOAD_BYTES:raise ValueError('metadata exceeds per-message limit; split it into batches')
        return data,None
    except Exception as error:return b'',error


def _send(data,destination,group):
    view=memoryview(data)
    for offset in range(0,len(data),CHUNK_BYTES):
        chunk=torch.frombuffer(bytearray(view[offset:offset+CHUNK_BYTES]),dtype=torch.uint8)
        dist.send(chunk,dst=destination,group=group)


def _receive(size,source,group):
    data=bytearray()
    for offset in range(0,size,CHUNK_BYTES):
        chunk=torch.empty(min(CHUNK_BYTES,size-offset),dtype=torch.uint8,device='cpu')
        dist.recv(chunk,src=source,group=group)
        data.extend(chunk.numpy().tobytes())
    return data


def control_barrier(phase,error=None):
    if dist.is_initialized() and dist.get_world_size()>1:
        try:_headers(3,phase,error=error is not None)
        except Exception as failure:raise failure from error


def gather_metadata(value,rank,world,phase):
    if world==1:return [value]
    data,error=_encode(value)
    try:headers,group=_headers(1,phase,data,error is not None)
    except Exception as failure:raise failure from error
    result=[None]*world if rank==0 else None;transfer_error=None
    if rank==0:
        result[0]=value
        for source in range(1,world):
            received=_receive(headers[source][3],source,group)
            try:
                if _digest(received)!=headers[source][5]:raise ValueError('metadata checksum mismatch')
                result[source]=pickle.loads(received)
            except Exception as failure:transfer_error=failure
    else:_send(data,0,group)
    control_barrier(phase+'/received',transfer_error)
    return result


def broadcast_metadata(value,rank,world,phase):
    if world==1:return value
    data,error=_encode(value) if rank==0 else (b'',None)
    try:headers,group=_headers(2,phase,data,error is not None)
    except Exception as failure:raise failure from error
    result=value;transfer_error=None
    if rank==0:
        for target in range(1,world):_send(data,target,group)
    else:
        received=_receive(headers[0][3],0,group)
        try:
            if _digest(received)!=headers[0][5]:raise ValueError('metadata checksum mismatch')
            result=pickle.loads(received)
        except Exception as failure:transfer_error=failure
    control_barrier(phase+'/received',transfer_error)
    return result


def gather_rows(rows,rank,world,phase):
    if world==1:return rows
    counts=gather_metadata(len(rows),rank,world,phase+'/counts')
    rounds=max((math.ceil(n/ROW_BATCH) for n in counts),default=0) if rank==0 else None
    rounds=broadcast_metadata(rounds,rank,world,phase+'/batches')
    pieces=[[] for _ in range(world)] if rank==0 else None
    for index in range(rounds):
        batch=gather_metadata(rows[index*ROW_BATCH:(index+1)*ROW_BATCH],rank,world,f'{phase}/batch-{index}')
        if rank==0:
            for target,part in zip(pieces,batch):target.extend(part)
    return [row for part in pieces for row in part] if rank==0 else []


def communication_probe(device,rank,world,rounds=3):
    """Small real-backend smoke test; does not read data, models or outputs."""
    for step in range(rounds):
        value=torch.tensor(float(rank+1),device=device)
        if world>1:dist.all_reduce(value)
        if float(value)!=world*(world+1)/2:raise RuntimeError('numeric all-reduce probe failed')
        payload=dict(rank=rank,step=step,rows=list(range(rank+1)))
        gathered=gather_metadata(payload,rank,world,f'probe/{step}/objects')
        if rank==0 and gathered!=[dict(rank=r,step=step,rows=list(range(r+1))) for r in range(world)]:
            raise RuntimeError('metadata round-trip probe failed')
        received=broadcast_metadata(dict(step=step),rank,world,f'probe/{step}/broadcast')
        if received!=dict(step=step):raise RuntimeError('metadata broadcast probe failed')
        transport='CPU/Gloo' if world>1 else 'local (single rank; cross-rank transport not tested)'
        print(f'[rank {rank}] communication probe {step+1}/{rounds} passed | tensors={device.type} | metadata={transport}',flush=True)
