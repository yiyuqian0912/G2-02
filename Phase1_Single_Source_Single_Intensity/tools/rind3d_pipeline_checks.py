#!/usr/bin/env python3
"""Checks/seeding for the unattended workflow; no changes to the scientific engine."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import struct
import sys
import time


def rows(path):
    if not path.exists():return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def check(root, expected):
    verification=json.loads((root/'VERIFY.json').read_text())
    if verification.get('ok') is not True:raise RuntimeError('Integrity verification did not pass')
    records={int(r['slot']):r for r in rows(root/'manifest/physical.jsonl') if r.get('status')=='accepted'}
    if set(records)!=set(range(expected)):raise RuntimeError('Expected {} accepted slots, found {}'.format(expected,len(records)))
    consolidated={int(r['slot']):r for r in rows(root/'labels/consolidated.jsonl')}
    certified=0;informative=0;status_counts={}
    for slot,record in records.items():
        windows=record.get('windows',[])
        if len(windows)!=12:raise RuntimeError('Scene {} does not have 12 windows'.format(slot))
        inf=sum(bin(int(w[1])).count('1') for w in windows)
        status=consolidated.get(slot,{}).get('statuses',{})
        if set(status)-{'certified','certified_stat','not_computed'}:
            raise RuntimeError('Scene {} has incomplete/failed labels: {}'.format(slot,status))
        valid=status.get('certified',0)+status.get('certified_stat',0)
        if valid!=inf or sum(status.values())!=len(windows)*int(record['k']):
            raise RuntimeError('Scene {} label coverage is incomplete'.format(slot))
        informative+=inf;certified+=valid
        for key,value in status.items():status_counts[key]=status_counts.get(key,0)+value
    if informative==0:raise RuntimeError('No informative teacher channels were generated')
    out=dict(ok=True,accepted_scenes=len(records),windows=12*len(records),informative_channels=informative,
             certified_labels=certified,status_counts=status_counts,checked_unix=time.time())
    (root/'GENERATION_COMPLETE.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out),flush=True)
    return out


def seed(canary, full):
    if canary.resolve()==full.resolve():raise RuntimeError('Canary and full roots must be distinct')
    completed=json.loads((canary/'GENERATION_COMPLETE.json').read_text())
    if completed.get('ok') is not True or completed.get('accepted_scenes')!=256:
        raise RuntimeError('Seed source must be the verified complete 256-scene canary')
    marker=full/'SEED_IN_PROGRESS.json'
    if (full/'CODE.json').exists() and not marker.exists():
        if (full/'CODE.json').read_bytes()!=(canary/'CODE.json').read_bytes():raise RuntimeError('Full root uses different code')
        if (full/'CONTRACT.json').read_bytes()!=(canary/'CONTRACT.json').read_bytes():raise RuntimeError('Full root uses different contract')
        print('Existing full root: resume without overwriting its records',flush=True);return
    if full.exists() and any(full.iterdir()) and not marker.exists():
        raise RuntimeError('Full root is nonempty and is not a recognized resumable campaign')
    full.mkdir(parents=True,exist_ok=True)
    if marker.exists() and json.loads(marker.read_text())['canary']!=str(canary.resolve()):
        raise RuntimeError('Partial seed belongs to another canary')
    marker.write_text(json.dumps(dict(canary=str(canary.resolve()))))
    for name in ['CODE.json','CONTRACT.json']:
        shutil.copy2(canary/name,full/name)
    for name in ['manifest','plans','scenes','labels']:
        source=canary/name
        if source.exists():shutil.copytree(source,full/name,dirs_exist_ok=True)
    (full/'SEEDED_FROM_CANARY.json').write_text(json.dumps(dict(canary=str(canary.resolve()),scenes=256,time=time.time()),indent=2)+'\n')
    marker.unlink()
    print('Seeded full campaign from the 256 scenes and their label journals; they will be reused',flush=True)


def stream_journal(path):
    """Same record format as storage.iter_journal, bounded to one payload in memory.

    Report/ignore an uncommitted torn tail, as the resumable journal permits;
    reject checksum corruption in complete records. Engine code is unchanged.
    """
    with Path(path).open('rb') as stream:
        while True:
            prefix=stream.read(8)
            if not prefix:return
            if len(prefix)!=8:
                print('Ignored uncommitted journal tail: '+str(path),flush=True);return
            if prefix[:4]!=b'R3LJ':raise RuntimeError('Invalid journal header: '+str(path))
            size=struct.unpack('<I',prefix[4:])[0]
            if size>1024*1024:raise RuntimeError('Invalid journal header length')
            raw=stream.read(size)
            if len(raw)!=size:
                print('Ignored uncommitted journal header tail: '+str(path),flush=True);return
            header=json.loads(raw)
            length=int(header['n'])
            if not 0<=length<=512*1024*1024:raise RuntimeError('Invalid FastLabel journal payload length')
            payload=stream.read(length)
            if len(payload)!=length:
                print('Ignored uncommitted journal payload tail: '+str(path),flush=True);return
            if hashlib.sha256(payload).hexdigest()!=header['sha256']:
                raise RuntimeError('Corrupt journal payload: '+str(path))
            yield header['key'],payload


def verify(root, workers, physics_every, deep_every):
    project=Path(__file__).resolve().parent
    sys.path[:0]=[str(project/'RIND3D_Dataset100K/scripts'),str(project/'RIND3D_Dataset100K'),
                  str(project/'RIND3D_Dataset1K'),str(project/'RIND3D_Posterior/src')]
    import rind3d_100k.storage as storage
    storage.iter_journal=stream_journal
    import verify_root
    sys.argv=['verify_root.py',str(root),'--labels','--workers',str(workers),
              '--physics-every',str(physics_every),'--deep-every',str(deep_every)]
    verify_root.main()


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='action',required=True)
    c=sub.add_parser('check');c.add_argument('root',type=Path);c.add_argument('count',type=int)
    s=sub.add_parser('seed');s.add_argument('canary',type=Path);s.add_argument('full',type=Path)
    v=sub.add_parser('verify');v.add_argument('root',type=Path);v.add_argument('--workers',type=int,default=8)
    v.add_argument('--physics-every',type=int,default=8);v.add_argument('--deep-every',type=int,default=32)
    a=p.parse_args()
    if a.action=='check':check(a.root,a.count)
    elif a.action=='seed':seed(a.canary,a.full)
    else:verify(a.root,a.workers,a.physics_every,a.deep_every)


if __name__=='__main__':main()
