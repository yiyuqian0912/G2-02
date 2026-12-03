"""Connect three finished student checkpoints to the observation policy."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys

import numpy as np

from scene import ZONE, STRENGTH_SEED
from train import atomic, checkpoint_load

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'decomposition'))
from graph_data import physical_records, physical_signature
from model import Decomposer


def read_weights(path,expected_sha=None):
    # Hash and deserialize the same bytes even if an upstream best checkpoint changes.
    data=path.read_bytes()
    digest=sha256(data).hexdigest()
    if expected_sha and digest!=expected_sha:
        raise ValueError(f'checkpoint differs from the locator report: {path}')
    state=checkpoint_load(BytesIO(data),'cpu')
    return data,state,dict(sha256=digest,epoch=int(state['epoch']))


def prepare(a,freeze_scenes):
    upstream=a.locator_run.resolve()
    decomposition=a.decomposition_run.resolve()
    if a.output in (upstream,decomposition) or a.output==a.root or a.root in a.output.parents:
        raise ValueError('choose a dedicated RL output outside the dataset and training runs')
    config=dict(schema=1,experiment='learned_decomposition_ppo_v1',seed=a.seed,root=str(a.root),
                side=a.side,initial=a.initial,max_tile=a.max_tile,beta=a.beta,zone=ZONE,
                renderer=a.renderer,scene_limit=a.scene_limit,locator_run=str(upstream),
                decomposition_run=str(decomposition))
    if a.budget_percent:
        from active import voxel_budget
        config.update(experiment='learned_decomposition_multibudget_ppo_v1',budget_percents=a.budget_percent,
                      budget_voxels={str(p):voxel_budget(p) for p in a.budget_percent})
    frozen=a.output/'frozen'
    protocol_path=a.output/'protocol.json'
    manifest=a.output/'scenes.json'
    if protocol_path.exists() and manifest.exists():
        previous=json.loads(protocol_path.read_text())
        if any(previous.get(k)!=v for k,v in config.items()) or 'frozen_students' not in previous:
            raise ValueError('RL experiment settings changed; choose another output')
        if json.loads(manifest.read_text())['protocol']!=previous:
            raise ValueError('RL scene list and protocol differ')
        for name,record in previous['frozen_students'].items():
            if sha256((frozen/f'{name}.pt').read_bytes()).hexdigest()!=record['sha256']:
                raise ValueError(f'frozen {name} checkpoint changed')
        return
    with np.load(upstream/'teacher_snapshot.npz',allow_pickle=False) as z:
        if Path(str(z['root'])).resolve()!=a.root:
            raise ValueError('locator snapshot and RL dataset roots differ')
        table=z['scenes']
        report=json.loads(str(z['report']))
    signature=sha256(table.tobytes()).hexdigest()
    if not len(table) or len(table)<a.require_scenes:
        raise ValueError('insufficient certified scenes in the locator snapshot')
    registry=json.loads((upstream/'pretrain/locators.json').read_text())
    inventory=json.loads((decomposition/'inventory.json').read_text())
    source_rows=physical_records(a.root,inventory['scenes'])
    if physical_signature(source_rows)!=inventory['physical'] or inventory['strength_seed']!=STRENGTH_SEED:
        raise ValueError('decomposition dataset or strength protocol differs from the RL archive')
    # Verify the common held-out split even if the pretraining corpora are different sizes.
    slots={slot:(sid,digest,fold) for slot,sid,digest,fold in source_rows}
    overlap=0
    for row in table:
        slot=int(row['slot'])
        if slot in slots:
            overlap+=1
            if slots[slot]!=(row['id'].decode(),row['physical'].decode(),int(row['split'])):
                raise ValueError(f'decomposer and locator disagree on scene or split at slot {slot}')
    if not overlap:
        raise ValueError('training archives have no shared scene identities')
    weights={}
    payload={}
    for arm in ('single','direct'):
        entry=registry[arm]
        source=(upstream/entry['checkpoint']).resolve()
        source.relative_to(upstream)
        payload[arm],st,weights[arm]=read_weights(source,entry['sha256'])
        if st['epoch']!=entry['best_epoch'] or st['recipe']['snapshot']!=entry['snapshot']:
            raise ValueError(f'inconsistent {arm} locator metadata')
        if entry['snapshot']!=signature:
            if arm!='single' or not entry.get('reused_archive'):
                raise ValueError('locator and teacher snapshot differ')
            old=json.loads((upstream/'archive_single.json').read_text())
            if old['sha256']!=entry['sha256'] or old['snapshot']!=entry['snapshot']:
                raise ValueError('inconsistent previously pinned single locator')
    payload['decomposition'],st,weights['decomposition']=read_weights(decomposition/'best.pt')
    if st['recipe']['labels']!=inventory['signature']:
        raise ValueError('decomposition checkpoint and RDS training labels differ')
    config.update(frozen_students=weights,snapshot=signature,labels=inventory['signature'])
    if protocol_path.exists() and json.loads(protocol_path.read_text())!=config:
        raise ValueError('interrupted RL preparation belongs to a different protocol')
    frozen.mkdir(exist_ok=True)
    for name,data in payload.items():
        atomic(frozen/f'{name}.pt',lambda f:f.write(data))
    freeze_scenes(a,table,report,config)


def load_decomposer(output,device):
    state=checkpoint_load(output/'frozen/decomposition.pt','cpu')
    model=Decomposer(state['recipe']['slots'],state['recipe']['hidden'])
    model.load_state_dict(state['model'])
    return model.to(device).eval().requires_grad_(False)
