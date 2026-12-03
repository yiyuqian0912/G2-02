"""Paired, window-level scores on the same fused field for both locator arms."""
import json
import numpy as np
import torch

from metrics import CELL_SIDE, RADII, cells_xyz, hdr_threshold, local_ball, uniform_probability
from student import NFINE
from train import divide, save_json


def checked_ce(lp, cells, q):
    ce = -(q * lp[cells]).sum()
    if not torch.isfinite(ce) or not torch.isfinite(lp.exp().sum()) or abs(float(lp.exp().double().sum())-1) > 2e-5:
        raise ValueError('invalid predicted field or teacher outside predicted support')
    return float(ce)


def scores(fields, row, origin, side):
    device = origin.device
    c = torch.as_tensor(row['target'][0], device=device, dtype=torch.long)
    q = torch.as_tensor(row['target'][1], device=device)
    xyz = cells_xyz(c)
    uniform = uniform_probability(xyz, origin, side)
    base_ce = float(-(q*uniform.log()).sum())
    h = float(torch.special.entr(q).sum())
    qhdr = q >= hdr_threshold(q)
    start = xyz*CELL_SIDE
    outside = ((start+CELL_SIDE <= origin) | (start >= origin+side)).any(-1)
    touching = ((origin+side+CELL_SIDE-1)//CELL_SIDE - origin//CELL_SIDE).prod()
    base_dice = float(2*(qhdr & outside).sum()/(NFINE**3-touching+qhdr.sum()))
    result = dict(uniform_ce=base_ce, teacher_entropy=h, uniform_dice90=base_dice)
    masses = {}
    for name, lp in fields.items():
        ce = checked_ce(lp, c, q)
        p = lp.exp()
        phdr = p >= hdr_threshold(p)
        dice = float(2*(phdr[c] & qhdr).sum()/(phdr.sum()+qhdr.sum()))
        result.update({name+'_ce':ce, name+'_ce_gain':base_ce-ce, name+'_kl':ce-h,
                       name+'_dice90':dice, name+'_dice90_gain':dice-base_dice})
        masses[name] = p
    # Arithmetic mean of mass inside each individually labeled source's sphere.
    for source in row['xyz']:
        ball, d2 = local_ball(source, device)
        idx = (ball[:,0]*NFINE+ball[:,1])*NFINE+ball[:,2]
        uq = uniform_probability(ball, origin, side)
        teacher_dist = ((xyz+.5)*CELL_SIDE-torch.as_tensor(source,device=device)).square().sum(-1)
        for r in RADII:
            select = d2 <= r*r
            values = {name: float(p[idx[select]].double().sum()) for name,p in masses.items()}
            values.update(uniform=float(uq[select].sum()),teacher=float(q[teacher_dist <= r*r].sum()))
            for name, v in values.items():
                key = f'{name}_mass_r{r}'
                result[key] = result.get(key,0.) + v/len(row['xyz'])
    for name in fields:
        for r in RADII:
            result[f'{name}_mass_gain_r{r}'] = result[f'{name}_mass_r{r}']-result[f'uniform_mass_r{r}']
    for key in ('ce_gain','dice90',*(f'mass_r{r}' for r in RADII)):
        result['decomposed_minus_direct_'+key] = result['decomposed_'+key]-result['direct_'+key]
    return result


def combine(out, world, dataset, signature, epochs, seed):
    by_scene, by_count, by_k, names = {}, {}, {}, None
    n = 0
    merged = out/'paired_test.jsonl'
    tmp = merged.with_suffix('.tmp')
    with tmp.open('w') as dst:
        for rank in range(world):
            with (out/f'.paired-{rank}.jsonl').open() as src:
                for line in src:
                    record = json.loads(line)
                    names = list(record['scores']) if names is None else names
                    row = np.array([record['scores'][k] for k in names]+[1.])
                    for bins,key in ((by_scene,record['slot']), (by_count,record['labeled_sources']), (by_k,record['scene_sources'])):
                        if key not in bins:
                            bins[key] = np.zeros_like(row)
                        bins[key] += row
                    dst.write(line)
                    n += 1
    if n != len(dataset):
        raise ValueError(f'evaluated {n}/{len(dataset)} windows')
    tmp.replace(merged)
    def summary(s):
        x = dict(zip(names, s[:-1]/s[-1]))
        for arm in ('direct','decomposed'):
            x[arm+'_information_recovery'] = divide(x[arm+'_ce_gain'], x['uniform_ce']-x['teacher_entropy'])
        return x
    matrix = np.stack(list(by_scene.values()))
    macro = matrix/matrix[:,-1:]
    interested = [k for k in names if k.startswith('decomposed_minus_direct') or 'gain' in k]
    columns = macro[:,[names.index(k) for k in interested]]
    rng = np.random.default_rng(seed)
    draws = np.stack([columns[rng.integers(len(macro),size=len(macro))].mean(0) for _ in range(1000)])
    ci = np.quantile(draws,[.025,.975],axis=0).T
    def groups(bins):
        return {str(k):dict(windows=int(s[-1]), **summary(s)) for k,s in sorted(bins.items())}
    report = dict(snapshot=signature, windows=n, scenes=len(by_scene), best_validation_epochs=epochs,
                  full_snapshot_test=(n==int(np.count_nonzero(dataset.scenes['masks']))),
                  by_window=summary(matrix.sum(0)), scene_balanced=summary(macro.sum(0)),
                  by_interface_source_count=groups(by_count), by_scene_source_count=groups(by_k),
                  paired_scene_ci95={k:v.tolist() for k,v in zip(interested,ci)})
    save_json(out/'paired_metrics.json', report)
    for rank in range(world):
        (out/f'.paired-{rank}.jsonl').unlink()
    print('paired test:',{k:v for k,v in report['scene_balanced'].items() if k.endswith('ce_gain')},flush=True)
