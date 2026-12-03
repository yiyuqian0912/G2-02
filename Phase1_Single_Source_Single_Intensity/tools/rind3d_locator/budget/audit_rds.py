"""Evaluate RDS against archived source channels *after* blind decomposition."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import numpy as np
from numba import njit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from locator_data import records
from rind3d_100k.storage import SceneFile, scene_path
from fields import strengths
from v3_windows import STRENGTH_SEED
from peeling import RDS_SHA256, peel_window
from scene import observed

AUDIT_VERSION = 'rise-seeds-kappa-effective-layers-v1'
VERDICTS = ('correct', 'indistinguishable', 'failure')


@njit(cache=True)
def _state_signatures(code, offsets, ends, free_runs, regions, num_atoms):
    # A response atom may contain multiple true visibility states (equal subset sums).
    # Keep every distinct (atom, state) witness. This bounds scratch memory on 544³ windows.
    signatures = np.zeros(num_atoms, np.uint16)
    rows = code.reshape(-1, code.shape[-1])
    free_run = 0
    for row in range(len(rows)):
        start = 0
        for i in range(offsets[row], offsets[row + 1]):
            end = ends[i]
            if free_runs[i]:
                seen = signatures[regions[free_run]]
                for x in range(start, end):
                    seen |= 1 << rows[row, x]
                signatures[regions[free_run]] = seen
                free_run += 1
            start = end
    return signatures


def evaluate_peel(result, code, source_strengths, tolerance=1e-9):
    """Source channels and amplitudes are evaluation truth, never inputs to peel_window."""
    graph = result.graph
    row = dict(status=result.status, reason=result.reason, layer_count=len(result.masks),
               locator_layers=len(result.locator_indices), locator_indices=result.locator_indices,
               intensities=result.intensities, boundary_scores=result.boundary_scores,
               reconstruction_max_error=result.reconstruction_error)
    if not graph.value.size or np.ptp(graph.value) <= tolerance:
        return dict(row, verdict='skipped', audit_reason='constant_response')
    signatures = _state_signatures(code, graph.offset, graph.end, graph.free, graph.region, len(graph.value))
    atoms, states = np.nonzero((signatures[:, None] >> np.arange(16)) & 1)
    effective_masks, effective_strengths = [], []
    for j, amplitude in enumerate(source_strengths):
        visible = ((states >> j) & 1).astype(bool)
        if not visible.any():
            continue
        match = next((i for i, other in enumerate(effective_masks) if np.array_equal(visible, other)), None)
        if match is None:
            effective_masks.append(visible)
            effective_strengths.append(float(amplitude))
        else:
            effective_strengths[match] += float(amplitude)
    count = len(effective_masks)
    row['effective_count'] = count
    if result.status != 'complete' or result.reconstruction_error > tolerance:
        return dict(row, verdict='failure', audit_reason=result.reason or 'reconstruction_error')
    unmatched = set(range(count))
    for mask, amplitude in zip(result.masks, result.intensities):
        sample = mask[atoms]
        match = next((i for i in unmatched if abs(amplitude - effective_strengths[i]) <= tolerance
                      and np.array_equal(sample, effective_masks[i])), None)
        if match is not None:
            unmatched.remove(match)
    if len(result.masks) == count and not unmatched:
        return dict(row, verdict='correct')
    if len(result.masks) <= count:
        return dict(row, verdict='indistinguishable')
    return dict(row, verdict='failure', audit_reason='excess_layers')


def summary(rows):
    groups = defaultdict(Counter)
    for side, row in rows:
        for key in ('all', f'L{side}', f"L{side}/R{row.get('effective_count', 'unknown')}"):
            groups[key][row['verdict']] += 1
    output = {}
    for key, c in groups.items():
        judged = sum(c[v] for v in VERDICTS)
        output[key] = dict(windows=judged + c['skipped'], judged=judged, skipped=c['skipped'],
                           counts={v:c[v] for v in VERDICTS},
                           fractions={v:(c[v]/judged if judged else None) for v in VERDICTS})
    return output


def archive_rows(root, slots, sides, minimum):
    for index, slot in enumerate(slots, 1):
        scene = SceneFile(scene_path(root, slot))
        # The paper audit used a floor of .05. Production uses the delivery strength function with floor 0.
        if minimum == 0:
            amps = strengths(STRENGTH_SEED, slot, scene.k)
        else:
            rng = np.random.default_rng(np.random.SeedSequence([STRENGTH_SEED, slot]))
            amps = 1 - (1 - minimum) * rng.random(scene.k)
        lut = np.array([sum(a for j, a in enumerate(amps) if bits & (1 << j)) for bits in range(16)] + [0.])
        for w, window in enumerate(scene.W):
            side = int(window['L'])
            if side not in sides:
                continue
            code = np.zeros((side,)*3, np.uint8)
            for j in range(scene.k):
                code |= scene.crop(w, j).astype(np.uint8) << j
            code[scene.crop(w, -1)] = 16
            levels, values = observed(code, lut)
            result = peel_window(levels, values)
            yield dict(slot=slot, scene_id=scene.meta['scene_id'], window=w, side=side,
                       **evaluate_peel(result, code, amps))
        if index % 16 == 0 or index == len(slots):
            print(f'RDS audit: {index}/{len(slots)} scenes', file=sys.stderr, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True, help='new JSONL file for per-window results')
    p.add_argument('--scenes', type=int, default=4, help='number of accepted slots in sorted order')
    p.add_argument('--sides', nargs='+', type=int, choices=(64, 128, 256), default=(64, 128, 256))
    p.add_argument('--minimum-strength', type=float, default=0., help='0 for locator training; .05 for the published audit')
    args = p.parse_args()
    if args.scenes < 1 or not 0 <= args.minimum_strength < 1:
        p.error('need a positive scene count and a strength floor in [0,1)')
    slots = sorted({int(r['slot']) for r in records(args.root/'manifest/physical.jsonl') if r['status']=='accepted'})
    if len(slots) < args.scenes:
        p.error(f'only {len(slots)} accepted scenes')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as f:
        def entries():
            for r in archive_rows(args.root, slots[:args.scenes], args.sides, args.minimum_strength):
                f.write(json.dumps(r, allow_nan=False)+'\n')
                yield r['side'], r
        stats = summary(entries())
    print(json.dumps(dict(version=AUDIT_VERSION, rds_sha256=RDS_SHA256, dataset=str(args.root.resolve()),
                          selection='first accepted slots in ascending order', sides=sorted(set(args.sides)),
                          seed=STRENGTH_SEED, minimum_strength=args.minimum_strength, tolerance=1e-9,
                          max_layers=32, scenes=args.scenes, statistics=stats), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
