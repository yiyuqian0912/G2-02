"""Where does RDS disagree with the effective layers? Read-only audit (RDS_REPORT.zh-CN.md).

Usage: python rds_audit.py <dataset root> <side> <out.jsonl> [workers]
Strengths as in the README run: --seed 11 --minimum-strength 0.05, tolerance 1e-9.
"""
import itertools
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import build_rds_labels as B  # noqa: E402  (adds rind3d_100k and rind_phase2 to sys.path)
from rind_phase2 import rds  # noqa: E402

SEED, MINIMUM, TOL = 11, 0.05, 1e-9


def pair_views(a, axis):
    lo = [slice(None)] * a.ndim
    hi = [slice(None)] * a.ndim
    lo[axis], hi[axis] = slice(0, -1), slice(1, None)
    return a[tuple(lo)], a[tuple(hi)]


def analyse(job):
    root, slot, side = job
    scene = B.SceneFile(B.scene_path(root, slot))
    strengths = B.source_strengths(SEED, slot, scene.k, MINIMUM)
    rows = []
    for w in range(len(scene.W)):
        if int(scene.W[w]["L"]) != side:
            continue
        responses = np.stack([scene.crop(w, j) for j in range(scene.k)]).astype(bool)
        solid = scene.crop(w, -1).astype(bool)
        free = ~solid
        y = B.window_response(responses, solid, strengths)
        row = {"slot": slot, "window": w, "k": int(scene.k), "free_voxels": int(free.sum())}
        vals = y[free]
        if not len(vals) or vals.max() - vals.min() <= TOL:
            row["status"] = "skip"
            rows.append(row)
            continue
        # effective layers and their strengths
        eff, eff_a = [], []
        for j in range(scene.k):
            m = responses[j] & free
            if not m.any():
                continue
            for i, e in enumerate(eff):
                if np.array_equal(e, m):
                    eff_a[i] += strengths[j]
                    break
            else:
                eff.append(m)
                eff_a.append(float(strengths[j]))
        row["effective"] = len(eff)
        row["eff_sizes"] = [int(e.sum()) for e in eff]
        row["eff_strengths"] = eff_a
        gaps = [abs(p - q) for p, q in itertools.combinations(eff_a, 2)]
        row["min_gap"] = min(gaps) if gaps else None
        # adjacent free pairs where two or more effective layers change (A1 fails)
        dist = ndimage.distance_transform_edt(free) if solid.any() else np.full(free.shape, np.inf)
        viol_total, swap_total, viol_dist, iface_dist = 0, 0, [], []
        near_viol = np.zeros(free.shape, bool)
        for axis in range(3):
            fa, fb = pair_views(free, axis)
            both = fa & fb
            changes = np.zeros(both.shape, np.int8)
            ups = np.zeros(both.shape, np.int8)
            for e in eff:
                ea, eb = pair_views(e, axis)
                changes += (ea != eb)
                ups += (eb & ~ea)
            viol = both & (changes >= 2)
            swap = viol & (ups >= 1) & (ups < changes)          # one layer enters while another leaves
            viol_total += int(viol.sum())
            swap_total += int(swap.sum())
            iface = both & (changes >= 1)
            da, db = pair_views(dist, axis)
            pd = np.minimum(da, db)
            if viol.any():
                viol_dist.append(pd[viol])
                idx = np.nonzero(viol)
                near_viol[idx] = True
                shifted = list(idx)
                shifted[axis] = shifted[axis] + 1
                near_viol[tuple(shifted)] = True
            if iface.any():
                iface_dist.append(pd[iface])
        row["a1_pairs"] = viol_total
        row["a1_swap_pairs"] = swap_total
        iface_all = np.concatenate(iface_dist) if iface_dist else np.array([])
        row["iface_pairs"] = int(len(iface_all))
        if viol_dist:
            vd = np.concatenate(viol_dist)
            row["a1_dist_median"] = float(np.median(vd))
            row["a1_within2"] = float(np.mean(vd <= 2))
        if len(iface_all):
            row["iface_dist_median"] = float(np.median(iface_all[np.isfinite(iface_all)])) if np.isfinite(iface_all).any() else None
            row["iface_within2"] = float(np.mean(iface_all <= 2))
        # RDS
        result = rds.rds_decomposition(y, solid, tolerance=TOL, max_layers=32)
        row["status"] = result["status"]
        if result["status"] != "complete":
            row["reason"] = result.get("reason")
            rows.append(row)
            continue
        masks = list(result["masks"])
        row["rds"] = len(masks)
        row["match"] = rds.same_layers(masks, eff)
        row["kappa"] = [float(x) for x in result["boundary_scores"]]
        if not row["match"]:
            near = ndimage.binary_dilation(near_viol, iterations=1)
            extra = []
            for mask, a, kap in zip(masks, result["intensities"], result["boundary_scores"]):
                if any(np.array_equal(mask, e) for e in eff):
                    continue
                inter = [int((mask & e).sum()) for e in eff]
                best = int(np.argmax(inter))
                iou = inter[best] / int((mask | eff[best]).sum())
                subset = any(inter[i] == int(mask.sum()) for i in range(len(eff)))
                rel = "other"
                if any(abs(a - b) <= 1e-7 for b in eff_a):
                    rel = "true_strength"
                elif any(abs(a - abs(p - q)) <= 1e-7 for p, q in itertools.combinations(eff_a, 2)):
                    rel = "difference"
                elif any(abs(a - (p + q)) <= 1e-7 for p, q in itertools.combinations(eff_a, 2)):
                    rel = "sum"
                extra.append({"size": int(mask.sum()), "strength_relation": rel, "kappa": float(kap),
                              "best_iou": float(iou), "subset_of_true": bool(subset),
                              "near_a1": float(near[mask].mean()),
                              "dist_median": float(np.median(dist[mask])) if np.isfinite(dist[mask]).any() else None})
            row["unmatched_layers"] = extra
            missed = []
            for e, a in zip(eff, eff_a):
                if any(np.array_equal(e, m) for m in masks):
                    continue
                inter = [int((e & m).sum()) for m in masks]
                missed.append({"size": int(e.sum()), "strength": a,
                               "best_iou": max(inter[i] / int((e | masks[i]).sum()) for i in range(len(masks))),
                               "components": int(ndimage.label(e)[1])})
            row["missed_true_layers"] = missed
        rows.append(row)
    return rows


def main():
    root, side, out = sys.argv[1], int(sys.argv[2]), Path(sys.argv[3])
    workers = int(sys.argv[4]) if len(sys.argv) > 4 else 8
    slots = sorted({int(r["slot"]) for r in B.read_jsonl(Path(root) / "manifest" / "physical.jsonl")
                    if r.get("status") == "accepted"})
    jobs = [(root, s, side) for s in slots]
    with ProcessPoolExecutor(workers) as pool, out.open("w") as f:
        for done, rows in enumerate(pool.map(analyse, jobs), 1):
            for r in rows:
                f.write(json.dumps(r) + "\n")
            if done % 16 == 0:
                print(f"{done}/{len(jobs)}", flush=True)


if __name__ == "__main__":
    main()
