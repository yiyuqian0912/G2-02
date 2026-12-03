"""Summary of rds_audit.py output: python rds_audit_summary.py <out.jsonl>"""
import json
import sys
from collections import Counter

import numpy as np

rows = [json.loads(l) for l in open(sys.argv[1])]
done = [r for r in rows if r.get("status") == "complete"]
print("windows", len(rows), "complete", len(done), Counter(r.get("status") for r in rows), Counter(r.get("reason") for r in rows if r.get("reason")))
bad = [r for r in done if not r["match"]]
print("mismatch", len(bad), f"{len(bad)/len(done):.1%}")
by = Counter((r["effective"], r["match"]) for r in done)
for n in sorted({r["effective"] for r in done}):
    t = by[(n, True)] + by[(n, False)]
    print(f"  eff={n}: windows {t}, match {by[(n, True)]/t:.1%}")
print("R* vs effective among mismatches:", Counter(np.sign(r["rds"] - r["effective"]) for r in bad))


def verdict(r):
    if r.get("status") != "complete":
        return "failure"
    if r["match"]:
        return "correct"
    return "indistinguishable" if r["rds"] <= r["effective"] else "failure"


judged = [r for r in rows if r.get("status") != "skip"]
print("\n== identifiability-aware verdicts (non-skipped windows)")
print("  all", len(judged), {k: f"{v} ({v/len(judged):.1%})" for k, v in Counter(map(verdict, judged)).items()})
for n in sorted({r.get("effective") for r in judged if r.get("effective")}):
    sel = [r for r in judged if r.get("effective") == n]
    c = Counter(map(verdict, sel))
    print(f"  eff={n}: {len(sel)} windows, correct {c['correct']/len(sel):.1%}, indistinguishable {c['indistinguishable']/len(sel):.1%}, failure {c['failure']/len(sel):.1%}")
fail = [r for r in judged if verdict(r) == "failure" and r.get("status") == "complete"]
print("  failures: extra layers per window", Counter(r["rds"] - r["effective"] for r in fail))
print("  failures with zero A1 pairs:", sum(r["a1_pairs"] == 0 for r in fail))
fx = [e for r in fail for e in r.get("unmatched_layers", [])]
if fx:
    print("  failure unmatched layers:", len(fx), "relation", Counter(e["strength_relation"] for e in fx),
          "size median", int(np.median([e["size"] for e in fx])), "kappa==1 share", np.mean([e["kappa"] >= 1 - 1e-12 for e in fx]))
print()

a1 = [r for r in done if r["a1_pairs"] > 0]
print(f"windows with A1 pairs: {len(a1)} ({len(a1)/len(done):.1%}); mismatch rate there {np.mean([not r['match'] for r in a1]):.1%}; "
      f"without: {np.mean([not r['match'] for r in done if r['a1_pairs'] == 0]):.1%} of {sum(r['a1_pairs']==0 for r in done)}")
print("mismatches with zero A1 pairs:", sum(r["a1_pairs"] == 0 for r in bad))
sw = sum(r["a1_swap_pairs"] for r in done); tot = sum(r["a1_pairs"] for r in done)
print(f"A1 pairs total {tot}, swap type {sw} ({sw/max(tot,1):.1%})")
d_a1 = [r["a1_dist_median"] for r in a1 if r.get("a1_dist_median") is not None]
w2_a1 = [r["a1_within2"] for r in a1 if r.get("a1_within2") is not None]
w2_if = [r["iface_within2"] for r in a1 if r.get("iface_within2") is not None]
print(f"A1 pair distance to solid: median of window medians {np.median(d_a1):.1f}; within 2 voxels {np.mean(w2_a1):.1%} vs all interface pairs {np.mean(w2_if):.1%}")

ex = [e for r in bad for e in r.get("unmatched_layers", [])]
print("unmatched RDS layers", len(ex))
print("  strength relation", Counter(e["strength_relation"] for e in ex))
sizes = np.array([e["size"] for e in ex])
print("  size quantiles", np.percentile(sizes, [10, 25, 50, 75, 90]).astype(int))
print("  kappa==1:", np.mean([e["kappa"] >= 1 - 1e-12 for e in ex]), "kappa median", np.median([e["kappa"] for e in ex]))
print("  subset of a true layer:", np.mean([e["subset_of_true"] for e in ex]))
print("  fraction of voxels next to A1 pairs: median", np.median([e["near_a1"] for e in ex]), " >50%:", np.mean([e["near_a1"] > .5 for e in ex]))
dm = [e["dist_median"] for e in ex if e["dist_median"] is not None]
print("  distance to solid median", np.median(dm), "share <=2:", np.mean(np.array(dm) <= 2))
small = [e for e in ex if e["size"] < 1000]
print("  small (<1000 vox):", len(small), "relation", Counter(e["strength_relation"] for e in small))
ms = [m for r in bad for m in r.get("missed_true_layers", [])]
print("missed true layers", len(ms), "best IoU median", np.median([m["best_iou"] for m in ms]),
      "components>1:", np.mean([m["components"] > 1 for m in ms]))

gaps = np.array([r["min_gap"] for r in done if r.get("min_gap") is not None])
for g in (0.01, 0.02, 0.05):
    print(f"windows with >=2 layers and min strength gap < {g}: {np.mean(gaps < g):.1%}")
sz = np.array([s for r in done for s in r["eff_sizes"]]); free = np.array([r["free_voxels"] for r in done for _ in r["eff_sizes"]])
for t in (100, 1000, 10000):
    print(f"effective layers smaller than {t} voxels: {np.mean(sz < t):.1%}")
print(f"effective layers below 0.1% of free voxels: {np.mean(sz < 1e-3 * free):.1%}")
