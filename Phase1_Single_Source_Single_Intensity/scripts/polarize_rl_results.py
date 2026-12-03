#!/usr/bin/env python3
"""Apply Phase1's HDR crop to the terminal fused field of 2D single-source RL."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re

import numpy as np

from comprehensive_phase1_evaluation import (
    PRIMARY_CORE_MASS, _highest_density_region, _normalize, _polarized_core, _write_json,
)


def polarize_final(field, mass):
    """Keep the highest-density region, including ties; takes no ground truth."""
    if not 0 < mass <= 1:
        raise ValueError("core mass must lie in (0, 1]")
    p = _normalize(field, "terminal field")
    keep = _highest_density_region(p, mass)
    q = _polarized_core(p, keep)
    if p.argmax() != q.argmax() or not np.isclose(q.sum(), 1):
        raise ValueError("invalid polarized distribution")
    return p, q


def metrics(p, xy, source):
    distance = np.linalg.norm(xy - source, axis=1)
    nearest = distance.argmin()
    core90 = _highest_density_region(p, 0.90)
    return dict(mass32=float(p[distance <= 32].sum()), map_distance=float(distance[p.argmax()]),
                support_fraction=float(np.mean(p > 0)), truth_in_support=bool(p[nearest] > 0),
                core90_fraction=float(core90.mean()), truth_in_core90=bool(core90[nearest]))


def saved_traces(run):
    """Get truth from the matching offline viewer, for scoring and plotting only."""
    files = sorted((run / "figures").glob("scene*_b*_*.npz"))
    if not files:
        raise FileNotFoundError(f"No archived trajectory fields in {run / 'figures'}")
    for f in files:
        row = json.loads(f.with_suffix(".json").read_text())
        html = f.with_suffix(".html").read_text()
        match = re.search(r'<script id="trajectory-data" type="application/json">(.*?)</script>', html, re.S)
        if not match:
            raise ValueError(f"Missing trajectory metadata: {f}")
        view = json.loads(match.group(1))
        if (view["scene"], view["policy"]) != (row["scene_id"], row["policy"]):
            raise ValueError(f"Trajectory/source mismatch: {f}")
        with np.load(f, allow_pickle=False) as data:
            field = data["probability"]  # Already fused. raw_probability is a single tile.
            if len(field) != len(row["history"]) or len(field) != row["steps"] + 1:
                raise ValueError(f"Incomplete terminal trace: {f}")
            yield row, field[-1], data["candidate_xy"], np.array(view["source"], dtype=float)


def episode_records(path):
    """Stream the pretty-printed JSON array saved by the original RL evaluator."""
    with path.open() as f:
        if f.readline().strip() != "[":
            raise ValueError(f"Expected an RL episodes array in {path}")
        lines = []
        for line in f:
            if line.strip() == "]" and not lines:
                return
            lines.append(line)
            if line.rstrip() in ("  }", "  },"):
                yield json.loads("".join(lines).rstrip().removesuffix(","))
                lines.clear()
    raise ValueError(f"Incomplete episodes file: {path}")


def replay(run, protocol, args):
    """Recover final beliefs from the observed tile IDs; no actor runs here."""
    import torch
    from rind_phase1.active_rl.experiment import truth
    from rind_phase1.active_rl.locator import Belief, FrozenLocator
    from rind_phase1.active_rl.prepare import sha
    from rind_phase1.data import Phase1Dataset

    c = protocol["config"]
    if (c["environment"], c["fusion_method"]) != ("frontier", "minimum"):
        raise ValueError("Archived path replay requires the frontier/minimum protocol")
    root = args.data_root or Path(protocol["data_root"])
    snapshot = run / "phase1_frozen.pt"
    if sha(root / "manifest.json") != protocol["data_manifest_sha256"] or sha(snapshot) != protocol["snapshot_sha256"]:
        raise ValueError("The data manifest and frozen locator must match the original run")
    locator = FrozenLocator(Phase1Dataset(root), snapshot, args.device, tile=c["tile_size"], spacing=c["spacing"],
                            chunk=c["candidate_chunk"], batch_size=c["locator_batch_size"], cache_size=c["tile_cache_size"])
    candidates = locator.xy.cpu().numpy()
    with torch.inference_mode():
        for row in episode_records(run / "evaluation/episodes.json"):
            scene, tiles = row["scene_id"], row["acquired_tiles"]
            if len(set(tiles)) != len(tiles) or len(tiles) * locator.tile**2 != row["spent"]:
                raise ValueError(f"Incomplete acquisition record for {scene}")
            belief = Belief(locator, method="minimum")
            answers = locator.query([(scene, tile) for tile in tiles])
            p = belief.update(scene, tiles, answers, finite_model_fields=True)
            yield row, p.cpu().numpy(), candidates, truth(locator.dataset, scene)


def plot_ppo(examples, entries, output, world, mass):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import MaxNLocator

    if not examples:
        return
    fig, axes = plt.subplots(len(examples), 2, squeeze=False, figsize=(8, 0.85 + 3.45 * len(examples)),
                             layout="constrained")
    cmap = plt.get_cmap("inferno").copy()
    cmap.set_bad("#cbd3d7")
    for i, (field_path, row) in enumerate(zip(examples, entries)):
        with np.load(field_path) as data:
            p, q, xy, truth = (data[k] for k in ("raw_mass", "polarized_mass", "candidate_xy", "source_xy"))
        size = int(np.sqrt(len(p)))
        axis = (np.arange(size) + .5) * world / size
        expected = np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)
        if xy.shape != expected.shape or not np.allclose(xy, expected):
            raise ValueError("Expected the native, row-major square candidate grid")
        for j, (v, title) in enumerate(((p, "Original"), (q, f"Polarized · HDR {mass:.0%}"))):
            ax = axes[i, j]
            img = ax.imshow(np.ma.masked_where(v.reshape(size, size) == 0, v.reshape(size, size)),
                            extent=(0, world, world, 0), interpolation="nearest",
                            cmap=cmap, vmin=0, vmax=max(p.max(), q.max()))
            ax.plot(*truth, "+", color="#00d6de", ms=13, mew=1.8)
            ax.plot(*xy[v.argmax()], "x", color="white", ms=8, mew=1.4)
            ax.set_title(f"{title}  |  M32 {row[('raw', 'polarized')[j]]['mass32']:.2%}", fontsize=10)
            ax.set_xticks([0, world//2, world]); ax.set_yticks([0, world//2, world])
            if j == 0:
                ax.set_ylabel(f"Scene {row['scene_id']}\ny (px)")
            if i == len(examples)-1:
                ax.set_xlabel("x (px)")
        bar = fig.colorbar(img, ax=axes[i].tolist(), shrink=.76, label="Candidate probability mass")
        bar.locator = MaxNLocator(4); bar.update_ticks()
    fig.suptitle(f"Final PPO fields  ·  {entries[0]['budget']:,} observed pixels", fontsize=14)
    fig.legend(handles=[Line2D([], [], color="#008e98", marker="+", ls="", label="True source"),
                        Line2D([], [], color="#303642", marker="x", ls="", label="Highest probability"),
                        Patch(facecolor="#cbd3d7", label="Zero probability")],
               loc="outside lower center", ncol=3, frameon=False)
    fig.savefig(output, dpi=155, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="RL result directory containing protocol.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mass", type=float, default=PRIMARY_CORE_MASS)
    parser.add_argument("--replay", action="store_true", help="Score all archived frontier paths with the original locator")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda", help="used only with --replay")
    parser.add_argument("--data-root", type=Path, help="relocated original dataset for --replay")
    args = parser.parse_args()
    if not 0 < args.mass <= 1:
        parser.error("--mass must lie in (0, 1]")
    run = args.run.resolve()
    protocol = json.loads((run / "protocol.json").read_text())
    test = set(protocol["scene_splits"]["test"])
    budgets = protocol["config"]["evaluation_budgets"]
    recorded = json.loads((run / "evaluation/metrics.json").read_text())["groups"]
    keys = set()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    groups = defaultdict(list)
    examples, entries = [], []
    rows = replay(run, protocol, args) if args.replay else saved_traces(run)
    for row, field, xy, truth in rows:
        scene, policy, budget = row["scene_id"], row["policy"], row["budget"]
        key = (scene, policy, budget)
        if key in keys or scene not in test or policy not in recorded[str(budget)]["policies"]:
            raise ValueError(f"Unexpected or duplicate trajectory {key}")
        keys.add(key)
        p, q = polarize_final(field, args.mass)
        xy, truth = np.asarray(xy, dtype=float), np.asarray(truth, dtype=float)
        raw = metrics(p, xy, truth)
        if (not np.isclose(row["mass32"], raw["mass32"], atol=2e-6, rtol=1e-4) or
                not np.isclose(row["map_distance"], raw["map_distance"], atol=.01, rtol=1e-6)):
            raise ValueError(f"Before polarization the probabilities do not reproduce the saved metrics: {key}")
        entry = dict(scene_id=scene, policy=policy, budget=budget, raw=raw, polarized=metrics(q, xy, truth))
        groups[budget, policy].append(entry)
        if not args.replay:
            target = output / f"scene{scene}_b{budget}_{policy}.npz"
            np.savez_compressed(target, raw_mass=p, polarized_mass=q, candidate_xy=xy,
                                source_xy=truth, core_mass=args.mass)
            if policy == "ppo" and budget == max(budgets):
                examples.append(target); entries.append(entry)
        elif len(keys) % 1000 == 0:
            print(f"Replayed {len(keys):,} archived paths", flush=True)
    if not keys:
        raise ValueError("No final distributions found")
    if args.replay and len(keys) != len(test) * sum(len(g["policies"]) for g in recorded.values()):
        raise ValueError("Replay did not cover the complete evaluation")
    summary = []
    for (budget, policy), items in sorted(groups.items()):
        means = {name: {k: float(np.mean([r[name][k] for r in items])) for k in items[0][name]}
                 for name in ("raw", "polarized")}
        summary.append(dict(budget=budget, policy=policy, scenes=len(items), **means))
    _write_json(output / "metrics.json", dict(core_mass=args.mass, source_run=str(run),
                scope="all_test_episodes" if args.replay else "saved_figure_traces",
                test_scenes=len(test), scored_scenes=len({s for s, _, _ in keys}), trajectories=len(keys),
                groups=summary, **({} if args.replay else dict(traces=[r for items in groups.values() for r in items]))))
    if examples:
        plot_ppo(examples, entries, output / "ppo_before_after.png", protocol["world"], args.mass)
    print(f"Processed {len(keys):,} trajectories. Results: {output}")


if __name__ == "__main__":
    main()
