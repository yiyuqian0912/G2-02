"""Evaluate a frozen archive or predict from caller-provided measured windows."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from Baseline.data import Archive, frozen_snapshot
from Baseline.evaluation import archive_scores, summarize
from Baseline.observation import Reading
from Baseline.predict import ObservationMemory
from Baseline.runtime import load_predictor, performance, runtime
from Baseline.train_loop import add_devices
from train import atomic, exclusive, save_json


def inference(architecture):
    parser = argparse.ArgumentParser(description=f"Predict with the RIND3D {architecture} baseline")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--root", type=Path, help="frozen v3 data root")
    parser.add_argument("--snapshot", type=Path, help="same snapshot as the training recipe")
    parser.add_argument("--window", type=Path, action="append", help="measured .npz, supplied in acquisition order")
    parser.add_argument("--zone", type=int, help="apply the declared active source-free box [0,zone] cubed")
    parser.add_argument("--limit", type=int, default=0, help="test windows limit for smoke profiles")
    add_devices(parser)
    args = parser.parse_args()
    if bool(args.window) == bool(args.root) or (args.root is not None and args.snapshot is None):
        parser.error("supply --window (repeat to accumulate) or both --root and --snapshot")
    if args.limit < 0 or args.threads < 1 or args.zone is not None and not 0 < args.zone < 1024:
        parser.error("invalid threads, limit or known zone")
    if args.root and args.root.resolve() in (args.output.resolve(), *args.output.resolve().parents):
        parser.error("keep experiment files outside the scientific archive")
    if args.zone is not None and not args.window:
        parser.error("the archived task uses its own window support")
    with runtime(args) as ctx, exclusive(args.output, ctx.rank):
        model, recipe, _ = load_predictor(args.checkpoint, architecture, ctx.device)
        if args.window:
            if ctx.world != 1:
                parser.error("predicting one history uses one process")
            predictions(args, model, recipe, ctx)
        else:
            archive(args, model, recipe, ctx)


def predictions(args, model, recipe, ctx):
    memory = ObservationMemory(model, ctx.device, amp=recipe["amp"])
    for i, path in enumerate(args.window, 1):
        with np.load(path, allow_pickle=False) as z:
            reading = Reading.measured(z["origin_xyz"].tolist(), z["response_zyx"], z["solid_zyx"])
        memory.add(reading)
        lp = memory.log_probability(zone=args.zone)
        p = probability(lp, model.grid)
        atomic(args.output / f"prefix-{i:04d}.npz", lambda f: np.savez_compressed(
            f, probability_xyz=p, origins=np.asarray([lo for lo, _ in memory.boxes]),
            sides=np.asarray([hi[0]-lo[0] for lo, hi in memory.boxes])))


def probability(logp, grid):
    mass = logp.exp().cpu().numpy()
    if not np.isfinite(mass).all() or abs(mass.sum(dtype=np.float64)-1) > 3e-5:
        raise ValueError("nonfinite or non-normalised global probability")
    return mass.reshape((grid,) * 3)


def archive(args, model, recipe, ctx):
    table, signature = frozen_snapshot(args.snapshot)
    if signature != recipe["snapshot"]:
        raise ValueError("evaluation snapshot differs from the checkpoint")
    if args.limit and recipe["profile"] != "smoke":
        raise ValueError("limited evaluation needs an explicit smoke profile")
    ds = Archive(args.root, table, "test", args.limit, recipe["seed"])
    start = perf_counter()
    records = []
    for i in range(ctx.rank, len(ds), ctx.world):
        sample = ds[i]
        memory = ObservationMemory(model, ctx.device, amp=recipe["amp"])
        memory.add(sample.windows[0])
        metrics = archive_scores(memory.log_probability(), sample, model.grid)
        records.append(dict(key=list(sample.key), side=sample.windows[0].side, scores=metrics))
    save_json(args.output / f"archive-rank-{ctx.rank:04d}.json", records)
    ctx.barrier()
    if ctx.rank == 0:
        result = [record for r in range(ctx.world) for record in
                  json.loads((args.output / f"archive-rank-{r:04d}.json").read_text())]
        if len(result) != len(ds) or len({tuple(r["key"]) for r in result}) != len(ds):
            raise ValueError("archive evaluation did not cover the test windows exactly once")
        report = dict(snapshot=signature, architecture=recipe["architecture"], grid=model.grid,
                      **summarize(result), **performance(start, ctx.device))
        save_json(args.output / "metrics.json", report)
        print(json.dumps(report), flush=True)
