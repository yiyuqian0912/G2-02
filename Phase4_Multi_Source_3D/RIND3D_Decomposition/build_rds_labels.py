#!/usr/bin/env python3
"""RDS decomposition targets for stored RIND3D-100K windows (methodology 3.3.1).

The stored source channels have unit strength. Unit strengths are not distinct, so
a window response is the channel sum with one random strength per source of the
scene. Strengths depend only on (seed, slot) and are shared by all its windows.

RDS reads the response and the observed SOLID crop only. The channels are used a
second time only to record whether the layers equal the effective layers.
"""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import inspect
import json
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve()
for path in (HERE.parents[1] / "RIND3D_Dataset100K", HERE.parents[2] / "Phase2_Multi_Source/src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from rind3d_100k.storage import SceneFile, read_jsonl, scene_path
from rind_phase2 import rds

SCHEMA = "rind3d-rds-labels-v1"


def source_strengths(seed, slot, count, minimum):
    """Continuous strengths in (minimum, 1], almost surely distinct."""
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(slot)]))
    return 1 - (1 - minimum) * rng.random(count)


def window_response(responses, solid, strengths):
    free = ~solid
    y = np.zeros(solid.shape)
    for a, channel in zip(strengths, responses):
        y += a * (channel & free)
    return y


def label_window(responses, solid, strengths, *, tolerance, max_layers):
    y = window_response(responses, solid, strengths)
    values = y[~solid]
    # The locator and the decomposition network are not trained on constant windows.
    if not len(values) or values.max() - values.min() <= tolerance:
        return {"status": "skip", "reason": "constant_response"}
    result = rds.rds_decomposition(y, solid, tolerance=tolerance, max_layers=max_layers)
    if result["status"] == "complete":
        truth = rds.effective_layers(responses, solid)
        result["effective_count"] = len(truth)
        result["matches_effective_layers"] = rds.same_layers(list(result["masks"]), truth)
    return result


def _contract(args):
    return {"schema": SCHEMA, "seed": args.seed, "minimum_strength": args.minimum_strength,
            "tolerance": args.tolerance, "max_layers": args.max_layers, "sides": sorted(args.sides),
            "dataset_contract": json.loads((args.root / "CONTRACT.json").read_text()),
            "rds_sha256": hashlib.sha256(Path(inspect.getfile(rds)).read_bytes()).hexdigest(),
            "builder_sha256": hashlib.sha256(HERE.read_bytes()).hexdigest()}


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def label_scene(job):
    root, slot, output, options = job
    path = Path(output) / "labels" / f"{slot // 1000:04d}" / f"{slot:06d}.npz"
    if path.is_file():
        with np.load(path, allow_pickle=False) as stored:
            if str(stored["signature"]) != options["signature"]:
                raise ValueError(f"label file belongs to another contract: {path}")
            return json.loads(str(stored["rows"]))
    scene = SceneFile(scene_path(root, slot))
    strengths = source_strengths(options["seed"], slot, scene.k, options["minimum_strength"])
    rows, arrays = [], {}
    for w in range(len(scene.W)):
        side = int(scene.W[w]["L"])
        if side not in options["sides"]:
            continue
        responses = np.stack([scene.crop(w, j) for j in range(scene.k)])
        result = label_window(responses, scene.crop(w, -1), strengths,
                              tolerance=options["tolerance"], max_layers=options["max_layers"])
        row = {"scene_id": scene.meta["scene_id"], "slot": slot, "window": w, "L": side,
               "status": result["status"], "reason": result.get("reason")}
        if result["status"] == "complete":
            row.update(layer_count=len(result["intensities"]), effective_count=result["effective_count"],
                       matches_effective_layers=result["matches_effective_layers"],
                       reconstruction_max_error=result["reconstruction_max_error"])
            arrays[f"masks_{w}"] = np.packbits(result["masks"].reshape(len(result["masks"]), -1), axis=1)
            arrays[f"intensities_{w}"] = result["intensities"]
        rows.append(row)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(temporary, signature=np.asarray(options["signature"]), source_strengths=strengths,
                        rows=np.asarray(json.dumps(rows)), **arrays)
    temporary.replace(path)
    return rows


def load_masks(path, window, side):
    """(R, L, L, L) bool target masks in (Z, Y, X) order and their RDS strengths."""
    with np.load(path, allow_pickle=False) as stored:
        packed, strengths = stored[f"masks_{window}"], stored[f"intensities_{window}"]
    masks = np.unpackbits(packed, axis=1, count=side ** 3).astype(bool)
    return masks.reshape(len(strengths), side, side, side), strengths


def summarize(rows):
    def rate(selected):
        return {"windows": len(selected),
                "layers_equal_effective_layers": sum(r["matches_effective_layers"] for r in selected) / len(selected)}
    complete = [r for r in rows if r["status"] == "complete"]
    groups = defaultdict(list)
    for row in complete:
        groups[f"L{row['L']}"].append(row)
        groups[f"L{row['L']}_layers{row['effective_count']}"].append(row)
    reasons = defaultdict(int)
    for row in rows:
        reasons[row["reason"] or row["status"]] += 1
    return {"windows": len(rows), "status": dict(sorted(reasons.items())),
            "reconstruction_max_error": max((r["reconstruction_max_error"] for r in complete), default=None),
            "audit": {name: rate(selected) for name, selected in sorted(groups.items())}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="RIND3D-100K root")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--minimum-strength", type=float, required=True, help="strengths are uniform in (minimum, 1]")
    parser.add_argument("--tolerance", type=float, default=1e-9)
    parser.add_argument("--max-layers", type=int, default=32)
    parser.add_argument("--sides", type=int, nargs="+", default=[64, 128, 256])
    parser.add_argument("--scenes", type=int, help="first N accepted scenes only")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if not 0 <= args.minimum_strength < 1 or args.workers < 1:
        raise ValueError("need 0 <= minimum strength < 1 and at least one worker")
    args.root, args.output = args.root.resolve(), args.output.resolve()
    if args.output == args.root or args.root in args.output.parents:
        raise ValueError("labels must be written outside the dataset root")
    contract = _contract(args)
    signature = _digest(contract)
    args.output.mkdir(parents=True, exist_ok=True)
    protocol = args.output / "protocol.json"
    if protocol.is_file() and json.loads(protocol.read_text())["signature"] != signature:
        raise ValueError("label contract changed; choose a new --output")
    protocol.write_text(json.dumps({"signature": signature, **contract}, indent=2) + "\n")
    slots = sorted({int(r["slot"]) for r in read_jsonl(args.root / "manifest" / "physical.jsonl")
                    if r.get("status") == "accepted"})[:args.scenes]
    options = {"signature": signature, "seed": args.seed, "minimum_strength": args.minimum_strength,
               "tolerance": args.tolerance, "max_layers": args.max_layers, "sides": sorted(args.sides)}
    jobs = [(str(args.root), int(slot), str(args.output), options) for slot in slots]
    started, rows = time.perf_counter(), []
    pool = ProcessPoolExecutor(args.workers) if args.workers > 1 else None
    try:
        for done, result in enumerate((pool.map if pool else map)(label_scene, jobs), 1):
            rows.extend(result)
            if done % 16 == 0 or done == len(jobs):
                print(f"RDS labels: scenes={done}/{len(jobs)} windows={len(rows)} "
                      f"{time.perf_counter() - started:.0f}s", flush=True)
    finally:
        if pool:
            pool.shutdown()
    summary = summarize(rows)
    (args.output / "records.json").write_text(json.dumps({"schema": SCHEMA, "signature": signature,
                                                          "records": rows, "summary": summary}) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
