"""Compare per-rank batches and loader workers on the same sequence of real archived layers."""
import argparse
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

import numpy as np
import torch

from locator_data import Dataset, collate, features
from train import save_json


def integers(value):
    try:
        values = list(dict.fromkeys(int(item) for item in value.split(",")))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected comma-separated integers") from exc
    if not values or min(values) < 0:
        raise argparse.ArgumentTypeError("expected nonnegative integers")
    return values


@torch.no_grad()
def verify_devices(root, snapshot, ranks):
    """Compare one archived crop at each available side, byte-for-byte, before CUDA timing."""
    with np.load(snapshot, allow_pickle=False) as data:
        table = data["scenes"]
    train = table[table["split"] == 0]
    checked = []
    for side in (64, 128, 256):
        scene_indices = np.flatnonzero(((train["sides"] == side) & (train["masks"] != 0)).any(1))
        if not len(scene_indices):
            continue
        i = scene_indices[0]
        dataset = Dataset(root, train[i:i+1], "train")
        index = next(n for n, (_, w, _) in enumerate(dataset.keys) if train[i]["sides"][w] == side)
        row = dataset[index]
        batch = collate([row])
        expected = features(batch, torch.device("cpu"))
        for rank in range(ranks):
            actual = features(batch, torch.device("cuda", rank)).cpu()
            if not torch.equal(expected, actual):
                raise ValueError(f"packed feature mismatch: GPU {rank}, window key {row['key']}, side {side}")
        checked.append(dict(side=side, key=row["key"]))
    return checked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--ranks", type=int, default=1)
    parser.add_argument("--bench-batches", type=integers, default=[8, 16, 32])
    parser.add_argument("--bench-workers", type=integers, default=[2, 4])
    parser.add_argument("--warmup-examples", type=int, default=64, help="per rank")
    parser.add_argument("--measure-examples", type=int, default=256, help="per rank")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    if min(*args.bench_batches, args.ranks, args.threads, args.warmup_examples, args.measure_examples) < 1:
        parser.error("batch, ranks, threads and example counts must be positive")
    if args.seed < 0 or any(n % math.lcm(*args.bench_batches) for n in (args.warmup_examples, args.measure_examples)):
        parser.error("use a nonnegative seed and example counts divisible by all batch sizes")

    trainer = str(Path(__file__).with_name("train.py"))
    common = ["--root", str(args.root), "--output", str(args.output), "--threads", str(args.threads),
              "--seed", str(args.seed)]
    subprocess.run([sys.executable, trainer, "prepare", "--device", "cpu", *common], check=True)
    checked = []
    if args.device == "cuda":
        # Release all CUDA contexts before training trials compete for the same shared H20s.
        check = subprocess.run([sys.executable, __file__, "_device_check", str(args.root),
                                str(args.output / "snapshot.npz"), str(args.ranks)], check=True,
                               stdout=subprocess.PIPE, text=True)
        checked = json.loads(check.stdout)
        print(f"Archived CPU/CUDA feature equality verified on {args.ranks} device(s): {checked}", flush=True)
    base = [sys.executable]
    if args.ranks > 1:
        base += ["-m", "torch.distributed.run", "--standalone", f"--nproc-per-node={args.ranks}"]
    base += [trainer, "profile", "--device", args.device, *common, "--warmup-examples", str(args.warmup_examples),
             "--measure-examples", str(args.measure_examples)]
    directory = Path(tempfile.mkdtemp(prefix="benchmark_", dir=args.output))
    report = dict(cuda_visible=os.environ.get("CUDA_VISIBLE_DEVICES"), warmup_per_rank=args.warmup_examples,
                  measured_per_rank=args.measure_examples, ranks=args.ranks, archived_feature_checks=checked,
                  trials=[], fastest=None)
    print(f"Benchmark logs and results: {directory}", flush=True)
    for batch in args.bench_batches:
        for workers in args.bench_workers:
            name = f"b{batch}_w{workers}"
            dest = directory / (name + ".json")
            log = directory / (name + ".log")
            print(f"Testing {name} on {args.ranks} rank(s) | {log}", flush=True)
            with log.open("w") as stream:
                code = subprocess.run([*base, "--batch-size", str(batch), "--workers", str(workers),
                                       "--profile-result", str(dest)], stdout=stream, stderr=subprocess.STDOUT).returncode
            if code:
                errors = log.read_text(errors="replace")
                if not any(msg in errors for msg in ("CUDA out of memory", "torch.OutOfMemoryError: CUDA")):
                    raise SystemExit(f"Trial failed. See {log}\n{errors[-2800:]}")
                result = dict(status="cuda_oom", batch_size=batch, workers=workers)
            else:
                result = dict(status="ok", **json.loads(dest.read_text()))
                if report["fastest"] is None or result["examples_per_second"] > report["fastest"]["examples_per_second"]:
                    report["fastest"] = result
            report["trials"].append(result)
            save_json(directory / "summary.json", report)
            print(result, flush=True)
    best = report["fastest"]
    if best is None:
        raise SystemExit("All trials ran out of GPU memory; try smaller per-rank batches")
    print(f"Fastest measured: --batch-size {best['batch_size']} --workers {best['workers']} "
          f"| {best['examples_per_second']:.1f} examples/s across {args.ranks} ranks", flush=True)
    if (args.output / "latest.pt").exists():
        print("Existing training checkpoint: preserve its global batch when resuming.")
    else:
        devices = "cpu" if args.device == "cpu" else os.environ.get("CUDA_VISIBLE_DEVICES", "auto")
        cmd = ["env", f"R3D_DATA_ROOT={args.root.resolve()}", f"R3D_LOCATOR_OUT={args.output.resolve()}",
               f"R3D_LOCATOR_PYTHON={sys.executable}", "bash", "run_3d_locator.sh", "start", "full",
               "--gpus", devices, "--workers", str(best["workers"]), "--batch-size", str(best["batch_size"]),
               "--threads", str(args.threads), "--seed", str(args.seed)]
        print("Launch from RIND3D_Server on the same available devices:\n" + shlex.join(cmd), flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "_device_check":
        print(json.dumps(verify_devices(Path(sys.argv[2]),Path(sys.argv[3]),int(sys.argv[4]))))
    else:
        main()
