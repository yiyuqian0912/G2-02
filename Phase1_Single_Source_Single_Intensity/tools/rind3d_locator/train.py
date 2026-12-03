"""Train and evaluate the reference 3D Student on a frozen set of native v3 labels."""
import argparse
from contextlib import contextmanager
from datetime import timedelta
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

from locator_data import Dataset, SPLITS, collate, features, make_snapshot
from metrics import sparse_scores, spatial_scores
from student import Student, target_ce


class Locator(Student):
    def forward(self, x, origin, side, tb, cells, q, amp=False):
        with torch.autocast(device_type=x.device.type, dtype=torch.bfloat16, enabled=amp):
            coarse, embedding = super().forward(x, origin, side)
        output = coarse.float(), embedding
        return target_ce(self, output, origin, side, tb, cells, q), output


class Batches:
    def __init__(self, ds, batch, rank, world, train, seed):
        self.ds, self.batch, self.rank, self.world = ds, batch, rank, world
        self.train, self.seed, self.epoch = train, seed, 0

    def __iter__(self):
        ds, batch, rank, world = self.ds, self.batch, self.rank, self.world
        if self.train:
            # Shuffle scene neighborhoods each epoch, then examples within a neighborhood.
            # This bounds repeated reads of native scene files without building another dataset.
            rng = np.random.default_rng(self.seed + self.epoch)
            bounds = np.r_[0, np.flatnonzero(np.diff(ds.keys[:, 0])) + 1, len(ds)]
            scenes = rng.permutation(len(bounds)-1)
            pieces = []
            for start in range(0, len(scenes), 12):
                ids = np.concatenate([np.arange(bounds[i], bounds[i+1], dtype=np.int32)
                                      for i in scenes[start:start+12]])
                rng.shuffle(ids)
                pieces.append(ids)
            order = np.concatenate(pieces)
        else:
            order = np.arange(len(ds), dtype=np.int32)
        for a in range(0, len(order), batch * world):
            local = order[a+rank:a+batch*world:world].tolist()
            if local:
                yield local
            elif self.train:
                yield [-1]  # zero loss weight; all ranks must execute the same backwards

    def __len__(self):
        n = len(self.ds)
        if not self.train:
            n = max(0, (n + self.world-1-self.rank)//self.world)
            return (n + self.batch-1)//self.batch
        return (n + self.batch*self.world-1)//(self.batch*self.world)


def atomic(path, writer):
    tmp = path.with_suffix(path.suffix+".tmp")
    with tmp.open("wb") as f:
        writer(f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def save_json(path, obj):
    atomic(path, lambda f: f.write((json.dumps(obj, indent=2, allow_nan=False)+"\n").encode()))


def divide(a, b):
    return a/b if b > 0 else None


def summary(values):
    ce, uniform, entropy, count = values
    if count == 0:
        raise ValueError("empty evaluation")
    return dict(examples=int(count), ce=ce/count, uniform_ce=uniform/count, teacher_entropy=entropy/count,
                forward_kl=(ce-entropy)/count, ce_gain=(uniform-ce)/count,
                information_recovery=divide(uniform-ce, uniform-entropy))


def step(model, batch, device, amp):
    x = features(batch, device)
    for k in ("origin", "side", "tb", "cells", "q", "valid"):
        batch[k] = batch[k].to(device, non_blocking=True)
    return model(x, batch["origin"], batch["side"], batch["tb"], batch["cells"], batch["q"], amp)


def epoch_pass(model, loader, device, amp, world, optimizer=None, *, warmup=0, measure=0):
    train = optimizer is not None
    model.train(train)
    totals = torch.zeros(4, device=device, dtype=torch.float64)
    batch_size = loader.batch_sampler.batch
    if measure and (len(loader.dataset) < (warmup + measure)*batch_size*world or optimizer is None):
        raise ValueError("benchmark needs enough training examples for all requested full batches")
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    started = time.monotonic()
    batches = iter(loader)
    for i in range(warmup + measure if measure else len(loader)):
        if warmup and i == warmup:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
            if world > 1:
                dist.barrier()
            totals.zero_()
            started = time.monotonic()
        batch = next(batches)
        with torch.set_grad_enabled(train):
            ce, _ = step(model, batch, device, amp)
            valid = batch["valid"]
            if train:
                n = min(len(loader.dataset)-i*batch_size*world, batch_size*world)
                optimizer.zero_grad(set_to_none=True)
                loss = (ce * valid).sum() * (world / n)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
        scores = sparse_scores(ce.detach(), batch)
        totals[:3] += (scores * valid[:, None]).double().sum(0)
        totals[3] += valid.sum()
        if not measure and (i == 0 or (i+1) % 100 == 0):
            if int(os.environ.get("RANK", "0")) == 0:
                print(f"{'train' if train else 'val'} batch {i+1}/{len(loader)} local CE={float(totals[0]/totals[3]):.4f}", flush=True)
    if world > 1:
        dist.all_reduce(totals)
    report = summary(totals.tolist())
    expected = measure*world*batch_size if measure else len(loader.dataset)
    if report["examples"] != expected or not np.isfinite(report["ce"]):
        raise ValueError(f"incomplete or nonfinite epoch {report}")
    perf = torch.tensor([time.monotonic()-started,
                         torch.cuda.max_memory_allocated(device)/2**30 if device.type=="cuda" else 0.,
                         torch.cuda.max_memory_reserved(device)/2**30 if device.type=="cuda" else 0.],
                        dtype=torch.float64, device=device)
    if world > 1:
        dist.all_reduce(perf, op=dist.ReduceOp.MAX)
    elapsed, allocated, reserved = perf.tolist()
    report.update(seconds=elapsed, examples_per_second=expected/elapsed,
                  peak_allocated_gib=allocated, peak_reserved_gib=reserved)
    return report


def data_loader(ds, a, rank, world, train):
    return DataLoader(ds, batch_sampler=Batches(ds, a.batch_size, rank, world, train, a.seed),
                      num_workers=a.workers, collate_fn=collate, pin_memory=a.device == "cuda",
                      persistent_workers=a.workers > 0, prefetch_factor=1 if a.workers else None)


def checkpoint_load(path, device):
    return torch.load(path, map_location=device, weights_only=True)


@torch.no_grad()
def evaluate(model, loader, device, amp, out, rank, world, a, signature, best_epoch):
    model.eval()
    # One row for each held-out example. Each rank owns a disjoint strided slice.
    data = loader.dataset
    # Cover different held-out scenes, selected before looking at any predictions.
    _, starts = np.unique(data.keys[:, 0], return_index=True)
    n = min(len(starts), a.save_examples)
    picks = set(starts[np.linspace(0, len(starts)-1, n, dtype=int)].tolist())
    if a.save_examples > n:
        rest = np.setdiff1d(np.arange(len(data)), list(picks))
        picks.update(rest[np.linspace(0, len(rest)-1, min(len(rest), a.save_examples-n), dtype=int)].tolist())
    example_dir = Path("examples") / f"best_{best_epoch:04d}_test_{len(data)}_show_{len(picks)}"
    path = out / f".test-rank{rank}.jsonl"
    with path.open("w") as f:
        seen = 0
        for batch in loader:
            ce, emb = step(model, batch, device, amp)
            scores = sparse_scores(ce, batch).tolist()
            for j, (ce_val, uc, h) in enumerate(scores):
                slot, window, source = batch["keys"][j]
                pos = rank + world*seen
                stats = spatial_scores(model, emb, batch, j, out/example_dir if pos in picks else None)
                dense = stats.pop("dense_ce")
                if not np.isclose(dense, ce_val, atol=3e-4, rtol=1e-5):
                    raise ValueError(f"dense/sparse cross-entropy mismatch {dense} vs {ce_val}")
                stats.update(ce=ce_val, uniform_ce=uc, entropy=h, ce_gain=uc-ce_val, kl=ce_val-h)
                f.write(json.dumps(dict(slot=slot, window=window, source=source, side=int(batch["side"][j]),
                                        metrics=stats), allow_nan=False)+"\n")
                seen += 1
            if rank == 0 and (seen <= a.batch_size or seen % (a.batch_size*100) == 0):
                print(f"test rank0 examples={seen}", flush=True)
    if world > 1:
        dist.barrier()
    if rank == 0:
        aggregate(out, world, loader.dataset, signature, best_epoch, a.seed, str(example_dir) if picks else None)


def aggregate(out, world, dataset, signature, best_epoch, seed, example_dir):
    scene, side = {}, {}
    n = 0
    max_error = 0.0
    merged = out / "test_examples.jsonl"
    with merged.with_suffix(".tmp").open("w") as f:
        for rank in range(world):
            with (out / f".test-rank{rank}.jsonl").open() as part:
                for line in part:
                    r = json.loads(line)
                    f.write(line)
                    max_error = max(max_error, r["metrics"]["student_mass_error"])
                    names = list(r["metrics"])
                    v = np.array([*r["metrics"].values(), 1.], dtype=np.float64)
                    for group, key in ((scene,r["slot"]), (side,r["side"])):
                        if key not in group:
                            group[key] = v.copy()
                        else:
                            group[key] += v
                    n += 1
    if n != len(dataset):
        raise ValueError(f"expected {len(dataset)} test examples, saw {n}")
    merged.with_suffix(".tmp").replace(merged)
    def averages(v):
        avg = dict(zip(names, v[:-1]/v[-1]))
        avg["information_recovery"] = divide(avg["ce_gain"], avg["uniform_ce"]-avg["entropy"])
        return avg
    matrix = np.stack(list(scene.values()))
    macro = matrix / matrix[:, -1:]
    # Paired comparison with the same scene's uniform baseline; resample independent scenes.
    paired = [k for k in names if k.startswith("mass_gain_") or k in ("ce_gain", "dice90_gain")]
    gains = macro[:, [names.index(k) for k in paired]]
    rng = np.random.default_rng(seed)
    draws = np.array([gains[rng.integers(len(gains), size=len(gains))].mean(0) for _ in range(1000)])
    ci = np.quantile(draws, [.025,.975], axis=0)
    available = sum(int(((dataset.scenes["masks"] >> j) & 1).sum()) for j in range(4))
    result = dict(snapshot=signature, best_epoch=best_epoch, examples=n, scenes=len(scene),
                  available_test_examples=available, full_locked_test=(n == available), examples_directory=example_dir,
                  by_example=averages(matrix.sum(0)), scene_balanced=averages(macro.sum(0)),
                  paired_scene_mean_ci95={k:list(ci[:,i]) for i,k in enumerate(paired)},
                  by_window_side={k:dict(examples=int(v[-1]), **averages(v)) for k,v in side.items()},
                  max_field_sum_error=max_error,
                  comparison={k: ("positive" if ci[0,i] > 0 else "negative" if ci[1,i] < 0 else "inconclusive")
                              for i,k in enumerate(paired)})
    save_json(out / "metrics.json", result)
    for rank in range(world):
        (out / f".test-rank{rank}.jsonl").unlink()
    print(json.dumps(result["scene_balanced"]), flush=True)


def run(a, rank, world):
    out = a.output
    snapshot = out / "snapshot.npz"
    if a.action in ("prepare", "all") and rank == 0 and not snapshot.is_file():
        make_snapshot(a.root, snapshot, a.require_scenes)
    if world > 1:
        dist.barrier()
    with np.load(snapshot, allow_pickle=False) as z:
        table, report = z["scenes"], json.loads(str(z["report"]))
        if Path(str(z["root"])) != a.root.resolve():
            raise ValueError("snapshot belongs to another dataset root; choose the matching output")
    if len(table) < a.require_scenes:
        raise ValueError(f"frozen snapshot contains {len(table)} labeled scenes (< {a.require_scenes}); use new output for expansion")
    signature = hashlib.sha256(table.tobytes()).hexdigest()
    if rank == 0:
        save_json(out / "inventory.json", dict(snapshot=signature, **report))
        print(f"snapshot {signature[:12]} | {report}", flush=True)
    if a.action == "prepare":
        return
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0"))) if a.device == "cuda" else torch.device("cpu")
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    torch.manual_seed(a.seed)
    torch.set_num_threads(a.threads)
    model = Locator().to(device)
    last = out / "latest.pt"
    # Reject accidental changes to a resumed experiment. Epoch budget can be extended.
    recipe = dict(schema=1, snapshot=signature, seed=a.seed, sample_limit=a.sample_limit, lr=a.lr,
                  global_batch=a.batch_size*world)
    if a.action in ("train", "all", "profile"):
        optimizer = torch.optim.AdamW(model.parameters(), lr=a.lr, fused=True if device.type=="cuda" else None)
        start, best, bad = 0, float("inf"), 0
        if last.exists() and a.action != "profile":
            state = checkpoint_load(last, device)
            if state["recipe"] != recipe:
                raise ValueError("resume configuration differs; keep the original settings or use a new output")
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            start, best, bad = state["epoch"], state["best_ce"], state["bad"]
            del state
        if rank == 0:
            print(f"training | ranks={world} per-rank batch={a.batch_size} BF16={amp} resume_epoch={start}", flush=True)
        wrapped = DDP(model, device_ids=[device.index] if device.type == "cuda" else None,
                      broadcast_buffers=False, gradient_as_bucket_view=True) if world > 1 else model
        if a.action == "profile":
            dataset = Dataset(a.root, table, "train")
            loader = data_loader(dataset, a, rank, world, True)
            loader.batch_sampler.epoch = 1
            perf = epoch_pass(wrapped, loader, device, amp, world, optimizer,
                              warmup=a.warmup_examples//a.batch_size, measure=a.measure_examples//a.batch_size)
            if rank == 0:
                save_json(a.profile_result, dict(**perf, batch_size=a.batch_size, workers=a.workers,
                          ranks=world, snapshot=signature, seed=a.seed, bf16=amp,
                          device=torch.cuda.get_device_name(device) if device.type=="cuda" else "cpu"))
            return
        ds = [Dataset(a.root, table, split, a.sample_limit, a.seed) for split in SPLITS[:2]]
        tr, va = [data_loader(d, a, rank, world, train) for d,train in zip(ds,(True,False))]
        for epoch in range(start+1, a.epochs+1):
            if bad >= a.patience:
                break
            tic = time.monotonic()
            tr.batch_sampler.epoch = epoch
            train_metrics = epoch_pass(wrapped, tr, device, amp, world, optimizer)
            val = epoch_pass(model, va, device, amp, world)
            improved = val["ce"] < best
            bad = 0 if improved else bad+1
            best = min(best, val["ce"])
            if rank == 0:
                obj = dict(epoch=epoch, train=train_metrics, val=val, seconds=time.monotonic()-tic)
                state = dict(recipe=recipe, epoch=epoch, model=model.state_dict())
                if improved:
                    atomic(out / "best.pt", lambda f: torch.save(state, f))
                state.update(optimizer=optimizer.state_dict(), bad=bad, best_ce=best)
                atomic(last, lambda f: torch.save(state, f))
                save_json(out / f"epochs/{epoch:04d}.json", obj)
                print(f"epoch={epoch} validation CE={val['ce']:.5f} best={best:.5f} bad={bad}/{a.patience} "
                      f"train={train_metrics['examples_per_second']:.1f} examples/s "
                      f"peak GPU={train_metrics['peak_reserved_gib']:.2f} GiB reserved", flush=True)
        del tr, va, wrapped, optimizer
        if world > 1:
            dist.barrier()
    if a.action in ("evaluate", "all"):
        state = checkpoint_load(out / "best.pt", device)
        if state["recipe"]["snapshot"] != signature:
            raise ValueError("best checkpoint belongs to another snapshot")
        model.load_state_dict(state["model"])
        if a.seed != state["recipe"]["seed"]:
            raise ValueError("evaluation seed differs from this experiment")
        test = Dataset(a.root, table, "test", a.test_limit, a.seed)
        evaluate(model, data_loader(test, a, rank, world, False), device, amp, out, rank, world,
                 a, signature, state["epoch"])


@contextmanager
def exclusive(out, rank):
    if rank != 0:
        yield
        return
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".locator.lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        (out / "epochs").mkdir(exist_ok=True)
        yield


def main(experiment=run, default_batch=8):
    p = argparse.ArgumentParser()
    actions = ("prepare", "train", "evaluate", "all")
    p.add_argument("action", choices=(*actions, "profile") if experiment is run else actions)
    if experiment is run:
        p.add_argument("--profile-result", type=Path)
        p.add_argument("--warmup-examples", type=int, default=64)
        p.add_argument("--measure-examples", type=int, default=256)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", choices=("cpu","cuda"), default="cuda")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=default_batch, help="per rank")
    p.add_argument("--lr", type=float, default=0.0003)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--patience", type=int, default=4)
    p.add_argument("--save-examples", type=int, default=3)
    p.add_argument("--sample-limit", type=int, default=0, help="diagnostic cap on train and validation separately, zero = all")
    p.add_argument("--test-limit", type=int, default=0, help="diagnostic cap on the locked test split, zero = all")
    p.add_argument("--require-scenes", type=int, default=0)
    a = p.parse_args()
    if a.action == "profile" and (a.profile_result is None or any(n<a.batch_size or n%a.batch_size
                                 for n in (a.warmup_examples,a.measure_examples))):
        p.error("profiling requires a result path and full warm-up and measurement batches")
    if (min(a.epochs, a.batch_size, a.threads, a.patience) < 1
            or min(a.workers, a.require_scenes, a.sample_limit, a.test_limit, a.save_examples, a.seed) < 0
            or not (0 < a.lr < 1)):
        p.error("invalid training parameters")
    world, rank = int(os.environ.get("WORLD_SIZE", "1")), int(os.environ.get("RANK","0"))
    if world > 1:
        if a.device == "cuda":
            torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        dist.init_process_group("nccl" if a.device == "cuda" else "gloo", timeout=timedelta(hours=2))
    try:
        with exclusive(a.output, rank):
            experiment(a, rank, world)
    finally:
        if world > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
