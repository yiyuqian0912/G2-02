"""Score frozen frontier PPO on fresh test rollouts at four whole-world budgets."""
import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tarfile
import threading
import time
from collections import Counter
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np

from polarize_rl_results import polarize_final
from comprehensive_phase1_evaluation import _write_json
from rind_phase1.active_rl.evaluation_queue import EvaluationQueue

PERCENT = (5, 10, 15, 20)
RADII = (16, 32, 64, 128, 256)
SEED = 20261126
PRODUCTION_POLICY = "1728c3cd8695e79d8062cb116737fc382ac2b52fe64231836a7ba22284dfbe13"


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def caps(world, tile):
    return {pct: (world * world * pct // (100 * tile * tile)) * tile * tile for pct in PERCENT}


def prepare_inputs(run, protocol, scenes, output, override):
    """Use native arrays when available. Stream only held-out packed rows from a preserved ZIP."""
    root = Path(override or protocol["data_root"])
    expected = protocol["data_manifest_sha256"]
    files = ("drivers.npy", "visibility_bits.npy")
    if root.is_dir() and all((root / f).is_file() for f in files):
        if digest(root / "manifest.json") != expected:
            raise ValueError(f"Wrong dataset manifest: {root}")
        return str(root.resolve()), False
    if not override:
        home = Path("/home/qq/yiyu")
        try:
            root = (home / "rind_2d_preserved" / root.relative_to(home)).with_suffix(".zip")
        except ValueError:
            pass
    if not root.is_file():
        raise FileNotFoundError(f"Dataset unavailable: {root}. Supply --data /path/to/dataset-or.zip")
    compact = output / "test_inputs"
    compact.mkdir(exist_ok=True)
    ids = np.array(sorted(scenes), dtype=np.int64)
    stamp = dict(archive=str(root.resolve()), size=root.stat().st_size, mtime=root.stat().st_mtime_ns,
                 ids=ids.tolist(), manifest=expected)
    if (compact / "complete.json").is_file() and read(compact / "complete.json") == stamp and all(
            (compact / f).is_file() for f in (*files, "scene_ids.npy", "manifest.json")):
        return str(compact), True
    with ZipFile(root) as z:
        manifests = [n for n in z.namelist() if n.split("/")[-1] == "manifest.json"
                     and hashlib.sha256(z.read(n)).hexdigest() == expected]
        if len(manifests) != 1:
            raise ValueError("Original dataset manifest missing or ambiguous in ZIP")
        prefix = manifests[0][:-len("manifest.json")]
        manifest = json.loads(z.read(manifests[0]))
        (compact / "manifest.json").write_bytes(z.read(manifests[0]))
        sources = np.load(io.BytesIO(z.read(prefix + files[0])), allow_pickle=False)
        np.save(compact / files[0], sources[ids])
        with z.open(prefix + files[1]) as f:
            if np.lib.format.read_magic(f) != (1, 0):
                raise ValueError("Expected canonical NPY v1 visibility data")
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(f)
            world = int(manifest["global_size"])
            if fortran or dtype != np.uint8 or shape != (manifest["num_scenes"], 1, (world**2+7)//8):
                raise ValueError(f"Unexpected packed single-source data: {shape}, {dtype}")
            dest = np.lib.format.open_memmap(compact / files[1], mode="w+", dtype=dtype, shape=(len(ids), *shape[1:]))
            for start in range(0, shape[0], 128):
                end = min(start + 128, shape[0])
                block = np.frombuffer(f.read((end-start)*shape[-1]), dtype=dtype).reshape(end-start, *shape[1:])
                lo, hi = ids.searchsorted([start, end])
                dest[lo:hi] = block[ids[lo:hi]-start]
            if f.read(1):
                raise ValueError("Trailing bytes in visibility array")
            dest.flush()
        np.save(compact / "scene_ids.npy", ids)
        _write_json(compact / "complete.json", stamp)
    return str(compact), True


class SceneRows:
    def __init__(self, array, lookup):
        self.array, self.lookup = array, lookup

    def __getitem__(self, index):
        scene, *rest = index
        return self.array[(self.lookup[scene], *rest)]


def load_data(plan):
    root = Path(plan["data"])
    manifest = read(root / "manifest.json")
    if (digest(root / "manifest.json") != plan["contract"]["manifest"] or
            manifest["max_drivers"] != 1 or manifest["driver_strength_mode"] != "fixed-one"):
        raise ValueError("Expected original unit-strength single-source dataset")
    lookup = None
    if plan["compact"]:
        lookup = {int(scene): i for i, scene in enumerate(np.load(root / "scene_ids.npy"))}
    arrays = {}
    for name in ("drivers", "visibility_bits"):
        arr = np.load(root / f"{name}.npy", mmap_mode="r", allow_pickle=False)
        arrays[name] = arr if lookup is None else SceneRows(arr, lookup)
    return SimpleNamespace(manifest=manifest, _base=SimpleNamespace(**arrays))


def rollout(policy, locator, config, protocol, jobs):
    import torch
    from rind_phase1.active_rl.experiment import acquire, new_context
    from rind_phase1.active_rl.locator import policy_inputs

    contexts = []
    for _, _, scene, budget, _ in jobs:
        horizon = max(config["max_steps"], budget // locator.tile**2 - 1)
        ctx = new_context(scene, protocol["initial_windows"][str(scene)], budget,
                          dict(config, max_steps=horizon), locator)
        contexts.append(ctx)
    with torch.inference_mode():
        acquire(contexts, [x.env.initial_tiles for x in contexts], locator)
        live = [x for x in contexts if not x.env.done]
        while live:
            distribution, _ = policy(*policy_inputs(live, locator))
            actions = distribution.logits.argmax(1).tolist()
            acquire(live, [x.env.step(a) for x, a in zip(live, actions)], locator)
            live = [x for x in live if not x.env.done]
    return contexts


def score(context, locator, xy, percent, sample_ids, directory):
    env, scene = context.env, context.scene
    if env.reason not in ("budget", "policy_stop") or env.spent != env.coverage.sum() * locator.tile**2:
        raise ValueError("Incomplete rollout or coverage accounting mismatch")
    p, q = polarize_final(context.belief.probability.cpu().numpy(), 0.75)
    source = np.asarray(locator.dataset._base.drivers[scene, 0], dtype=np.float64)
    if source.shape != (2,) or not np.isfinite(source).all() or np.any((source < 0) | (source >= locator.world)):
        raise ValueError(f"Invalid true source for scene {scene}")
    d2 = np.sum((xy - source)**2, axis=1)
    row = dict(scene=scene, percent=percent, budget=env.budget, spent=env.spent, steps=env.steps,
               start_x=env.seed.x, start_y=env.seed.y, true_x=float(source[0]), true_y=float(source[1]),
               stop=env.reason, informative_tiles=context.belief.informative_tiles)
    for r in RADII:
        near = d2 <= r*r
        for name, field in (("raw", p), ("hdr75", q)):
            row[f"{name}_r{r}"] = float(field[near].sum())
        row[f"uniform_r{r}"] = float(near.mean())
    if scene in sample_ids:
        path = directory / f"scene_{scene}_{percent:02d}.npz"
        tiles = [int(h["window"][1]) // locator.tile * env.coverage.shape[1] + int(h["window"][0]) // locator.tile
                 for h in env.history if h["new_pixels"]]
        temp = path.with_suffix(f".{os.getpid()}.npz")
        np.savez_compressed(temp, raw=p.reshape(locator.grid, locator.grid), hdr75=q.reshape(locator.grid, locator.grid),
                            candidate_xy=xy, source_xy=source, tile_order=np.array(tiles), coverage=env.coverage,
                            scene_id=scene, world=locator.world, tile=locator.tile, budget=env.budget, spent=env.spent)
        temp.replace(path)
    return row


def worker(plan_path, device):
    import torch
    from rind_phase1.active_rl.locator import FrozenLocator
    from rind_phase1.active_rl.frontier import make_policy
    plan = read(plan_path)
    output = Path(plan_path).parent
    protocol = read(Path(plan["run"]) / "protocol.json")
    c = protocol["config"]
    torch.set_num_threads(min(4, c["threads"]))
    if device.startswith("cuda"):
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = True
    locator = FrozenLocator(load_data(plan), plan["locator"], device, tile=c["tile_size"], spacing=c["spacing"],
                            chunk=c["candidate_chunk"], batch_size=c["locator_batch_size"], cache_size=c["tile_cache_size"])
    saved = torch.load(plan["policy"], map_location="cpu", weights_only=True)
    if saved["protocol_sha256"] != plan["contract"]["protocol"] or saved["update"] != plan["contract"]["update"]:
        raise ValueError("Checkpoint and frozen protocol differ")
    policy = make_policy(c).to(device).eval()
    policy.load_state_dict(saved["policy"])
    del saved
    xy = locator.xy.cpu().numpy().astype(float)
    by_cap = {n: pct for pct, n in caps(locator.world, locator.tile).items()}
    sample_ids = set(plan["contract"]["sample_ids"])
    db = output / "jobs.sqlite"
    q = EvaluationQueue(db)
    owner = f"{socket.gethostname()}:{os.getpid()}"
    stop = threading.Event()

    def pulse():
        heartbeat = EvaluationQueue(db)
        try:
            while not stop.wait(15):
                heartbeat.heartbeat(owner)
        finally:
            heartbeat.close()

    thread = threading.Thread(target=pulse, daemon=True)
    thread.start()
    try:
        while True:
            jobs = q.claim(owner, plan["batch_size"])
            if not jobs:
                if not q.counts().get("running"):
                    break
                time.sleep(2)
                continue
            contexts = rollout(policy, locator, c, protocol, jobs)
            rows = [(job[0], score(ctx, locator, xy, by_cap[job[3]], sample_ids, output/"maps"))
                    for ctx, job in zip(contexts, jobs)]
            q.finish_many(owner, rows)
            print(f"{device} finished {len(rows)} episodes | {q.counts()}", flush=True)
    finally:
        stop.set()
        thread.join()
        q.release(owner)
        q.close()


def summarize(rows, plan):
    """One independent geometry per scene; reuse each resample for all fields and budgets."""
    scenes = plan["scenes"]
    order = {s: i for i, s in enumerate(scenes)}
    keys = [(s["scene"], s["percent"]) for s in rows]
    if len(set(keys)) != len(keys) or set(keys) != {(s, p) for s in scenes for p in PERCENT}:
        raise ValueError("Missing or duplicated test episodes")
    fields = ("uniform", "raw", "hdr75")
    values = np.empty((len(scenes), len(PERCENT), len(fields), len(RADII)))
    for row in rows:
        values[order[row["scene"]], PERCENT.index(row["percent"])] = [
            [row[f"{f}_r{r}"] for r in RADII] for f in fields]
    means = values.mean(axis=0)
    rng = np.random.default_rng(SEED)
    boots = np.empty((1000, *means.shape))
    for i in range(len(boots)):
        ids = rng.integers(0, len(scenes), size=len(scenes))
        # The same scene weights apply to both polarizations and to all four budgets.
        weights = np.bincount(ids, minlength=len(scenes)) / len(scenes)
        boots[i] = np.einsum("s,sbfr->bfr", weights, values)
    def interval(samples):
        return np.quantile(samples, [0.025, 0.975]).tolist()
    report = dict(test_scenes=len(scenes), episodes=len(rows), protocol=plan["contract"],
                  units="pixel radii, discrete probability mass in [0,1]; percentiles bootstrap test geometries",
                  budgets={})
    for b, pct in enumerate(PERCENT):
        group = [row for row in rows if row["percent"] == pct]
        report["budgets"][pct] = section = dict(cap=group[0]["budget"],
            spent_pixels_mean=float(np.mean([z["spent"] for z in group])),
            spent_pixels_median=float(np.median([z["spent"] for z in group])),
            termination=dict(Counter(z["stop"] for z in group)), radii={})
        for j, r in enumerate(RADII):
            section["radii"][r] = item = {}
            for k, name in enumerate(fields):
                series = values[:, b, k, j]
                delta = boots[:, b, k, j] - boots[:, 0, k, j]
                item[name] = dict(mean=float(means[b, k, j]), ci95=interval(boots[:, b, k, j]),
                                  median=float(np.median(series)), zero_fraction=float(np.mean(series == 0)),
                                  change_vs_5=float(means[b, k, j]-means[0, k, j]), change_vs_5_ci95=interval(delta))
            item["hdr75_minus_raw"] = dict(mean=float(means[b, 2, j]-means[b, 1, j]),
                                           ci95=interval(boots[:, b, 2, j]-boots[:, b, 1, j]))
    return report


def plot_scene(scene, directory, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(3, 4, figsize=(11, 8), layout="constrained")
    with np.load(directory / f"scene_{scene}_05.npz") as z:
        world = int(z["world"])
    vmax = 0.
    for pct in PERCENT:
        with np.load(directory / f"scene_{scene}_{pct:02d}.npz") as z:
            vmax = max(vmax, z["hdr75"].max(), z["raw"].max())
    extent = (0, world, world, 0)
    for col, pct in enumerate(PERCENT):
        with np.load(directory / f"scene_{scene}_{pct:02d}.npz") as z:
            row = rows[(scene, pct)]
            tile = int(z["tile"])
            order = z["tile_order"]
            n = world // tile
            path = axes[0, col]
            path.imshow(z["coverage"], origin="upper", extent=extent, cmap="Greys", vmin=0, vmax=1,
                        interpolation="nearest")
            path.plot((order[0]%n+.5)*tile, (order[0]//n+.5)*tile, "o", color="#ed8431", ms=5)
            path.set_title(f"Budget {pct}%\n{row['spent']:,} pixels read", fontsize=10)
            for i, field in enumerate(("raw", "hdr75"), 1):
                ax = axes[i, col]
                img = ax.imshow(z[field], origin="upper", extent=extent, cmap="inferno", vmin=0, vmax=vmax,
                                interpolation="nearest")
                ax.set_title(f"Mass within 32 px: {row[f'{field}_r32']:.2%}", fontsize=9)
            for ax in axes[:, col]:
                ax.plot(*z["source_xy"], "+", color="#23dadd", ms=9, mew=1.5)
                ax.set_xticks([0, world//2, world])
                ax.set_yticks([0, world//2, world] if col == 0 else [])
    for ax, label in zip(axes[:,0], ("Acquired tiles", "Fused probability", "Final HDR 75%")):
        ax.set_ylabel(label)
    fig.colorbar(img, ax=axes[1:, :].ravel().tolist(), shrink=.77, label="Mass per candidate")
    fig.suptitle(f"Test scene {scene}   |   + true source     ● start tile")
    fig.savefig(directory / f"scene_{scene}.png", dpi=135)
    plt.close(fig)


def export(plan, output, queue):
    rows = list(queue.rows("test"))
    report = summarize(rows, plan)
    _write_json(output / "metrics.json", report)
    with (output / "episodes.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    examples = plan["contract"]["sample_ids"]
    keyed = {(r["scene"], r["percent"]): r for r in rows}
    gallery = []
    members = ["metrics.json", "episodes.csv", "sample_ids.json", "index.html"]
    for scene in examples:
        plot_scene(scene, output / "maps", keyed)
        path = f"maps/scene_{scene}.png"
        gallery.append(f'<h2>Scene {scene}</h2><a href="{path}"><img loading="lazy" src="{path}" width="900" alt="Scene {scene} probability maps"></a>')
        members += [path, *(f"maps/scene_{scene}_{p:02d}.npz" for p in PERCENT)]
    _write_json(output / "sample_ids.json", dict(seed=SEED, sampling="uniform without replacement before rollout", scenes=examples))
    table = []
    for pct in PERCENT:
        for r in RADII:
            m = report["budgets"][pct]["radii"][r]
            table.append(f"<tr><td>{pct}%</td><td>{r}</td>" + "".join(
                f"<td>{m[f]['mean']:.2%}</td>" for f in ("uniform","raw","hdr75")) + "</tr>")
    html = ('<!doctype html><meta charset="utf-8"><title>RIND budget evaluation</title>'
            '<style>body{max-width:960px;margin:2em auto;font:16px system-ui}td,th{padding:4px 12px;text-align:right}img{max-width:100%}</style>'
            f'<h1>True-source neighborhood mass</h1><p>{len(plan["scenes"]):,} test scenes · {len(rows):,} PPO trajectories. '
            'Each column uses the same starting tile. Probability fields share a color scale within each scene.</p>'
            '<table><tr><th>Budget</th><th>Radius (px)</th><th>Uniform</th><th>Raw</th><th>HDR 75%</th></tr>'
            + ''.join(table)+'</table>'+''.join(gallery))
    (output / "index.html").write_text(html, encoding="utf-8")
    archive = output / "rl_budget_results.tar.gz"
    temp = archive.with_suffix(".partial")
    with tarfile.open(temp, "w:gz", compresslevel=3) as tar:
        for member in members:
            tar.add(output / member, arcname=member, recursive=False)
    temp.replace(archive)
    (output / "rl_budget_results.sha256").write_text(f"{digest(archive)}  {archive.name}\n")
    print(f"COMPLETE | {len(rows)} episodes, {len(examples)} visualized scenes | {archive}", flush=True)


def run_workers(plan_path, output, devices, queue):
    procs = []
    handles = []
    try:
        for i, device in enumerate(devices):
            f = (output / f"worker_{i}.log").open("a")
            handles.append(f)
            procs.append(subprocess.Popen([sys.executable, "-u", __file__, "--worker", str(plan_path),
                                           "--device", device], stdout=f, stderr=subprocess.STDOUT))
        while True:
            status = [proc.poll() for proc in procs]
            for i, code in enumerate(status):
                if code not in (None, 0):
                    raise RuntimeError(f"Worker {i} exited {code}. See {output}/worker_{i}.log")
            if all(code == 0 for code in status):
                return
            print(time.strftime("[%H:%M:%S]"), queue.counts(), flush=True)
            time.sleep(10)
    finally:
        for proc in procs:
            if proc.poll() is None:
                proc.terminate()
        for proc in procs:
            proc.wait()
        for f in handles:
            f.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--data", help="Original raw directory or preserved single-source ZIP")
    parser.add_argument("--batch-size", type=int, default=32, help="Concurrent trajectories per GPU")
    parser.add_argument("--gpu-min-free-gib", type=int, default=12)
    parser.add_argument("--device", default="cuda", help="cuda selects all eligible visible GPUs; cpu for smoke")
    parser.add_argument("--smoke-scenes", type=int, help="Separate output, small test of the evaluator")
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        return worker(args.worker, args.device)
    if not args.run or args.batch_size < 1 or (args.smoke_scenes is not None and args.smoke_scenes < 1):
        parser.error("Positive batch sizes and --run are required")
    from rind_phase1.active_rl.runtime import RunLock
    run = args.run.resolve()
    output = (args.output or run/("budget_mass_v1" if not args.smoke_scenes else f"budget_mass_smoke_{args.smoke_scenes}")).resolve()
    with RunLock(output, "budget-evaluation"):
        protocol = read(run/"protocol.json")
        cfg = protocol["config"]
        if (cfg["environment"], cfg["fusion_method"], cfg["tile_size"], protocol["world"]) != ("frontier", "minimum", 16, 1024):
            raise ValueError("Expected original 2D frontier16 minimum-fusion run")
        reference = run/"evaluation/metrics.json"
        checkpoint = (read(reference)["policy_checkpoint"] if reference.is_file()
                      else dict(sha256=PRODUCTION_POLICY, update=4320))
        fingerprint = checkpoint["sha256"]
        scenes = protocol["scene_splits"]["test"]
        if len({protocol["geometry_groups"][str(i)] for i in scenes}) != len(scenes):
            raise ValueError("Test geometries must be unique for paired scene bootstrap")
        if args.smoke_scenes:
            scenes = scenes[:args.smoke_scenes]
        elif len(scenes) != 9872 or fingerprint != PRODUCTION_POLICY:
            raise ValueError("Full evaluation requires the 9,872-scene locked run and the published PPO checkpoint")
        snapshot = run / "evaluation/policy_snapshots" / (fingerprint + ".pt")
        policy = snapshot if snapshot.is_file() else run / "best.pt"
        locator = run / "phase1_frozen.pt"
        locator_key = "snapshot_sha256"
        if not locator.is_file():
            # The snapshot is a subset of this exact checkpoint (same model weights).
            locator = Path(protocol["source_checkpoint"])
            locator_key = "source_sha256"
        if digest(policy) != fingerprint or digest(locator) != protocol[locator_key]:
            raise ValueError("Policy or locator differs from the locked experiment")
        sample = sorted(np.random.default_rng(SEED).choice(sorted(scenes), min(40, len(scenes)), replace=False).tolist())
        budgets = caps(protocol["world"], cfg["tile_size"])
        contract = dict(protocol=digest(run/"protocol.json"), policy=fingerprint, locator=protocol[locator_key],
            manifest=protocol["data_manifest_sha256"], update=checkpoint["update"], train_budgets=cfg["train_budgets"],
            radii=list(RADII), caps=budgets, hdr=0.75, seed=SEED, sample_ids=sample, scene_count=len(scenes),
            horizon_by_pct={p: max(cfg["max_steps"], cap//cfg["tile_size"]**2-1) for p,cap in budgets.items()},
            engine_hash=engine_hash(), scope="smoke" if args.smoke_scenes else "full locked test")
        queue = EvaluationQueue(output/"jobs.sqlite", contract)
        try:
            queue.populate(("test", s, b, "ppo") for s in scenes for b in budgets.values())
            print(f"Locked scenes={len(scenes):,} | trajectories={len(scenes)*4:,} | cap pixels={budgets} | {queue.counts()}", flush=True)
            plan = dict(run=str(run), policy=str(policy), locator=str(locator), scenes=scenes, contract=contract,
                        batch_size=args.batch_size)
            if queue.counts().get("done", 0) != 4 * len(scenes):
                import torch
                if args.device == "cpu":
                    devices = ["cpu"]
                elif args.device == "cuda":
                    devices = [f"cuda:{i}" for i in range(torch.cuda.device_count())
                               if torch.cuda.mem_get_info(i)[0] >= args.gpu_min_free_gib * 2**30]
                    if not devices:
                        raise RuntimeError("No visible CUDA device meets --gpu-min-free-gib")
                else:
                    parser.error("--device must be cuda or cpu")
                plan["data"], plan["compact"] = prepare_inputs(run, protocol, scenes, output, args.data)
                print(f"Devices={devices}, batch per worker={args.batch_size}, data={plan['data']}", flush=True)
                (output/"maps").mkdir(exist_ok=True)
                _write_json(output/"plan.json", plan)
                run_workers(output/"plan.json", output, devices, queue)
            export(plan, output, queue)
        finally:
            queue.close()


def engine_hash():
    from rind_phase1 import __file__ as package
    root = Path(package).parent
    paths = [Path(__file__), Path(__file__).with_name("polarize_rl_results.py"),
             Path(__file__).with_name("comprehensive_phase1_evaluation.py")]
    paths += [root / name for name in ("model.py", "train.py", "sampling.py", "active_rl/frontier.py",
                                       "active_rl/experiment.py", "active_rl/locator.py", "active_rl/core.py")]
    return hashlib.sha256("".join(digest(p) for p in paths).encode()).hexdigest()


if __name__ == "__main__":
    main()
