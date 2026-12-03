"""Bounded, isolated experiments on individual source channels of accepted v3 scenes."""
import argparse
from collections import Counter
import faulthandler
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import tempfile
import time
import traceback

import numpy as np

from fields import check_certificate, file_sha, normalized, window_exposure
from generate import configure_paths, manifest, write_json


DEFAULT_CASES = [(1, 0, 2), (2, 0, 0), (1, 0, 1)]


def inspect_window(scene, w):
    """Count FREE receivers on the original packed masks, including union-of-sources exposure."""
    row = scene.W[w]
    nf, counts, total_lit = window_exposure(scene, w)
    types = []
    for j, n in enumerate(counts):
        direct = bool(int(row["mask"]) & (1 << j))
        if n in (0, nf) and direct:
            raise ValueError("constant channel flagged as a direct interface")
        types.append("all_dark" if n == 0 else "all_lit" if n == nf else
                     "direct_interface" if direct else "mixed_no_interface")
    return dict(side=int(row["L"]), free=nf, lit_by_source=counts, types=types,
                any_source_lit_voxels=total_lit)


def worker(server, root, gpu, case, cfg, folder, stack_interval):
    with (folder / "worker.log").open("a", buffering=1) as log:
        os.dup2(log.fileno(), 1)
        os.dup2(log.fileno(), 2)
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
        configure_paths(server)
        faulthandler.enable(file=log)
        faulthandler.dump_traceback_later(stack_interval, repeat=True, file=log)
        try:
            from rind3d_100k.storage import scene_path, task_key
            from rind3d_100k.labels import decode_cells, label_task
            slot, w, j = case
            path = scene_path(root, slot)
            with np.load(path, allow_pickle=False) as row:
                obs = row["windows"][w]
            task = (str(root), slot, w, j, int(obs["L"]), bool(int(obs["mask"]) & (1 << j)))
            result = label_task(task, "fastlabel", {"fastlabel": cfg})
            if "arrays" not in result:
                raise RuntimeError(result.get("trace") or result.get("error"))
            meta = result["meta"]
            check_certificate(meta, task_key(slot, w, j))
            cell, volumes, _ = decode_cells(result["arrays"])
            cell, mass = normalized(cell, volumes)
            np.savez_compressed(folder / "field.tmp.npz", cell=cell, mass=mass)
            (folder / "field.tmp.npz").replace(folder / "field.npz")
            meta = json.loads(json.dumps(meta, default=lambda x: x.item(), allow_nan=False))
            write_json(folder / "result.json", dict(status="field_saved", engine_meta=meta, within_tv_005=True))
        except Exception:
            traceback.print_exc(file=log)
            raise
        finally:
            faulthandler.cancel_dump_traceback_later()


def supervise(process, timeout, heartbeat, name):
    start = time.monotonic()
    process.start()
    try:
        print(f"{name} start | pid={process.pid} timeout={timeout}s", flush=True)
        while process.is_alive():
            remaining = timeout - (time.monotonic() - start)
            if remaining <= 0:
                return "timeout"
            process.join(min(remaining, heartbeat))
            if process.is_alive():
                print(f"{name} running | elapsed={time.monotonic()-start:.0f}s", flush=True)
        return "returned" if process.exitcode == 0 else "error"
    finally:
        if process.is_alive():
            process.kill()
        process.join()


def inventory(root, accepted):
    from rind3d_100k.storage import SceneFile, scene_path
    counts = Counter()
    windows = all_positive = all_dark = all_channels_lit = 0
    for slot in sorted(accepted):
        scene = SceneFile(scene_path(root, slot))
        for w in range(len(scene.W)):
            summary = inspect_window(scene, w)
            counts.update(summary["types"])
            windows += 1
            all_dark += summary["any_source_lit_voxels"] == 0
            all_positive += summary["any_source_lit_voxels"] == summary["free"]
            all_channels_lit += all(k == "all_lit" for k in summary["types"])
    return dict(scenes=len(accepted), windows=windows, source_window_pairs=sum(counts.values()),
                responding_source_windows=sum(counts.values()) - counts["all_dark"],
                interface_label_targets=counts["direct_interface"],
                skipped_dark=counts["all_dark"],
                channels=dict(counts),
                whole_window_all_dark=all_dark, whole_window_everywhere_positive=all_positive,
                whole_window_all_channels_lit=all_channels_lit)


def parse_case(value):
    try:
        slot, w, j = map(int, value.split(":"))
        if min(slot, w, j) < 0:
            raise ValueError
        return slot, w, j
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected nonnegative SLOT:WINDOW:SOURCE") from exc


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "server", "output"):
        p.add_argument("--" + arg, type=Path, required=True)
    p.add_argument("--case", type=parse_case, action="append")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--s6-eps", type=float, help=argparse.SUPPRESS)
    p.add_argument("--timeout", type=int, default=600, help="wall seconds per engine per channel")
    p.add_argument("--heartbeat", type=int, default=15)
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--inspect-only", action="store_true")
    modes.add_argument("--inventory", action="store_true", help="count all channels in the physical manifest")
    p.add_argument("--compare", action="store_true", help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.gpu < 0 or min(a.timeout, a.heartbeat) < 1:
        p.error("invalid GPU or time limit")
    if a.inventory and a.case:
        p.error("--inventory covers the entire source dataset")
    if a.s6_eps is not None or a.compare:
        print("Using the original v3 direct-interface rule and FastLabel.", flush=True)
    server, root = a.server.resolve(), a.root.resolve()
    configure_paths(server)
    from rind3d_100k.storage import SceneFile, scene_path, task_key
    cfg = json.loads((root / "CONTRACT.json").read_text())
    if cfg != json.loads((server / "RIND3D_Dataset100K/contract/RIND3D_100K_CONTRACT_v3.json").read_text()):
        p.error("expected the installed v3 physical contract")
    accepted = manifest(root)
    a.output.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix="probe_", dir=a.output.resolve()))
    print(f"Results: {run}", flush=True)
    if a.inventory:
        report = inventory(root, accepted)
        write_json(run / "inventory.json", report)
        print(json.dumps(report))
        return 0
    cfg = cfg["labels"]["fastlabel"]
    report = dict(root=str(root), gpu=a.gpu, timeout_s=a.timeout, config=cfg,
                  purpose="isolated research experiment", cases={}, trials=[])
    plan = []
    for case in dict.fromkeys(a.case or DEFAULT_CASES):
        slot, w, j = case
        path = scene_path(root, slot)
        if slot not in accepted or file_sha(path) != accepted[slot]:
            p.error(f"missing or changed physical scene {slot}")
        scene = SceneFile(path)
        if w >= len(scene.W) or j >= scene.k or int(scene.meta["slot"]) != slot:
            p.error(f"invalid case {case}")
        info = inspect_window(scene, w)
        kind = info["types"][j]
        engine = "v34" if kind == "direct_interface" else None
        key = task_key(*case)
        report["cases"][key] = dict(info, channel=kind, engine=engine, physical_sha256=accepted[slot])
        print(f"{key} {kind} | lit/free={info['lit_by_source'][j]}/{info['free']} engine={engine}", flush=True)
        if engine is None:
            reason = "skipped_no_response" if kind == "all_dark" else "skipped_no_direct_interface"
            trial = dict(case=key, engine=None, status=reason)
            report["trials"].append(trial)
            print(json.dumps(trial), flush=True)
        else:
            plan.append(case)
    report["planned"] = [[task_key(*case), "v34"] for case in plan]
    write_json(run / "report.json", report)
    if a.inspect_only:
        return 0
    for case in plan:
        key = task_key(*case)
        name = key.replace(":", "_") + "_v34"
        folder = run / name
        folder.mkdir()
        t0 = time.monotonic()
        proc = mp.get_context("spawn").Process(target=worker, args=(
            server, root, a.gpu, case, cfg, folder, min(60, max(1, a.timeout / 2))))
        status = supervise(proc, a.timeout, a.heartbeat, name)
        trial = dict(case=key, engine="v34", eps=cfg["eps"], status=status, exit_code=proc.exitcode,
                     elapsed_s=round(time.monotonic()-t0, 2), folder=folder.name)
        if status == "returned":
            result = json.loads((folder / "result.json").read_text())
            trial.update(status=result["status"], tv_bound=result["engine_meta"]["tv_bound"],
                         within_tv_005=result["within_tv_005"])
        report["trials"].append(trial)
        write_json(run / "report.json", report)
        print(json.dumps(trial), flush=True)
    return int(any(r["status"] not in {"field_saved", "skipped_no_response", "skipped_no_direct_interface"}
                   for r in report["trials"]))


if __name__ == "__main__":
    sys.exit(main())
