"""Resume the frozen v3 physical and label campaign in its original compressed store."""
import argparse
import fcntl
import itertools
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from fields import ACCEPT, check_certificate, file_sha


def write_json(path, data):
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            json.dump(data, stream, indent=2, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def configure_paths(server):
    sys.path[:0] = [str(server / "RIND3D_Dataset100K"), str(server / "RIND3D_Dataset1K"),
                    str(server / "RIND3D_Posterior/src")]


def manifest(root):
    from rind3d_100k.storage import read_jsonl
    scenes = {}
    for r in read_jsonl(root / "manifest/physical.jsonl"):
        if r.get("status") == "accepted":
            slot = int(r["slot"])
            if slot in scenes and scenes[slot] != r["sha256"]:
                raise ValueError(f"conflicting physical records at slot {slot}")
            scenes[slot] = r["sha256"]
    return scenes


def gpu_ids(spec):
    ids = []
    for token in spec.split(","):
        ends = [int(x) for x in token.split("-")]
        if len(ends) > 2 or ends[0] < 0 or ends[-1] < ends[0]:
            raise ValueError(f"invalid GPU list: {spec}")
        ids.extend(str(i) for i in range(ends[0], ends[-1]+1))
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate physical GPU")
    return ids


def audit(root, slots):
    """Check physical identity and the certificate/status of each expected window/source key."""
    import numpy as np
    from rind3d_100k.storage import labels_path, read_jsonl, scene_path, task_key

    records = {int(r["slot"]): r for r in read_jsonl(root / "manifest/physical.jsonl") if r["status"] == "accepted"}
    merged = {int(r["slot"]): r for r in read_jsonl(root / "labels/consolidated.jsonl")}
    pending = []
    windows = targets = ready = 0
    for slot in slots:
        rec = records.get(slot)
        if rec is None:
            pending.append(slot)
            continue
        if file_sha(scene_path(root, slot)) != rec["sha256"]:
            raise ValueError(f"physical checksum mismatch: {slot}")
        masks = [int(w[1]) for w in rec["windows"]]
        k = int(rec["k"])
        if len(masks) != 12 or not 1 <= k <= 4 or any(not 0 < m < 1 << k for m in masks):
            raise ValueError(f"invalid v3 window mask at slot {slot}")
        windows += len(masks)
        expected = {task_key(slot, w, j) for w, m in enumerate(masks) for j in range(k) if m & (1 << j)}
        targets += len(expected)
        entry = merged.get(slot)
        path = labels_path(root, slot)
        if entry is None or not path.is_file():
            pending.append(slot)
            continue
        if file_sha(path) != entry["sha256"]:
            raise ValueError(f"consolidated label checksum mismatch: {slot}")
        with np.load(path, allow_pickle=False) as raw:
            status = json.loads(raw["status"].tobytes())
            metas = json.loads(raw["metas"].tobytes())
        keys = {task_key(slot, w, j) for w in range(len(masks)) for j in range(k)}
        if set(status) != keys or any(status[key] != "not_computed" for key in keys - expected):
            raise ValueError(f"unexpected label selection: {slot}")
        certified = set()
        for meta in metas:
            key = meta["key"]
            if key not in expected or meta["status"] != status[key] or key in certified:
                raise ValueError(f"unexpected label metadata: {key}")
            if status[key] in ACCEPT:
                check_certificate(meta, key)
                certified.add(key)
        ready += len(certified)
        if certified != expected:
            pending.append(slot)
    return dict(scenes_requested=len(slots), windows=windows, interface_labels=targets,
                certified_labels=ready, incomplete_slots=len(pending)), pending


def generate_range(server, root, first, last, gpus, reserve):
    """Use the original v3 scheduler for both geometry and labels, with a disk reserve."""
    if shutil.disk_usage(root).free < reserve:
        raise OSError(f"insufficient free space on {root}")
    command = [sys.executable, str(server / "RIND3D_Dataset100K/scripts/run_node.py"),
               "--root", str(root), "--slots", f"{first}:{last}", "--label-slots", f"{first}:{last}",
               "--gpus", gpus, "--label-engine", "fastlabel", "--retry-failed"]
    print(f"v3 slots [{first},{last}) | physical and direct-interface labels | {root}", flush=True)
    with subprocess.Popen(command) as proc:
        try:
            while True:
                try:
                    code = proc.wait(timeout=5)
                    break
                except subprocess.TimeoutExpired:
                    if shutil.disk_usage(root).free < reserve:
                        raise OSError(f"disk reserve reached on {root}; committed data can be resumed")
        except BaseException:
            proc.terminate()
            raise
        if code:
            raise subprocess.CalledProcessError(code, command)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("pilot", "full"))
    p.add_argument("--server", type=Path, required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--count", type=int)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--gpus", default="0-7")
    p.add_argument("--min-free-gib", type=float, default=4)
    p.add_argument("--reuse-only", action="store_true", help="read-only check of existing v3 records")
    a = p.parse_args()
    server, root = a.server.resolve(), a.root.resolve()
    configure_paths(server)
    cfg = json.loads((root / "CONTRACT.json").read_text())
    installed = json.loads((server / "RIND3D_Dataset100K/contract/RIND3D_100K_CONTRACT_v3.json").read_text())
    if cfg != installed or cfg["contract"] != "rind3d-100k-contract-v3":
        p.error("expected the original v3 physical campaign")
    n = a.count if a.count is not None else (4 if a.mode == "pilot" else cfg["n_scenes"])
    if not (0 <= a.start < a.start+n <= cfg["n_scenes"]) or not math.isfinite(a.min_free_gib) or a.min_free_gib < 0:
        p.error("invalid slot range or disk reserve")
    slots = range(a.start, a.start+n)
    if a.reuse_only:
        summary, pending = audit(root, slots)
        print(json.dumps(summary), flush=True)
        return int(bool(pending))
    gpus = ",".join(gpu_ids(a.gpus)) if a.gpus != "all" else "all"
    locks = server / "pipeline_runs"
    locks.mkdir(exist_ok=True)
    with (locks / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        summary, pending = audit(root, slots)
        print(json.dumps(summary), flush=True)
        if not pending:
            return 0
        # Supplying only incomplete ranges avoids even repacking already consolidated scenes.
        for _, group in itertools.groupby(enumerate(pending), key=lambda pair: pair[1] - pair[0]):
            span = [slot for _, slot in group]
            if (root / "STOP").exists():
                raise InterruptedError(f"STOP marker in {root}")
            generate_range(server, root, span[0], span[-1]+1, gpus, a.min_free_gib * 2**30)
        summary, pending = audit(root, slots)
        print(json.dumps(summary), flush=True)
        return int(bool(pending))


if __name__ == "__main__":
    sys.exit(main())
