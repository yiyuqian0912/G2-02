"""Frozen v3 single-source examples, streamed from the two existing per-scene archives."""
import hashlib
import importlib.util
import io
import json
import os
import sys
from collections import Counter, OrderedDict
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
SERVER = Path(os.environ.get("R3D_SERVER_DIR", HERE.parent))
if not (SERVER / "RIND3D_Dataset100K").is_dir():
    SERVER = HERE.parents[2] / "Phase4_Multi_Source_3D"
sys.path[1:1] = [str(SERVER / "RIND3D_Dataset100K"), str(SERVER / "RIND3D_StudentResearch/pilot"),
                str(SERVER / "all_sources"), str(HERE.parent / "rind3d_delivery")]

# The Linux rendering and training environments can be separate. Import only the
# matching zstandard package, without putting another environment's numpy/torch on sys.path.
if importlib.util.find_spec("zstandard") is None:
    tag = f"python{sys.version_info.major}.{sys.version_info.minor}"
    for env in (SERVER / ".runtime_reuse", SERVER / ".viewer-venv"):
        package = env / "lib" / tag / "site-packages/zstandard"
        if (package / "__init__.py").is_file():
            spec = importlib.util.spec_from_file_location("zstandard", package / "__init__.py")
            module = importlib.util.module_from_spec(spec)
            sys.modules["zstandard"] = module
            spec.loader.exec_module(module)
            break

import zstandard
from fields import ACCEPT, check_certificate, normalized
from rind3d_100k.storage import labels_path, scene_path, task_key

SCENE = np.dtype([("slot", "<i4"), ("id", "S64"), ("physical", "S64"), ("labels", "S64"),
                  ("split", "u1"), ("k", "u1"), ("sides", "<u2", 12), ("masks", "u1", 12)])
SPLITS = ("train", "val", "test")


def records(path):
    with path.open("rb") as f:
        for line in f:
            if not line.endswith(b"\n"):
                break  # the generation process may still be appending
            yield json.loads(line)


def checked_archive(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"{path} differs from its frozen manifest")
    return np.load(io.BytesIO(data), allow_pickle=False)


def make_snapshot(root, path, require_scenes=0, *, complete_windows_only=False):
    if path.exists():
        raise FileExistsError(f"{path} exists; use it to resume, or choose a new output for a new snapshot")
    contract = json.loads((root / "CONTRACT.json").read_text())
    if contract["contract"] != "rind3d-100k-contract-v3":
        raise ValueError("Expected the v3 direct-interface contract")
    merged = {int(r["slot"]): r["sha256"] for r in records(root / "labels/consolidated.jsonl")}
    rows, seen, counts = [], {}, Counter()
    for rec in records(root / "manifest/physical.jsonl"):
        if rec["status"] != "accepted":
            continue
        slot = int(rec["slot"])
        if slot in seen:
            if seen[slot] != rec["sha256"]:
                raise ValueError(f"conflicting scene at slot {slot}")
            continue
        seen[slot] = rec["sha256"]
        if slot not in merged:
            counts["awaiting_consolidation"] += 1
            continue
        k = int(rec["k"])
        wins = rec["windows"]
        if len(wins) != 12 or not 1 <= k <= 4:
            raise ValueError(f"invalid scene {slot}")
        with checked_archive(labels_path(root, slot), merged[slot]) as z:
            status = json.loads(z["status"].tobytes())
            metadata = json.loads(z["metas"].tobytes())
        certified = set()
        for meta in metadata:
            key = meta["key"]
            if status[key] != meta["status"]:
                raise ValueError(f"inconsistent label {key}")
            if status[key] in ACCEPT:
                check_certificate(meta, key)
                if key in certified:
                    raise ValueError(f"duplicate label {key}")
                certified.add(key)
        masks = np.zeros(12, dtype=np.uint8)
        for w, (side, flags, *_) in enumerate(wins):
            if side not in (64, 128, 256) or not 0 < flags < (1 << k):
                raise ValueError(f"invalid window {slot}/{w}")
            for j in range(k):
                key = task_key(slot, w, j)
                if flags & (1 << j):
                    if key in certified:
                        masks[w] |= 1 << j
                        certified.remove(key)
                    elif status[key] in ACCEPT:
                        raise ValueError(f"missing certificate metadata {key}")
                    else:
                        counts["excluded_" + status[key]] += 1
                elif status[key] != "not_computed":
                    raise ValueError(f"unexpected label for a source without an interface: {key}")
            if complete_windows_only and masks[w] != flags:
                counts["windows_with_incomplete_joint_target"] += 1
                masks[w] = 0
        if certified:
            raise ValueError(f"extra certified keys at slot {slot}")
        if not masks.any():
            counts["scenes_without_certified_targets"] += 1
            continue
        scene_id = rec["scene_id"]
        bucket = int(hashlib.sha256(scene_id.encode()).hexdigest(), 16) % 100
        fold = 0 if bucket < 80 else (1 if bucket < 90 else 2)
        rows.append((slot, scene_id, rec["sha256"], merged[slot], fold, k, [w[0] for w in wins], masks))
        if len(rows) % 5000 == 0:
            print(f"indexed {len(rows)} scenes", flush=True)
    if len(rows) < require_scenes or not rows:
        raise ValueError(f"only {len(rows)} scenes with certified targets; requested {require_scenes}")
    table = np.sort(np.array(rows, dtype=SCENE), order="slot")
    if len(np.unique(table["id"])) != len(table):
        raise ValueError("duplicate physical scene ID in snapshot")
    report = {"physical_accepted": len(seen), "with_certified_targets": len(rows), "skipped": dict(counts)}
    if complete_windows_only:
        report["complete_windows_only"] = True
    for i, split in enumerate(SPLITS):
        subset = table[table["split"] == i]
        n = sum(int(((subset["masks"] >> j) & 1).sum()) for j in range(4))
        report[split] = dict(scenes=len(subset), windows=int((subset["masks"] != 0).sum()), examples=n)
        if not n:
            raise ValueError(f"empty {split} split")
    with path.with_suffix(".tmp").open("wb") as f:
        np.savez(f, scenes=table, report=json.dumps(report), root=str(root.resolve()))
    path.with_suffix(".tmp").replace(path)
    print(json.dumps(report), flush=True)


class Dataset(torch.utils.data.Dataset):
    def __init__(self, root, table, split, limit=0, seed=0):
        self.root, self.evaluate = root, split == "test"
        self.scenes = table[table["split"] == SPLITS.index(split)]
        raw = self.sample_keys()
        self.keys = np.stack(raw, axis=1).astype(np.int32)
        if 0 < limit < len(self.keys):
            take = np.random.default_rng(seed).choice(len(self.keys), limit, replace=False)
            self.keys = self.keys[np.sort(take)]
        self.cache = OrderedDict()
        self.codec = None

    def sample_keys(self):
        return np.nonzero((self.scenes["masks"][:, :, None] >> np.arange(4, dtype=np.uint8)) & 1)

    def __len__(self):
        return len(self.keys)

    def load_scene(self, i):
        if i in self.cache:
            self.cache.move_to_end(i)
            return self.cache[i]
        row = self.scenes[i]
        slot = int(row["slot"])
        with checked_archive(scene_path(self.root, slot), row["physical"].decode()) as sc:
            meta = json.loads(sc["meta"].tobytes())
            if meta["scene_id"] != row["id"].decode() or int(meta["slot"]) != slot:
                raise ValueError(f"wrong physical scene at {slot}")
            windows = sc["windows"]
            index = {(w, j): (off, n) for w, j, off, n in sc["obs_index"]}
            xyz = None
            if self.evaluate:
                xyz = np.array([[float.fromhex(str(v)) for v in point] for point in sc["sources_hex"]])
            blob = sc["obs"].tobytes()
        with checked_archive(labels_path(self.root, slot), row["labels"].decode()) as lab:
            offsets, cells, volumes = lab["offsets"], lab["cell"], lab["lo"]
            metas = json.loads(lab["metas"].tobytes())
            spans = {m["key"]: offsets[n:n+2] for n, m in enumerate(metas)}
        item = windows, index, blob, xyz, spans, cells, volumes
        self.cache[i] = item
        if len(self.cache) > 12:
            self.cache.popitem(last=False)
        return item

    def __getitem__(self, idx):
        i, w, j = self.keys[max(idx, 0)]
        row = self.scenes[i]
        windows, index, blob, xyz, spans, cells, volumes = self.load_scene(i)
        rec = windows[w]
        side = int(rec["L"])
        if side != row["sides"][w] or not int(rec["mask"]) & (1 << int(j)):
            raise ValueError(f"physical window and label manifest disagree at {row['slot']}/{w}/{j}")
        if self.codec is None:
            self.codec = zstandard.ZstdDecompressor()
        packed = []
        for channel in (-1, j):
            off, n = index[w, channel]
            bits = self.codec.decompress(blob[off:off+n])
            if len(bits) != side**3 // 8:
                raise ValueError("invalid packed crop")
            packed.append(np.frombuffer(bits, np.uint8))
        a, b = spans[task_key(row["slot"], w, j)]
        c, q = normalized(cells[a:b], volumes[a:b])
        return dict(bits=np.stack(packed), origin=[int(rec[d]) for d in "xyz"], side=side,
                    cells=c, q=q, valid=idx >= 0, source=xyz[j] if self.evaluate else None,
                    key=(int(row["slot"]), int(w), int(j)))


def collate(rows):
    sides = np.array([r["side"] for r in rows])
    # Keep the packed cubes; unpack and measure free/free boundaries on the training device.
    groups = []
    for side in np.unique(sides):
        indices = np.flatnonzero(sides == side)
        groups.append((int(side), torch.from_numpy(indices),
                       torch.from_numpy(np.stack([rows[i]["bits"] for i in indices]))))
    return dict(groups=groups, side=torch.from_numpy(sides), origin=torch.tensor([r["origin"] for r in rows]),
                tb=torch.repeat_interleave(torch.arange(len(rows)), torch.tensor([len(r["q"]) for r in rows])),
                cells=torch.from_numpy(np.concatenate([r["cells"] for r in rows]).astype(np.int64)),
                q=torch.from_numpy(np.concatenate([r["q"] for r in rows]).astype(np.float32)),
                valid=torch.tensor([r["valid"] for r in rows]), keys=[r["key"] for r in rows],
                xyz=torch.from_numpy(np.stack([r["source"] for r in rows])) if rows[0]["source"] is not None else None)


@lru_cache(maxsize=32)
def _count_table(width, device):
    bits = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1)
    counts = bits.reshape(256, 8 // width, width).sum(-1, dtype=np.uint8)
    return torch.from_numpy(counts).to(device)


def _packed_features(v, side):
    """Exact half-up quantisation on XYZ cells, starting from MSB-first ZYX bytes."""
    width = side // 32
    solid, lit = v.reshape(-1, 2, side, side, side // 8).unbind(1)
    free = ~solid
    lit = lit & free

    # Bring the +X neighbour to the bit for the current voxel, including byte seams.
    next_lit, next_free = lit << 1, free << 1
    next_lit[..., :-1] |= lit[..., 1:] >> 7
    next_free[..., :-1] |= free[..., 1:] >> 7
    transition = free & next_free & (lit ^ next_lit)
    edge = transition | (transition >> 1)
    edge[..., 1:] |= transition[..., :-1] << 7
    for axis in (1, 2):  # Z and Y: each byte represents eight parallel face comparisons.
        lo, hi = [slice(None)] * 4, [slice(None)] * 4
        lo[axis], hi[axis] = slice(None, -1), slice(1, None)
        lo, hi = tuple(lo), tuple(hi)
        change = free[lo] & free[hi] & (lit[lo] ^ lit[hi])
        edge[lo] |= change
        edge[hi] |= change

    table = _count_table(width, v.device)
    def pool(mask):
        counts = table.index_select(0, mask.reshape(-1).long())
        return counts.reshape(len(v), 32, width, 32, width, 32).sum((2, 4), dtype=torch.int32)

    volume = width ** 3
    light, blocked = pool(lit), pool(solid)
    total = torch.stack((light, volume - light - blocked, blocked, pool(edge)), dim=1)
    return ((255 * total + volume // 2) // volume).byte().transpose(2, 4)


@torch.no_grad()
def features(batch, device):
    out = torch.empty((len(batch["side"]), 4, 32, 32, 32), device=device, dtype=torch.uint8)
    for side, ids, packed in batch["groups"]:
        if side not in (64, 128, 256):
            raise ValueError(f"unsupported archive side {side}")
        # Bound temporary lookup indices; one chunk holds up to 16 MiB of packed input.
        chunk = max(1, (16 * 2**20) // (2 * side**3 // 8))
        for start in range(0, len(ids), chunk):
            v = packed[start:start+chunk].to(device, non_blocking=True)
            where = ids[start:start+chunk].to(device, non_blocking=True)
            out.index_copy_(0, where, _packed_features(v, side))
    return out
