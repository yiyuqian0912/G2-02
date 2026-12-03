"""RIND physical-source supervision. Sparse cells use x * 128**2 + y * 128 + z."""
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3

import numpy as np
import zstandard as zstd

GRID = 128
LEGACY_SQLITE_SCHEMA = "rind3d-responding-sources-v2"
ACCEPT = {"certified", "certified_stat"}


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def db_path(out, slot):
    return Path(out) / "scenes" / f"{slot // 1000:04d}" / f"{slot:06d}.sqlite"


def strengths(seed, slot, k):
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, slot])))
    a = 1.0 - rng.random(k)
    # Match the RDS minimum=0 stream and enforce the open interval at both endpoints.
    while np.any(a == 1):
        a[a == 1] = 1.0 - rng.random(np.count_nonzero(a == 1))
    return a


def window_exposure(scene, w):
    """Count positive voxels per physical source on the packed, free-space crop."""
    voxels = int(scene.W[w]["L"]) ** 3

    def packed(j):
        offset, size = scene._pos[w, j]
        raw = scene.dz.decompress(scene.blob[offset:offset + size])
        if len(raw) != (voxels + 7) // 8:
            raise ValueError("invalid packed crop length")
        return int.from_bytes(raw, "big") >> (-voxels % 8)

    free = ((1 << voxels) - 1) ^ packed(-1)
    union = 0
    counts = []
    for j in range(scene.k):
        lit = packed(j) & free
        counts.append(lit.bit_count())
        union |= lit
    return free.bit_count(), counts, union.bit_count()


def validate_mass(cells, q):
    if (cells.ndim != 1 or q.shape != cells.shape or not len(cells)
            or cells[0] < 0 or cells[-1] >= GRID**3 or np.any(cells[1:] <= cells[:-1])
            or not np.isfinite(q).all() or np.any(q < 0)
            or abs(float(q.sum(dtype=np.float64)) - 1) > 1e-10):
        raise ValueError("invalid sparse source-location mass")


def normalized(cells, volumes):
    cells = np.asarray(cells)
    values = np.asarray(volumes, dtype="<f8")
    if (cells.dtype.kind not in "ui" or cells.shape != values.shape or cells.ndim != 1
            or np.any(cells >= GRID**3) or np.any(cells < 0)
            or not np.isfinite(values).all() or np.any(values < 0)):
        raise ValueError("invalid cell volumes")
    total = values.sum()
    if not np.isfinite(total) or total <= 0:
        raise ValueError("empty feasible volume")
    keep = values > 0
    cells = cells[keep].astype("<i4")
    q = (values / total)[keep]
    validate_mass(cells, q)
    return cells, q


def fused(fields):
    if len(fields) == 1:
        return fields[0]
    dense = np.zeros(GRID**3, np.float64)
    for cells, q in fields:
        dense[cells] = np.maximum(dense[cells], q)
    cells = np.flatnonzero(dense)
    return normalized(cells, dense[cells])


def encode(cells, q):
    validate_mass(cells, q)
    codec = zstd.ZstdCompressor(level=3, write_checksum=True)
    deltas = np.diff(cells, prepend=np.int32(0)).astype("<i4", copy=False)
    # Byte-shuffling is reversible and improves compression of binary64 cell masses.
    shuffled = np.ascontiguousarray(q, dtype="<f8").view("u1").reshape(-1, 8).T.tobytes()
    return codec.compress(deltas.tobytes()), codec.compress(shuffled)


def decode(row):
    codec = zstd.ZstdDecompressor()
    d = np.frombuffer(codec.decompress(row[0]), dtype="<i4")
    cells = np.cumsum(d, dtype=np.int64)
    raw = np.frombuffer(codec.decompress(row[1]), dtype="u1").reshape(8, -1)
    q = np.ascontiguousarray(raw.T).reshape(-1).view("<f8")
    validate_mass(cells, q)
    return cells, q


def get_field(db, window, source):
    row = db.execute("SELECT cells, mass FROM fields WHERE w=? AND j=?", (window, source)).fetchone()
    if row is None:
        raise KeyError(f"missing field for window={window}, source={source}")
    return decode(row)


def check_certificate(meta, key):
    if (meta.get("key") != key or meta.get("status") not in ACCEPT or
            not 0 <= float(meta["tv_bound"]) <= 0.05 or not meta.get("certificate") or
            meta.get("engine_version") != "fastlabel-v3.4"):
        raise ValueError(f"{key}: rejected label: {meta.get('status')} TV={meta.get('tv_bound')}")


def write_field(db, w, j, field, meta):
    c, p = encode(*field)
    with db:
        db.execute("INSERT INTO fields VALUES (?,?,?,?,?)",
                   (w, j, c, p, json.dumps(meta, allow_nan=False,
                                          default=lambda item: item.item())))


def open_store(path, identity):
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    try:
        db.execute("PRAGMA synchronous=FULL")
        db.execute("CREATE TABLE IF NOT EXISTS scene (id INTEGER PRIMARY KEY CHECK(id=1), identity TEXT NOT NULL)")
        db.execute("CREATE TABLE IF NOT EXISTS checks (name TEXT PRIMARY KEY)")
        db.execute("CREATE TABLE IF NOT EXISTS fields (w INTEGER, j INTEGER, cells BLOB NOT NULL, "
                   "mass BLOB NOT NULL, meta TEXT NOT NULL, PRIMARY KEY(w,j)) WITHOUT ROWID")
        expected = json.dumps(identity, sort_keys=True, allow_nan=False)
        with db:
            db.execute("INSERT OR IGNORE INTO scene VALUES(1,?)", (expected,))
        if db.execute("SELECT identity FROM scene WHERE id=1").fetchone()[0] != expected:
            raise ValueError(f"scene, seed, or contract mismatch: {path}")
        return db
    except BaseException:
        db.close()
        raise


def read_window(physical_root, output=None, slot=None, window=None):
    """Read native v3 targets. An explicit old SQLite path reopens an archived v2 delivery."""
    if isinstance(output, (int, np.integer)):
        if slot is not None and window is not None:
            raise TypeError("window specified twice")
        slot, window, output = output, window if window is not None else slot, None
    if slot is None or window is None:
        raise TypeError("a scene slot and window index are required")
    if output is None:
        from v3_windows import read_window as read_v3
        return read_v3(physical_root, slot, window)
    from rind3d_100k.storage import SceneFile, scene_path
    path = db_path(output, slot)
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        info = json.loads(db.execute("SELECT identity FROM scene WHERE id=1").fetchone()[0])
        if info["schema"] != LEGACY_SQLITE_SCHEMA or slot != info["slot"] or not 0 <= window < info["windows"]:
            raise ValueError("unexpected supervision schema, scene or window")
        base = scene_path(physical_root, slot)
        if file_sha(base) != info["physical_sha256"]:
            raise ValueError("source fields paired with the wrong physical scene")
        sc = SceneFile(base)
        a = np.asarray(info["strengths"], np.float64)
        solid = sc.crop(window, -1)
        masks = np.stack([sc.crop(window, j) for j in range(sc.k)])
        masks[:, solid] = False
        ids = np.flatnonzero(masks.any(axis=(1, 2, 3)))
        masks, a = masks[ids], a[ids]
        independent = masks * a[:, None, None, None]
        fields = [get_field(db, window, int(j)) for j in ids]
        combined = get_field(db, window, -1) if len(ids) else None
        return dict(scene_id=sc.meta["scene_id"], window=window, origin_xyz=sc.origin(window),
                    solid=solid, source_ids=ids, source_xyz=sc.sources()[ids], strengths=a, visibility=masks,
                    source_response=independent, response=independent.sum(axis=0),
                    source_fields=fields, fused_field=combined)
