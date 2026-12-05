"""Train on the current mixed-response locator's frozen v3 archive."""
from dataclasses import dataclass
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from torch.utils.data import Dataset

from Baseline.observation import LABEL_GRID, WORLD, Reading
from locator_data import SCENE, SPLITS, make_snapshot
from scene import observed, qualified, source_positions
from rind3d_100k.storage import scene_path, sha256_file
from window_data import Windows


def frozen_snapshot(path):
    data = Path(path).read_bytes()
    with np.load(io.BytesIO(data), allow_pickle=False) as store:
        table = store["scenes"]
        if "report" not in store or json.loads(str(store["report"])).get("complete_windows_only") is not True:
            raise ValueError("the direct mixed-response baseline requires a complete-window Teacher snapshot")
    if (table.dtype != SCENE or table.ndim != 1 or len(np.unique(table["slot"])) != len(table)
            or len(np.unique(table["id"])) != len(table) or np.any(table["split"] >= len(SPLITS))):
        raise ValueError("invalid frozen locator snapshot")
    # Same split as locator_data.make_snapshot, without importing the physical generator.
    for row in table:
        bucket = int(hashlib.sha256(row["id"]).hexdigest(), 16) % 100
        fold = 0 if bucket < 80 else (1 if bucket < 90 else 2)
        if fold != row["split"]:
            raise ValueError("snapshot split disagrees with the reference scene assignment")
    return table, hashlib.sha256(data).hexdigest()


@dataclass(frozen=True)
class Example:
    windows: tuple[Reading, ...]
    target: tuple[np.ndarray, np.ndarray]
    key: tuple[int, ...]
    valid: bool
    sources: np.ndarray | None = None  # supervision/evaluation only


def archived_measurement(row):
    """Measure the sum once. No bitplane, strength, source ID or LUT leaves here."""
    bits = row["bits"].numpy()
    side = row["side"]
    code = np.unpackbits(bits[0]).reshape((side,) * 3)
    code <<= 4
    amplitudes = row["amplitudes"]
    for j in range(len(amplitudes)):
        mask = np.unpackbits(bits[j+1]).reshape(code.shape)
        code |= mask << j
    code[code >= 16] = 16
    lut = np.array([sum(a for j, a in enumerate(amplitudes) if state & (1 << j))
                    for state in range(16)] + [0.])
    levels, values = observed(code, lut)
    return Reading(tuple(row["origin"]), levels, values)


class Archive(Dataset):
    def __init__(self, root, table, split, limit=0, seed=17):
        self.dataset = Windows(root, table, split, limit, seed)
        self.keys = self.dataset.keys  # consumed by the repository's scene-group batch sampler

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        row = self.dataset[idx]
        return Example((archived_measurement(row),), row["target"], row["key"],
                       row["valid"], row["xyz"])


def rebin(target, grid):
    """Smoke-only coarsening of a sparse XYZ probability target by summing mass."""
    cells, masses = target
    if grid == LABEL_GRID:
        return cells, masses
    factor = LABEL_GRID // grid
    a = cells // LABEL_GRID**2
    b = cells // LABEL_GRID % LABEL_GRID
    c = cells % LABEL_GRID
    new, index = np.unique((a//factor * grid + b//factor) * grid + c//factor, return_inverse=True)
    return new, np.bincount(index, weights=masses)


def coordinate_target(sources):
    coords = np.asarray(sources, dtype=np.float64)
    if (coords.ndim != 2 or coords.shape[1] != 3 or not len(coords)
            or not np.isfinite(coords).all() or np.any(coords < 0) or np.any(coords >= WORLD)):
        raise ValueError("source target is outside the world")
    xyz = (coords // (WORLD // LABEL_GRID)).astype(np.int64)
    cells, counts = np.unique((xyz[:, 0] * LABEL_GRID + xyz[:, 1]) * LABEL_GRID + xyz[:, 2],
                             return_counts=True)
    return cells, counts / counts.sum()


def cohorts(root, table, *, seed, limit=0):
    """Same source-free zone and scene shuffle as the dynamic RIND3D experiment."""
    folds = {s: [] for s in SPLITS}
    for row in table:
        slot = int(row["slot"])
        path = scene_path(root, slot)
        sha = row["physical"].decode()
        if sha256_file(path) != sha:
            raise ValueError(f"physical data changed for slot {slot}")
        with np.load(path, allow_pickle=False) as scene:
            coords = source_positions(scene)
        if qualified(coords):
            folds[SPLITS[int(row["split"])]].append(
                dict(slot=slot, id=row["id"].decode(), sha=sha, k=int(row["k"])))
    for i, split in enumerate(SPLITS):
        np.random.default_rng([seed, i, 171]).shuffle(folds[split])
        if limit:
            folds[split] = folds[split][:limit]
    return folds


def read_cohorts(path, table, protocol, signature):
    """Accept both the shared Baseline output and the main model's scenes.json."""
    saved = json.loads(Path(path).read_text())
    if saved.get("snapshot_sha256", signature) != signature:
        raise ValueError("cohort and Teacher snapshot differ")
    # Main hashes the SCENE table; Baseline additionally pins the complete NPZ bytes.
    if "snapshot" in saved["protocol"] and saved["protocol"]["snapshot"] != hashlib.sha256(table.tobytes()).hexdigest():
        raise ValueError("cohort and Teacher snapshot table differ")
    for name in ("side", "initial", "max_tile", "seed", "zone"):
        if saved["protocol"].get(name) != protocol[name]:
            raise ValueError(f"cohort acquisition parameter differs: {name}")
    for name in ("budget_percents", "budget_voxels"):
        if name in saved["protocol"] and saved["protocol"][name] != protocol[name]:
            raise ValueError(f"cohort budget differs: {name}")
    folds = saved["folds"]
    if set(folds) != set(SPLITS):
        raise ValueError("unexpected acquisition splits")
    original = {int(r["slot"]): r for r in table}
    seen = set()
    for i, split in enumerate(SPLITS):
        if not folds[split]:
            raise ValueError(f"empty acquisition split {split}")
        for row in folds[split]:
            ref = original[row["slot"]]
            if (row["slot"] in seen or int(ref["split"]) != i or row["sha"] != ref["physical"].decode()
                    or row["id"] != ref["id"].decode() or row["k"] != int(ref["k"])):
                raise ValueError("acquisition cohort differs from the frozen archive or leaks splits")
            seen.add(row["slot"])
    return folds
