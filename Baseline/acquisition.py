"""Model-independent acquisition using the 3D reference simulator and frontier."""
from contextlib import suppress
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import torch
from torch.utils.data import Dataset

from Baseline.data import Example, coordinate_target
from Baseline.observation import Reading
from Baseline.predict import ObservationMemory, as_label_grid
from Baseline.repository import LOCATOR, PHASE4
from active import (DEFAULT_BUDGETS, FIXED_SIDE, Frontier, action_features, mass_scores, quality,
                    source_neighborhoods, voxel_budget)
from scene import RES, UNIT, ZONE, Simulator, observed, qualified, setup_box


def protocol_for(cfg):
    active = cfg["active"]
    budgets = active["budgets"]
    if (not budgets or len(set(budgets)) != len(budgets)
            or any(k not in DEFAULT_BUDGETS for k in budgets)):
        raise ValueError("choose distinct 5, 10, 15 percent budgets")
    result = dict(seed=cfg["seed"], side=FIXED_SIDE, initial=64, max_tile=256, zone=ZONE,
                  budget_percents=budgets, budget_voxels={str(p): voxel_budget(p) for p in budgets})
    if "smoke_extra_tiles" in active:
        n = active["smoke_extra_tiles"]
        if cfg["profile"] != "smoke" or type(n) is not int or not 1 <= n <= 8:
            raise ValueError("small budgets are reserved for smoke profiles")
        result["max_tile"] = 64
        result["budget_voxels"] = {str(p): 64**3 + (n+i)*UNIT**3 for i, p in enumerate(budgets)}
    return result


def start_and_frontier(slot, protocol, percent):
    start, _ = setup_box(slot, protocol["seed"], protocol["side"], protocol["initial"])
    cover = Frontier(protocol["budget_voxels"][str(percent)], protocol["max_tile"])
    return start, protocol["initial"], cover


def random_path(slot, protocol, percent, seed_offset=311):
    """The reference random evaluation route depends on the legal actions only."""
    rng = np.random.default_rng([protocol["seed"], slot, seed_offset])
    origin, side, cover = start_and_frontier(slot, protocol, percent)
    path = []
    while True:
        cover.add(origin, side, 0)
        path.append(dict(origin=list(origin), side=side, used=cover.used))
        if cover.used == cover.budget:
            return path
        candidates, side, _, _ = cover.candidates()
        origin = tuple(map(int, candidates[rng.integers(len(candidates))]))


class Renderer(Simulator):
    """Reuse the reference protocol. Allow a separate, explicitly installed renderer environment."""
    def __init__(self, root, backend, device, python=None, env_file=None):
        super().__init__(root, "rows", device)
        if backend == "rows":
            return
        if device.type != "cuda":
            raise ValueError("the reference CUDA simulator needs a CUDA training device")
        default_python = PHASE4 / ".venv/bin/python"
        # Invoking the venv's symlink is essential for Python to find pyvenv.cfg.
        python = Path(python or default_python).expanduser().absolute()
        env_file = Path(env_file or PHASE4 / "r3d_env.sh").resolve()
        if not python.is_file() or not env_file.is_file():
            raise FileNotFoundError("prepare the Phase4 rendering environment or set --renderer-python and --renderer-env")
        env = os.environ.copy()
        visible = env.get("CUDA_VISIBLE_DEVICES")
        index = device.index or 0
        env["CUDA_VISIBLE_DEVICES"] = visible.split(",")[index] if visible else str(index)
        worker = LOCATOR / "budget/render_worker.py"
        worker_paths = f"{PHASE4 / 'RIND3D_Dataset100K'}:{PHASE4 / 'RIND3D_Dataset1K'}"
        self.backend = backend
        self.proc = subprocess.Popen(
            ["bash", "-c", 'source "$1" >&2 && export PYTHONPATH="$2${PYTHONPATH:+:$PYTHONPATH}" '
             '&& exec "$3" -u "$4" "$5"', "rind3d-renderer", str(env_file), worker_paths,
             str(python), str(worker), str(root)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env,
        )

    def measurement(self, origin, side):
        levels, values = observed(self.read(origin, side), self.lut)
        return Reading(tuple(origin), levels, values)

    def load(self, row):
        super().load(row)
        if len(self.xyz) != row["k"] or not qualified(self.xyz):
            raise ValueError("scene violates its declared source-free acquisition zone")

    def close(self):
        if self.proc is None:
            return
        child = self.proc
        with suppress(BrokenPipeError):
            child.stdin.close()
        child.stdout.close()
        status = child.wait()
        if status and sys.exc_info()[0] is None:
            raise RuntimeError(f"certified renderer exited with status {status}")


def measurement_sha(reading):
    digest = sha256(memoryview(np.ascontiguousarray(reading.levels)))
    digest.update(np.asarray(reading.values, dtype="<f8").tobytes())
    return digest.hexdigest()


def record_directory(folder):
    """Resolve the reference locator's hashed run directory even after moving an experiment."""
    summary = folder / "summary.json"
    if summary.is_file():
        stored = json.loads(summary.read_text()).get("records")
        if stored is not None:
            tag = Path(stored).name
            if not re.fullmatch(r"[0-9a-f]{16}", tag) or not (folder / tag).is_dir():
                raise ValueError(f"invalid or missing reference record directory in {summary}")
            return folder / tag
    return folder


class Histories(Dataset):
    """Sample prefixes from legal random paths. Only a prefix is rendered per sample."""
    def __init__(self, rows, protocol, renderer, *, train):
        self.rows, self.protocol, self.renderer, self.train = rows, protocol, renderer, train
        self.budgets = tuple(protocol["budget_percents"])
        self.epoch = 0
        self.keys = np.arange(len(self))[:, None]

    def __len__(self):
        return len(self.rows) if self.train else len(self.rows) * len(self.budgets)

    def __getitem__(self, index):
        i = max(index, 0)
        j = i
        if not self.train:
            j, group = divmod(i, len(self.budgets))
        row = self.rows[j]
        self.renderer.load(row)
        slot = row["slot"]
        epoch = max(self.epoch, 1) if self.train else 0
        seed = self.protocol["seed"]
        if self.train:
            # Keep one prefix per scene/epoch. Each complete cycle visits every budget.
            cycle, position = divmod(epoch - 1, len(self.budgets))
            order = np.random.default_rng([seed, slot, cycle, 231]).permutation(self.budgets)
            budget = int(order[position])
        else:
            budget = self.budgets[group]
        rng = np.random.default_rng([seed, slot, epoch, budget, 177])
        path = random_path(slot, self.protocol, budget, seed_offset=1021 + epoch)
        # Draw early and late prefixes without making any claim about a joint Teacher label.
        n = int(rng.integers(1, len(path) + 1))
        readings = tuple(self.renderer.measurement(tuple(w["origin"]), w["side"]) for w in path[:n])
        coords = self.renderer.xyz.copy()
        return Example(readings, coordinate_target(coords), (slot, budget, n), index >= 0,
                       None if self.train else coords)


def check_step(recorded, step):
    if (any(type(v) is not int for v in recorded["origin"]) or recorded["origin"] != step["origin"]
            or type(recorded["side"]) is not int or recorded["side"] != step["side"]
            or type(recorded["used"]) is not int or recorded["used"] != step["used"]):
        raise ValueError("recorded acquisition path disagrees with the reference protocol")
    if ("measurement_sha256" in recorded
            and recorded["measurement_sha256"] != step.get("measurement_sha256")):
        raise ValueError("measured response or SOLID differs from the reference path")


@torch.no_grad()
def episode(renderer, model, row, protocol, device, percent, *, amp=False, policy=None,
            learn=False, replay=None, scores=False):
    """One episode with policy features from public observations and a frozen locator."""
    origin, side, cover = start_and_frontier(row["slot"], protocol, percent)
    if (learn and (policy is None or replay is not None)) or (replay is not None and policy is not None):
        raise ValueError("episode must use one action-selection method")
    path, samples = [], []
    memory = ObservationMemory(model, device, amp=amp)
    neighbors = source_neighborhoods(renderer.xyz, device) if learn or scores else None
    reference = random_path(row["slot"], protocol, percent) if policy is None and replay is None else replay
    while True:
        reading = renderer.measurement(origin, side)
        edge = memory.add(reading)
        cover.add(origin, side, edge)
        p = as_label_grid(memory.log_probability(zone=ZONE).exp(), model.grid)
        step = dict(origin=list(origin), side=side, used=cover.used)
        if scores or reference is not None and len(path) < len(reference) and "measurement_sha256" in reference[len(path)]:
            step["measurement_sha256"] = measurement_sha(reading)
        if reference is not None:
            if len(path) >= len(reference):
                raise ValueError("recorded acquisition ends before the full budget")
            check_step(reference[len(path)], step)
        if scores:
            step["scores"] = mass_scores(p, neighbors)
        path.append(step)
        if learn:
            value = quality(p, neighbors)
            if samples:
                samples[-1]["reward"] = value - prev
            prev = value
        if cover.used == cover.budget:
            if reference is not None and len(reference) != len(path):
                raise ValueError("recorded acquisition continues after budget exhaustion")
            if not torch.isfinite(p).all() or abs(float(p.double().sum())-1) > 3e-5:
                raise ValueError("non-finite or non-normalised global probability")
            return p, path, samples
        if policy is not None:
            candidates, side, features = action_features(cover, p, budget_conditioned=True)
            distribution, v = policy(features)
            action = distribution.sample() if learn else distribution.probs.argmax()
            index = int(action)
            if learn:
                samples.append(dict(features=features.cpu(), action=index, logp=distribution.log_prob(action), value=v))
            origin = tuple(map(int, candidates[index]))
        else:
            candidates, side, _, _ = cover.candidates()
            if len(path) >= len(reference):
                raise ValueError("recorded acquisition ends before the full budget")
            target = reference[len(path)]
            if target["side"] != side or not np.any(np.all(candidates == target["origin"], axis=1)):
                raise ValueError("recorded action is outside the current reference frontier")
            origin = tuple(map(int, target["origin"]))
