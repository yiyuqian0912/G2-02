"""Global field metrics using the same HDR and near-source definitions as RIND3D."""
from collections import defaultdict

import numpy as np
import torch

from Baseline.data import rebin
from Baseline.observation import WORLD, available, bounds
from Baseline.predict import as_label_grid
from active import score
from metrics import RADII, hdr_threshold


@torch.no_grad()
def archive_scores(logp, example, grid):
    device = logp.device
    cells, masses = rebin(example.target, grid)
    c = torch.as_tensor(cells, device=device, dtype=torch.long)
    q = torch.as_tensor(masses, device=device, dtype=torch.float64)
    p = logp.exp()
    legal = available(grid, [bounds(example.windows[0])], device).double()
    uniform = legal / legal.sum()
    ce = -(logp[c].double() * q).sum()
    uce = -(uniform[c].log() * q).sum()
    if not torch.isfinite(ce) or not torch.isfinite(p).all() or abs(float(p.double().sum())-1) > 3e-5:
        raise ValueError("invalid mass or target support")
    q_hdr = q >= hdr_threshold(q)

    def dice(field):
        hdr = field >= hdr_threshold(field)
        return float(2 * (hdr[c] & q_hdr).sum() / (hdr.sum() + q_hdr.sum()))

    result = dict(ce=float(ce), uniform_ce=float(uce), ce_gain=float(uce-ce),
                  teacher_entropy=float(torch.special.entr(q).sum()), dice90=dice(p),
                  uniform_dice90=dice(uniform))
    result["kl"] = result["ce"] - result["teacher_entropy"]
    result["dice90_gain"] = result["dice90"] - result["uniform_dice90"]
    if example.sources is not None:
        for name, f in (("student", p), ("uniform", uniform)):
            for k, v in score(as_label_grid(f, grid), example.sources).items():
                result[f"{name}_{k}"] = v
        axis = torch.stack((c//grid**2, c//grid % grid, c % grid), dim=1)
        xyz = (axis + 0.5) * (WORLD / grid)
        d2 = (xyz[:, None] - torch.as_tensor(example.sources, device=device)).square().sum(-1)
        for radius in RADII:
            result[f"teacher_mass{radius}"] = float((q[:, None] * (d2 <= radius**2)).sum(0).mean())
            result[f"mass_gain{radius}"] = result[f"student_mass{radius}"] - result[f"uniform_mass{radius}"]
    return result


def summarize(records):
    if not records:
        raise ValueError("empty evaluation")
    names = list(records[0]["scores"])
    rows = np.array([[r["scores"][k] for k in names] for r in records])
    grouped = defaultdict(list)
    for r, values in zip(records, rows):
        grouped[r["key"][0]].append(values)

    def as_dict(values):
        out = dict(zip(names, map(float, values), strict=True))
        if "ce_gain" in out:
            denominator = out["uniform_ce"] - out["teacher_entropy"]
            out["information_recovery"] = out["ce_gain"] / denominator if denominator > 0 else None
        return out

    return dict(windows=len(records), scenes=len(grouped), by_window=as_dict(rows.mean(axis=0)),
                scene_balanced=as_dict(np.stack([np.mean(x, axis=0) for x in grouped.values()]).mean(axis=0)))
