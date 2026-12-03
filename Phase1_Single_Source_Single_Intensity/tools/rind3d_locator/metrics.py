"""Metrics on the global XYZ grid, with a window-aware uniform-volume baseline."""
import math
from pathlib import Path

import numpy as np
import torch

from student import NFINE, RES, full_logmass

CELL_SIDE = RES // NFINE
RADII = (32, 64, 128)


def cells_xyz(c):
    return torch.stack((c // NFINE**2, (c // NFINE) % NFINE, c % NFINE), dim=-1)


def uniform_probability(xyz, origin, side):
    """Uniform density outside the observed window, integrated over each label cell."""
    start = xyz * CELL_SIDE
    overlap = (torch.minimum(start + CELL_SIDE, origin + side[..., None]) - torch.maximum(start, origin)).clamp(0, CELL_SIDE)
    return (CELL_SIDE**3 - overlap.prod(-1)).double() / (RES**3 - side.double()**3)


def sparse_scores(ce, batch):
    b, q = batch["tb"], batch["q"]
    u = uniform_probability(cells_xyz(batch["cells"]), batch["origin"][b], batch["side"][b]).float()
    uce = torch.zeros_like(ce).index_add_(0, b, -q * u.log())
    entropy = torch.zeros_like(ce).index_add_(0, b, torch.special.entr(q))
    return torch.stack((ce, uce, entropy), 1)


def hdr_threshold(p):
    ordered = p.sort(descending=True).values
    # Include all boundary ties. Use the actual sum to allow finite-precision normalisation.
    cumulative = ordered.cumsum(0, dtype=torch.float64)
    return ordered[torch.searchsorted(cumulative, 0.90 * cumulative[-1])]


def local_ball(source, device):
    a = [torch.arange(max(0, math.ceil(float(x - 128) / CELL_SIDE - .5)),
                      min(NFINE - 1, math.floor(float(x + 128) / CELL_SIDE - .5)) + 1,
                      device=device) for x in source]
    xyz = torch.cartesian_prod(*a)
    delta = (xyz + .5) * CELL_SIDE - torch.as_tensor(source, device=device)
    return xyz, delta.square().sum(-1)


@torch.no_grad()
def spatial_scores(model, output, batch, sample, directory=None):
    origin = batch["origin"][sample:sample+1]
    side = batch["side"][sample:sample+1]
    lp = full_logmass(model, tuple(v[sample:sample+1] for v in output), origin, side).reshape(-1)
    p = lp.exp()
    select = batch["tb"] == sample
    c, q = batch["cells"][select], batch["q"][select]
    if not torch.isfinite(p).all() or abs(float(p.double().sum()) - 1) > 2e-5:
        raise ValueError("predicted 3D field failed mass normalisation")
    dense_ce = -(q * lp[c].double()).sum()
    p_hdr = p >= hdr_threshold(p)
    q_hdr = q >= hdr_threshold(q)
    overlap = (p_hdr[c] & q_hdr).sum()
    # All cells entirely outside W tie for the largest uniform mass. With L<=256
    # their total mass exceeds .90, so the tie-inclusive uniform HDR is exactly this set.
    start = cells_xyz(c) * CELL_SIDE
    outside = ((start + CELL_SIDE <= origin) | (start >= origin + side)).any(-1)
    n_touching = ((origin + side + CELL_SIDE - 1)//CELL_SIDE - origin//CELL_SIDE).prod()
    uniform_dice = 2 * (q_hdr & outside).sum() / (NFINE**3 - n_touching + q_hdr.sum())
    result = {"uniform_dice90": float(uniform_dice), "dice90": float(2 * overlap / (p_hdr.sum() + q_hdr.sum())),
              "student_mass_error": abs(float(p.double().sum()) - 1),
              "dense_ce": float(dense_ce)}
    result["dice90_gain"] = result["dice90"] - result["uniform_dice90"]
    source = batch["xyz"][sample].numpy() * RES
    xyz, d2 = local_ball(source, p.device)
    indices = (xyz[:, 0] * NFINE + xyz[:, 1]) * NFINE + xyz[:, 2]
    u = uniform_probability(xyz, origin[0], side[0])
    target_d2 = (((cells_xyz(c) + .5) * CELL_SIDE - torch.as_tensor(source, device=p.device))**2).sum(-1)
    for radius in RADII:
        ball = d2 <= radius**2
        result[f"student_mass_r{radius}"] = float(p[indices[ball]].double().sum())
        result[f"uniform_mass_r{radius}"] = float(u[ball].double().sum())
        result[f"teacher_mass_r{radius}"] = float(q[target_d2 <= radius**2].double().sum())
        result[f"mass_gain_r{radius}"] = result[f"student_mass_r{radius}"] - result[f"uniform_mass_r{radius}"]
    if directory is not None:
        folder = Path(directory)
        folder.mkdir(parents=True, exist_ok=True)
        slot, win, j = batch["keys"][sample]
        packed = next(bits[int((indices == sample).nonzero().item())].numpy()
                      for _, indices, bits in batch["groups"] if (indices == sample).any())
        np.savez_compressed(folder / f"{slot:06d}_{win:02d}_{j}.npz",
                            student_xyz=p.cpu().numpy().reshape((NFINE,)*3), teacher_cells=c.cpu().numpy(),
                            teacher_mass=q.cpu().numpy(), source_xyz_voxels=source,
                            origin_xyz=origin.cpu().numpy()[0], side=int(side.item()),
                            solid_bits_zyx=packed[0], response_bits_zyx=packed[1])
    return result
