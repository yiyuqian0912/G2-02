"""The predictor's observation boundary and world-aligned patch aggregation."""
from dataclasses import dataclass
from numbers import Integral

import numpy as np
import torch
from torch.nn import functional as F

from Baseline import repository  # registers the existing 3D utilities
from window_data import boundary

WORLD = 1024
LABEL_GRID = 128


@dataclass(frozen=True)
class Reading:
    origin: tuple[int, int, int]
    # Local ZYX integer IDs for measured scalar values; len(values) denotes SOLID.
    levels: np.ndarray
    values: np.ndarray

    @property
    def side(self):
        return self.levels.shape[0]

    def __post_init__(self):
        if (self.levels.ndim != 3 or self.levels.shape != (self.side,) * 3
                or self.levels.dtype != np.uint8 or not 0 < self.side <= WORLD):
            raise ValueError("expected a nonempty cubic byte observation")
        if (len(self.origin) != 3 or any(not isinstance(v, Integral) or v < 0
                                         or v + self.side > WORLD for v in self.origin)):
            raise ValueError("observation is outside the world")
        if (self.values.ndim != 1 or len(self.values) > 16 or not np.isfinite(self.values).all()
                or np.any(self.values < 0) or np.any(self.values > 4) or self.levels.max() > len(self.values)):
            raise ValueError("invalid measured scalar alphabet")

    @classmethod
    def measured(cls, origin, response, solid):
        """Construct from measured scalar data supplied by an inference caller."""
        if response.shape != solid.shape or solid.dtype != np.bool_:
            raise ValueError("expected matching response and boolean SOLID cubes")
        values, ids = np.unique(response[~solid].astype(np.float64), return_inverse=True)
        if len(values) > 16:
            raise ValueError("expected the RIND3D scalar amplitude alphabet (up to 16 levels)")
        levels = np.full(solid.shape, len(values), dtype=np.uint8)
        levels[~solid] = ids.reshape(-1)
        return cls(tuple(origin), levels, values)


@dataclass(frozen=True)
class Patch:
    origin: tuple[int, int, int]  # XYZ voxel origin aligned to the model's patch size
    channels: torch.Tensor       # [5, X, Y, Z], on the subcell lattice
    window_origin: tuple[int, int, int]
    window_side: int


@torch.no_grad()
def patch_grid(reading, patch_side, bin_side, device):
    """Use every measured voxel with exact placement and zero weight outside W.

    Chunk along z with a one-voxel halo for free/free interface detection.
    Channels are means over full subcell volume, including fractional coverage.
    """
    if not (0 < bin_side <= patch_side <= WORLD and patch_side % bin_side == 0
            and WORLD % patch_side == 0):
        raise ValueError("incompatible world patch and bin sizes")
    start = tuple(int(v) for v in reading.origin)
    end = tuple(v + reading.side for v in start)
    lo = tuple(v // patch_side * patch_side for v in start)
    hi = tuple((v + patch_side - 1) // patch_side * patch_side for v in end)
    shape = tuple((b - a) // bin_side for a, b in zip(lo, hi))
    out = torch.zeros((5, *shape), device=device)
    levels = torch.from_numpy(reading.levels).to(device)
    alphabet = torch.as_tensor(np.r_[reading.values, 0.], dtype=torch.float64, device=device)
    slab = max(bin_side, 16 // bin_side * bin_side)
    for z in range(lo[2], hi[2], slab):
        stop = min(z + slab, hi[2])
        a, b = max(z, start[2]), min(stop, end[2])
        if a >= b:
            continue
        halo_a, halo_b = max(a - 1, start[2]), min(b + 1, end[2])
        code = levels[halo_a - start[2]:halo_b - start[2]]
        solid = code == len(reading.values)
        response = alphabet[code.long()]
        take = slice(a - halo_a, b - halo_a)
        edge = boundary(response, solid)[take]
        response = response[take].float() / 4
        channels = torch.stack((response, response.square(), solid[take], edge, torch.ones_like(edge)))
        padding = (start[0]-lo[0], hi[0]-end[0], start[1]-lo[1], hi[1]-end[1], a-z, stop-b)
        bins = F.avg_pool3d(F.pad(channels[None], padding), bin_side)[0].permute(0, 3, 2, 1)
        out[..., (z-lo[2])//bin_side:(stop-lo[2])//bin_side] = bins
    return Patch(lo, out, start, reading.side)


def bounds(reading):
    return tuple(reading.origin), tuple(v + reading.side for v in reading.origin)


def add_box(boxes, reading):
    box = bounds(reading)
    if any(all(a < d and c < b for a, b, c, d in zip(*box, *old)) for old in boxes):
        raise ValueError("overlapping windows are outside the disjoint acquisition protocol")
    boxes.append(box)


def available(grid, boxes, device):
    """Legal volume fraction in each prediction cell, using only public boxes."""
    cell = WORLD // grid
    result = torch.full((grid,) * 3, cell**3, dtype=torch.int32, device=device)
    for lo, hi in boxes:
        view, overlap = [], []
        for a, b in zip(lo, hi):
            begin, stop = a // cell, (b + cell - 1) // cell
            view.append(slice(begin, stop))
            start = torch.arange(begin, stop, device=device, dtype=torch.int32) * cell
            overlap.append((start + cell).clamp_max(b) - start.clamp_min(a))
        result[tuple(view)] -= overlap[0][:, None, None] * overlap[1][None, :, None] * overlap[2][None, None, :]
    return result.flatten().float() / (cell**3)


def logmass(logits, grid, boxes, device, zone=None):
    if zone is not None:
        boxes = [((0, 0, 0), (zone,) * 3)]
    legal = available(grid, boxes, device)
    logits = logits.reshape(-1).float()
    weighted = logits + legal.log()
    # A single low-precision sum of 128^3 similarly sized terms can drift.
    # Keep the logits and exponentials in FP32, accumulate the normalizer in FP64.
    shifted = weighted - weighted.detach().amax()
    return shifted - shifted.exp().sum(dtype=torch.float64).log().float()


def centres(grid, *, device=None):
    axis = (torch.arange(grid, device=device, dtype=torch.float32) + 0.5) / grid
    return torch.stack(torch.meshgrid(axis, axis, axis, indexing="ij"), dim=-1)
