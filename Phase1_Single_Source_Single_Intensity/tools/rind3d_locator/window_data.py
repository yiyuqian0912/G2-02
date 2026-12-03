"""Window-level supervision shared by both arms of the 3D locator ablation."""
import numpy as np
import torch
from torch.nn.functional import avg_pool3d

from locator_data import Dataset, normalized, task_key, zstandard
from fields import strengths
from v3_windows import STRENGTH_SEED


def fuse_targets(parts):
    """Normalised pointwise maximum of already-normalised sparse cell masses."""
    if len(parts) == 1:
        return parts[0]
    cells, inverse = np.unique(np.concatenate([c for c, _ in parts]), return_inverse=True)
    mass = np.zeros(len(cells), dtype=np.float64)
    np.maximum.at(mass, inverse, np.concatenate([q for _, q in parts]))
    return normalized(cells, mass)


class Windows(Dataset):
    def sample_keys(self):
        return np.nonzero(self.scenes["masks"])

    def __getitem__(self, idx):
        i, w = self.keys[max(0, idx)]
        row = self.scenes[i]
        slot, k = int(row["slot"]), int(row["k"])
        windows, index, blob, xyz, spans, cells, volumes = self.load_scene(i)
        rec = windows[w]
        side = int(rec["L"])
        flags = int(row["masks"][w])
        if side != row["sides"][w] or flags != int(rec["mask"]):
            raise ValueError(f"partial window target at {slot}/{w}")
        active = [j for j in range(k) if flags & (1 << j)]
        targets = []
        for j in active:
            a, b = spans[task_key(slot, w, j)]
            targets.append(normalized(cells[a:b], volumes[a:b]))
        if self.codec is None:
            self.codec = zstandard.ZstdDecompressor()
        packed = []
        for j in range(-1, k):
            offset, size = index[w, j]
            bits = self.codec.decompress(blob[offset:offset+size])
            if len(bits) != side**3//8:
                raise ValueError("invalid crop length")
            packed.append(np.frombuffer(bits, np.uint8))
        return dict(key=(slot, int(w)), origin=[int(rec[d]) for d in "xyz"], side=side,
                    bits=torch.from_numpy(np.stack(packed)), amplitudes=strengths(STRENGTH_SEED, slot, k),
                    labeled=active, parts=targets, target=fuse_targets(targets),
                    xyz=xyz[active] * 1024 if self.evaluate else None, valid=idx >= 0)


def collate_windows(rows):
    return rows


def unpack(packed, side, shift):
    return (((packed[:, None] >> shift) & 1).reshape((side,)*3)).bool()


def acquire(row, device, with_layer_targets=False):
    """Simulate the measured scalar response. Truth masks leave this function only as training targets."""
    side = row["side"]
    bits = row["bits"].to(device, non_blocking=True)
    shift = torch.arange(7, -1, -1, device=device, dtype=torch.uint8)
    solid = unpack(bits[0], side, shift)
    response = torch.zeros_like(solid, dtype=torch.float64)
    target_features = []
    for j, amplitude in enumerate(row["amplitudes"]):
        mask = unpack(bits[1+j], side, shift) & ~solid
        response.add_(mask, alpha=float(amplitude))
        if with_layer_targets and j in row["labeled"]:
            target_features.append(binary_input(mask, solid))
    return response, solid, target_features


def boundary(y, solid):
    edge = torch.zeros_like(solid)
    for axis in range(3):
        low = [slice(None)]*3
        high = low.copy()
        low[axis], high[axis] = slice(None, -1), slice(1, None)
        l, h = tuple(low), tuple(high)
        diff = (y[l] != y[h]) if y.dtype == torch.bool else ((y[l]-y[h]).abs() > 1e-9)
        change = ~solid[l] & ~solid[h] & diff
        edge[l] |= change
        edge[h] |= change
    return edge


def pooled(cube):
    side = cube.shape[-1]
    return avg_pool3d(cube[None,None].float(), side//32)[0,0].transpose(0,2)


def binary_input(mask, solid):
    masks = (mask & ~solid, ~mask & ~solid, solid, boundary(mask,solid))
    return torch.stack([(pooled(m)*255 + 0.5).floor() for m in masks])


def mixed_input(response, solid):
    # Student.forward divides features by 255. Keep floating point to preserve weak responses.
    # K<=4 and each strength <1, so these fixed scales are independent of hidden scene labels.
    return torch.stack([pooled(response)/4, pooled(response.square())/16,
                        pooled(solid), pooled(boundary(response, solid))]) * 255
