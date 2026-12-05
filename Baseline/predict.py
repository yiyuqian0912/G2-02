"""Incremental prediction from already measured windows."""
from contextlib import nullcontext

import torch

from Baseline.observation import LABEL_GRID, add_box, logmass, patch_grid


def amp_context(device, enabled):
    if enabled and device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()


class ObservationMemory:
    def __init__(self, model, device, *, amp=False):
        self.model, self.device, self.amp = model, device, amp
        self.boxes, self.encoded = [], []

    @torch.no_grad()
    def add(self, reading):
        patch = patch_grid(reading, self.model.patch_side, self.model.bin_side, self.device)
        with amp_context(self.device, self.amp):
            encoded = self.model.encode_window(patch)
        add_box(self.boxes, reading)
        self.encoded.append(encoded)
        # The same within-window FREE/FREE statistic used by the reference policy.
        return float(patch.channels[3].sum(dtype=torch.float64)) * self.model.bin_side**3 / reading.side**3

    @torch.no_grad()
    def log_probability(self, *, zone=None):
        if not self.encoded:
            raise ValueError("at least one observation is required")
        with amp_context(self.device, self.amp):
            logits = self.model.decode_memory([self.encoded])[0]
        return logmass(logits, self.model.grid, self.boxes, self.device, zone)


def as_label_grid(p, grid):
    """Only smoke profiles use a coarse network output with uniform subcell mass."""
    if grid == LABEL_GRID:
        return p
    scale = LABEL_GRID // grid
    out = p.reshape((grid,) * 3)
    for axis in range(3):
        out = out.repeat_interleave(scale, axis)
    return out.flatten() / scale**3
