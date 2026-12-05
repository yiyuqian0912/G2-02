"""Measure one real archive example, including model gradients and peak process memory."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import torch

from Baseline.data import Archive, frozen_snapshot, rebin
from Baseline.observation import bounds, logmass, patch_grid
from Baseline.predict import amp_context
from Baseline.runtime import MODELS, config, model_from, performance, runtime
from Baseline.train_loop import add_devices


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--architecture", choices=MODELS, required=True)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--snapshot", type=Path, required=True)
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--forward-only", action="store_true")
    add_devices(p)
    args = p.parse_args()
    cfg = config(args.config, args.architecture)
    table, signature = frozen_snapshot(args.snapshot)
    ds = Archive(args.root, table, "val")
    if not 0 <= args.index < len(ds):
        p.error("index outside the validation fold")
    example = ds[args.index]
    with runtime(args) as ctx:
        if ctx.world != 1:
            raise ValueError("benchmark one device per probe")
        torch.manual_seed(cfg["seed"])
        t0 = perf_counter()
        model = model_from(args.architecture, cfg["model"], ctx.device)
        model.train(not args.forward_only)
        if ctx.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(ctx.device)
        reading = example.windows[0]
        patch = patch_grid(reading, model.patch_side, model.bin_side, ctx.device)
        with amp_context(ctx.device, cfg["amp"]), torch.set_grad_enabled(not args.forward_only):
            logits = model([[patch]])[0]
            lp = logmass(logits, model.grid, [bounds(reading)], ctx.device)
            cells, q = rebin(example.target, model.grid)
            c = torch.as_tensor(cells, device=ctx.device, dtype=torch.long)
            q = torch.as_tensor(q, device=ctx.device, dtype=torch.float32)
            loss = -(lp[c]*q).sum()
        grad = None
        if not args.forward_only:
            loss.backward()
            grad = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True))
            if grad <= 0 or any(p.grad is None for p in model.parameters()):
                raise ValueError("gradient did not reach every trainable parameter")
        mass = float(lp.detach().exp().double().sum())
        if not torch.isfinite(loss) or abs(mass-1) > 3e-5:
            raise ValueError(f"invalid loss or mass (CE={float(loss.detach())}, mass={mass})")
        result = dict(architecture=args.architecture, profile=cfg["profile"], device=str(ctx.device),
                      snapshot=signature, key=example.key, side=reading.side, grid=model.grid,
                      parameters=sum(p.numel() for p in model.parameters()), grad_norm=grad,
                      cross_entropy=float(loss.detach()), mass=mass, **performance(t0, ctx.device))
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
