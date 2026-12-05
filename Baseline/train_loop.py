"""Static archive pretraining and full-history coordinate fine-tuning."""
import argparse
from contextlib import nullcontext
import hashlib
import io
import json
from pathlib import Path
from time import perf_counter

import torch
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

from Baseline.data import Archive, frozen_snapshot, read_cohorts, rebin
from Baseline.observation import add_box, logmass, patch_grid
from Baseline.predict import amp_context
from Baseline.runtime import checkpoint, config, model_from, performance, runtime
from train import Batches, exclusive, save_json


def batches(ds, settings, ctx, training, seed):
    sampler = Batches(ds, settings["batch_size"], ctx.rank, ctx.world, training, seed)
    return DataLoader(ds, batch_sampler=sampler, collate_fn=list, num_workers=settings["workers"],
                      prefetch_factor=1 if settings["workers"] else None,
                      persistent_workers=settings["workers"] > 0)


def batch_losses(wrapped, model, rows, ctx, *, amp, zone):
    histories, boxes = [], []
    for row in rows:
        box = []
        for reading in row.windows:
            add_box(box, reading)
        histories.append([patch_grid(r, model.patch_side, model.bin_side, ctx.device) for r in row.windows])
        boxes.append(box)
    with amp_context(ctx.device, amp):
        logits = wrapped(histories)
    losses = []
    for raw, row, box in zip(logits, rows, boxes, strict=True):
        lp = logmass(raw, model.grid, box, ctx.device, zone)
        cells, mass = rebin(row.target, model.grid)
        c = torch.as_tensor(cells, dtype=torch.long, device=ctx.device)
        q = torch.as_tensor(mass, dtype=torch.float32, device=ctx.device)
        losses.append(-(lp[c] * q).sum())
    return torch.stack(losses)


def pass_epoch(model, wrapped, loader, ctx, *, amp, zone, accum, optimizer=None):
    training = optimizer is not None
    model.train(training)
    budgets = getattr(loader.dataset, "budgets", ())
    total = torch.zeros((len(budgets) or 1, 2), device=ctx.device, dtype=torch.float64)
    real = len(loader.dataset)
    global_batch = loader.batch_sampler.batch * ctx.world
    for i, rows in enumerate(loader):
        start = i // accum * accum
        end = (i+1) % accum == 0 or i+1 == len(loader)
        syncing = wrapped.no_sync() if training and not end and ctx.world > 1 else nullcontext()
        with syncing, torch.set_grad_enabled(training):
            loss = batch_losses(wrapped if training else model, model, rows, ctx, amp=amp, zone=zone)
            if not torch.isfinite(loss).all():
                raise ValueError("non-finite training objective or target excluded by the public support")
            valid = torch.tensor([r.valid for r in rows], device=ctx.device)
            subtotal = (loss * valid).sum()
            if training:
                n = min(real - start * global_batch, accum * global_batch)
                (subtotal * ctx.world / n).backward()
        if budgets:
            groups = torch.tensor([budgets.index(r.key[1]) for r in rows], device=ctx.device)
            total.index_add_(0, groups, torch.stack((loss.detach() * valid, valid), dim=1).double())
        else:
            total[0] += torch.stack((subtotal.detach(), valid.sum())).double()
        if training and end:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
    total = ctx.sum(total)
    sums, counts = total.T
    if int(counts.sum()) != real or not real:
        raise ValueError("invalid distributed epoch coverage")
    if budgets and not training and (counts != len(loader.dataset.rows)).any():
        raise ValueError("incomplete per-budget history validation")
    by_budget = {str(b): {"examples": int(n), "ce": float(s/n) if n else None}
                 for b, (s, n) in zip(budgets, total.tolist())}
    return float(sums.sum() / counts.sum()), by_budget


def add_devices(parser):
    parser.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    parser.add_argument("--threads", type=int, default=2)


def add_rendering(parser):
    parser.add_argument("--renderer", default="cuda", choices=("cuda", "rows"))
    parser.add_argument("--renderer-python", type=Path)
    parser.add_argument("--renderer-env", type=Path)


def arguments(architecture):
    parser = argparse.ArgumentParser(description=f"Train the RIND3D {architecture} baseline")
    parser.add_argument("stage", choices=("archive", "history"))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--scenes", type=Path, help="the shared dynamic scene cohort")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--initialize", type=Path, help="archive checkpoint for history fine-tuning")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--limit", type=int, default=0, help="smoke archive windows per split")
    add_devices(parser)
    add_rendering(parser)
    return parser.parse_args()


def train(architecture):
    args = arguments(architecture)
    cfg = config(args.config, architecture)
    settings = cfg[args.stage]
    epochs = args.epochs if args.epochs is not None else settings["epochs"]
    if (min(epochs, settings["batch_size"], settings["accumulate"], args.threads) < 1
            or settings["workers"] < 0 or args.limit < 0 or args.limit and args.stage != "archive"):
        raise ValueError("invalid training or smoke limits")
    if args.limit and cfg["profile"] != "smoke":
        raise ValueError("archive limiting is only available with a smoke config")
    if args.root.resolve() in (args.output.resolve(), *args.output.resolve().parents):
        raise ValueError("keep the experiment output outside the dataset")
    table, signature = frozen_snapshot(args.snapshot)
    seed = cfg["seed"]
    recipe = dict(architecture=architecture, model=cfg["model"], profile=cfg["profile"], stage=args.stage,
                  snapshot=signature, seed=seed, amp=cfg["amp"], limit=args.limit,
                  optimization={k: v for k, v in settings.items() if k not in ("epochs", "workers")})
    with runtime(args) as ctx, exclusive(args.output, ctx.rank):
        recipe.update(world_size=ctx.world, device=ctx.device.type)
        zone, renderer, initial = None, None, None
        try:
            if args.stage == "archive":
                if args.initialize is not None:
                    raise ValueError("archive pretraining starts fresh or resumes")
                tr, va = (Archive(args.root, table, split, args.limit, seed) for split in ("train", "val"))
            else:
                from Baseline.acquisition import Histories, Renderer, protocol_for

                if args.scenes is None or args.initialize is None or settings["workers"] != 0:
                    raise ValueError("history requires --scenes, --initialize and zero DataLoader workers")
                if args.renderer == "rows" and cfg["profile"] != "smoke":
                    raise ValueError("the non-certified CPU renderer is for smoke tests only")
                protocol = protocol_for(cfg)
                folds = read_cohorts(args.scenes, table, protocol, signature)
                initial = args.initialize.read_bytes()
                recipe.update(scenes=hashlib.sha256(args.scenes.read_bytes()).hexdigest(),
                              initialization=hashlib.sha256(initial).hexdigest(), protocol=protocol,
                              renderer=args.renderer, history_sampling="scene_budget_cycle_v2")
                zone = protocol["zone"]
                renderer = Renderer(args.root, args.renderer, ctx.device, args.renderer_python, args.renderer_env)
                tr = Histories(folds["train"], protocol, renderer, train=True)
                va = Histories(folds["val"], protocol, renderer, train=False)
            if not len(tr) or not len(va):
                raise ValueError("expected nonempty training and validation splits")
            fit(args, cfg, recipe, settings, ctx, tr, va, epochs, zone, initial)
        finally:
            if renderer is not None:
                renderer.close()


def fit(args, cfg, recipe, settings, ctx, tr, va, epochs, zone, initial):
    torch.manual_seed(cfg["seed"])
    model = model_from(recipe["architecture"], cfg["model"], ctx.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["lr"], weight_decay=settings["weight_decay"])
    begin, best = 0, float("inf")
    last = args.output / "latest.pt"
    if args.resume:
        state = torch.load(last, map_location="cpu", weights_only=True)
        if state["recipe"] != recipe:
            raise ValueError("checkpoint and training recipe differ")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        begin, best = int(state["epoch"]), float(state["best_val_ce"])
    elif last.exists():
        raise FileExistsError("use --resume or a new output directory")
    elif initial is not None:
        state = torch.load(io.BytesIO(initial), map_location="cpu", weights_only=True)
        if any(state["recipe"].get(k) != recipe[k] for k in ("architecture", "model", "snapshot")):
            raise ValueError("initial locator must use the same model and frozen archive")
        if state["recipe"]["stage"] != "archive":
            raise ValueError("--initialize must be an archive checkpoint")
        model.load_state_dict(state["model"])
    if ctx.world > 1 and any(p.is_complex() for p in model.parameters()):
        raise ValueError("DDP requires the pinned NeuralOperator real-storage factor parameters")
    wrapped = model if ctx.world == 1 else DistributedDataParallel(
        model, device_ids=[ctx.device.index] if ctx.device.type == "cuda" else None, broadcast_buffers=False)
    train_batches = batches(tr, settings, ctx, True, cfg["seed"])
    val_batches = batches(va, settings, ctx, False, cfg["seed"])
    if ctx.rank == 0:
        save_json(args.output / "recipe.json", recipe)
    for epoch in range(begin+1, epochs+1):
        t0 = perf_counter()
        if ctx.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(ctx.device)
        torch.manual_seed(cfg["seed"] + epoch*ctx.world + ctx.rank)
        train_batches.batch_sampler.epoch = epoch
        if zone is not None:
            tr.epoch = epoch
        train_ce, train_budgets = pass_epoch(model, wrapped, train_batches, ctx, amp=cfg["amp"], zone=zone,
                                             accum=settings["accumulate"], optimizer=optimizer)
        val_ce, val_budgets = pass_epoch(model, model, val_batches, ctx, amp=cfg["amp"], zone=zone, accum=1)
        if ctx.rank == 0:
            state = dict(recipe=recipe, model=model.state_dict(), optimizer=optimizer.state_dict(),
                         epoch=epoch, best_val_ce=min(best, val_ce))
            if val_ce < best:
                checkpoint(args.output / "best.pt", state)
            best = state["best_val_ce"]
            checkpoint(last, state)
            row = dict(epoch=epoch, train_ce=train_ce, val_ce=val_ce, train_examples=len(tr), val_examples=len(va),
                       parameters=sum(p.numel() for p in model.parameters()), **performance(t0, ctx.device))
            if val_budgets:
                row.update(train_by_budget=train_budgets, val_by_budget=val_budgets)
            save_json(args.output / "epochs" / f"{epoch:04d}.json", row)
            print(json.dumps(row), flush=True)
        ctx.barrier()
