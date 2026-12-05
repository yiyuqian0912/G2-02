"""Measure archive training memory with real windows, gradient accumulation and AdamW."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import torch

from Baseline.data import Archive, frozen_snapshot
from Baseline.runtime import config, model_from, runtime
from Baseline.train_loop import batch_losses


def measure(args):
    cfg = config(args.config, "PerceiverIO")
    settings = cfg["archive"]
    batch = settings["batch_size"] if args.batch_size is None else args.batch_size
    accumulation = settings["accumulate"] if args.accumulate is None else args.accumulate
    table, digest = frozen_snapshot(args.snapshot)
    data = Archive(args.root, table, "train")
    if min(batch, accumulation, args.updates) < 1 or not 0 <= args.index <= len(data) - batch:
        raise ValueError("invalid probe dimensions or training window index")
    rows = [data[i] for i in range(args.index, args.index + batch)]
    with runtime(args) as ctx:
        if ctx.world != 1:
            raise ValueError("this allocator probe measures one CUDA process")
        torch.manual_seed(cfg["seed"])
        model = model_from("PerceiverIO", cfg["model"], ctx.device).train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=settings["lr"],
                                      weight_decay=settings["weight_decay"])
        tokens = []

        def count_tokens(module, inputs):
            tokens.append(inputs[1].shape[1])

        handle = model.read.register_forward_pre_hook(count_tokens)
        for update in range(args.updates):
            phases = {}
            optimizer.zero_grad(set_to_none=True)
            before = model.latents.detach()[0, 0].clone()
            torch.cuda.synchronize(ctx.device)
            torch.cuda.reset_peak_memory_stats(ctx.device)
            start = perf_counter()

            def record(phase):
                torch.cuda.synchronize(ctx.device)
                allocated = torch.cuda.max_memory_allocated(ctx.device) / 2**20
                reserved = torch.cuda.max_memory_reserved(ctx.device) / 2**20
                previous = phases.get(phase, {})
                phases[phase] = dict(allocated_mib=max(allocated, previous.get("allocated_mib", 0)),
                                     reserved_mib=max(reserved, previous.get("reserved_mib", 0)))
                torch.cuda.reset_peak_memory_stats(ctx.device)

            # Repeat the same real microbatch to hold shapes fixed, including with live Adam moments.
            for microbatch in range(accumulation):
                loss = batch_losses(model, model, rows, ctx, amp=cfg["amp"], zone=None).mean()
                if update == 0 and microbatch == 0:
                    handle.remove()
                record("forward")
                (loss / accumulation).backward()
                record("backward")
            if any(parameter.grad is None for parameter in model.parameters()):
                raise RuntimeError("a trainable parameter has no gradient")
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            record("optimizer")
            delta = (model.latents.detach()[0, 0] - before).abs().max().item()
            if not torch.isfinite(loss.detach()) or grad <= 0 or not delta > 0:
                raise RuntimeError("invalid loss, gradient or AdamW update")
            optimizer_bytes = sum(v.numel() * v.element_size() for state in optimizer.state.values()
                                  for v in state.values() if torch.is_tensor(v) and v.is_cuda)
            print(json.dumps(dict(
                update=update + 1, snapshot=digest, training_keys=[r.key for r in rows],
                sides=[r.windows[0].side for r in rows], tokens=tokens, model=cfg["model"],
                parameters=sum(p.numel() for p in model.parameters()),
                gpu=torch.cuda.get_device_name(ctx.device), torch_version=str(torch.__version__),
                bf16=bool(cfg["amp"] and torch.cuda.is_bf16_supported()),
                batch_size=batch, accumulation=accumulation, queries=model.query_grid**3,
                logits=model.grid**3, seconds=perf_counter() - start, loss=float(loss.detach()),
                grad_norm=float(grad), latent_max_update=delta, optimizer_cuda_mib=optimizer_bytes/2**20,
                phases=phases)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--index", type=int, default=0, help="first index in the training fold")
    parser.add_argument("--batch-size", type=int, help="defaults to the config's per-device archive batch")
    parser.add_argument("--accumulate", type=int, help="defaults to the config's archive accumulation")
    parser.add_argument("--updates", type=int, default=2, help="two updates measure cold and live AdamW state")
    parser.add_argument("--threads", type=int, default=2)
    parser.set_defaults(device="cuda")
    measure(parser.parse_args())
