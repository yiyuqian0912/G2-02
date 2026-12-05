"""Shared device, process and checkpoint initialization for the two baselines."""
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import timedelta
import hashlib
import importlib
import io
import json
import os
from pathlib import Path
from time import perf_counter

import torch
import torch.distributed as dist

from Baseline.observation import LABEL_GRID
from train import atomic

MODELS = ("PerceiverIO", "TFNO")


def config(path, architecture):
    cfg = json.loads(Path(path).read_text())
    grid = cfg["model"]["grid"]
    if (cfg["architecture"] != architecture or cfg["profile"] not in ("formal", "smoke")
            or type(grid) is not int or grid < 2 or LABEL_GRID % grid
            or cfg["profile"] == "formal" and grid != LABEL_GRID):
        raise ValueError("invalid architecture, profile or output grid")
    return cfg


def model_from(architecture, settings, device):
    if architecture not in MODELS:
        raise ValueError("unknown baseline")
    return importlib.import_module(f"Baseline.{architecture}.model").Model(**settings).to(device)


def load_predictor(path, architecture, device):
    data = Path(path).read_bytes()
    state = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    if state["recipe"]["architecture"] != architecture:
        raise ValueError("checkpoint architecture does not match the entry point")
    model = model_from(architecture, state["recipe"]["model"], device)
    model.load_state_dict(state["model"])
    return model.requires_grad_(False).eval(), state["recipe"], hashlib.sha256(data).hexdigest()


def checkpoint(path, state):
    atomic(path, lambda f: torch.save(state, f))


@dataclass(frozen=True)
class Runtime:
    device: torch.device
    rank: int
    world: int

    def barrier(self):
        if self.world > 1:
            dist.barrier()

    def sum(self, x):
        if self.world > 1:
            dist.all_reduce(x)
        return x


@contextmanager
def runtime(args):
    rank, local, world = (int(os.environ.get(k, v)) for k, v in
                          (("RANK", 0), ("LOCAL_RANK", 0), ("WORLD_SIZE", 1)))
    cuda = args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())
    if cuda and not torch.cuda.is_available():
        raise RuntimeError("requested CUDA device is unavailable")
    device = torch.device("cuda", local) if cuda else torch.device("cpu")
    if cuda:
        torch.cuda.set_device(device)
    torch.set_num_threads(args.threads)
    if world > 1:
        dist.init_process_group("nccl" if cuda else "gloo", timeout=timedelta(minutes=45))
    try:
        yield Runtime(device, rank, world)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def performance(start, device):
    import resource

    result = dict(wall_seconds=perf_counter() - start,
                  peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        result.update(wall_seconds=perf_counter() - start,
                      peak_cuda_mib=torch.cuda.max_memory_allocated(device) / 2**20,
                      peak_cuda_reserved_mib=torch.cuda.max_memory_reserved(device) / 2**20)
    return result
