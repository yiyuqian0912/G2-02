#!/usr/bin/env python3
"""Export ONE real frozen multi-source example on the existing training server.

No training, no full dataset rerendering, no DDP. Resolve the recorded best16
model and its actual union dataset/index; export A--C and a small result archive.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time

PHASE1 = Path(__file__).resolve().parents[1]
ROOT = PHASE1.parent
PHASE2 = ROOT / "Phase2_Multi_Source"
BEST_SHA = "0553bf936fb1b061781689822a2edd43f94e3c3227c6062746b6ccf9d9c4fd0d"
SNAPSHOT_SHA = "ae65d458d707dda3dc58a92a190192f3918297c7a94230067a0fedebcbf0f7c3"


def resolve(value, base):
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (base / path).resolve()


def relocated(value):
    """Relocate a recorded training path when the installation root changed."""
    path = Path(value).expanduser()
    if path.is_file():
        return path
    for directory in ("Phase1_Single_Source_Single_Intensity", "Phase2_Multi_Source"):
        if directory in path.parts:
            return ROOT.joinpath(*path.parts[path.parts.index(directory):])
    return path


def choose_device(requested):
    if requested != "auto":
        return requested
    # Select before torch CUDA initialization; respect an inherited visible set.
    output = subprocess.check_output([
        "nvidia-smi", "--query-gpu=index,uuid,memory.free,utilization.gpu",
        "--format=csv,noheader,nounits"], text=True)
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    allowed = None if visible is None else {x.strip() for x in visible.split(",")}
    candidates = []
    for line in output.splitlines():
        index, uuid, memory, utilization = [x.strip() for x in line.split(",")]
        if allowed is not None and index not in allowed and uuid not in allowed:
            continue
        if not memory.isdigit() or int(memory) < 8192:
            continue
        candidates.append((int(memory), index, uuid, utilization))
    if not candidates:
        raise RuntimeError("No visible GPU with >=8 GiB free. Use --device cpu explicitly, or wait for memory; no automatic CPU fallback.")
    memory, index, uuid, utilization = max(candidates)
    os.environ["CUDA_VISIBLE_DEVICES"] = uuid
    print(f"GPU {index} selected | free={memory / 1024:.1f} GiB | utilization={utilization}% | one sample, one GPU", flush=True)
    return "cuda:0"


def checkpoint_path(best_root, explicit):
    from rind_assets_decomposition import sha256_file
    if explicit:
        path = explicit.expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Requested decomposition checkpoint missing: {path}")
        return path
    report = best_root / "evaluation/seed_0/validation_primary_metrics.json"
    entries = []
    if report.is_file():
        info = json.loads(report.read_text())["checkpoint"]
        for path_key, hash_key in (("snapshot_path", "snapshot_sha256"),
                                   ("source_checkpoint_path", "source_checkpoint_sha256")):
            if info.get(path_key):
                entries.append((relocated(info[path_key]), info.get(hash_key)))
    entries += [(best_root / "diagnostics/.checkpoint_snapshots" / BEST_SHA / "model.pt", SNAPSHOT_SHA),
                (best_root / "models/seed_0/best.pt", BEST_SHA)]
    for path, expected in entries:
        if not path.is_file():
            continue
        if expected and sha256_file(path) != expected:
            raise ValueError(f"Recorded checkpoint hash differs: {path}. Pass an intentionally chosen --decomposition-checkpoint explicitly.")
        return path
    raise FileNotFoundError("Frozen best16 checkpoint not found. Checked the recorded snapshot and models/seed_0/best.pt under " + str(best_root))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto", help="auto selects one GPU with most free memory; or cpu/cuda:0")
    parser.add_argument("--best16-root", type=Path, default=PHASE2 / "outputs/masks_implicit_v6_best16")
    parser.add_argument("--decomposition-checkpoint", type=Path)
    parser.add_argument("--locator-checkpoint", type=Path)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--index", type=Path)
    parser.add_argument("--scene", type=int, default=3017)
    parser.add_argument("--view", type=int, default=12)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--selection-note")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check", action="store_true", help="Only validate dependencies and print resolved paths")
    args = parser.parse_args()
    if args.scene < 0 or args.view < 0:
        parser.error("--scene and --view must be nonnegative")
    if args.output is None:
        args.output = PHASE2 / f"outputs/architecture_sample_scene{args.scene}_view{args.view}"
    if args.selection_note is None:
        if (args.scene, args.view, args.split) == (3017, 12, "validation"):
            args.selection_note = (
                "Outcome-inspected illustration replacing highly overlapping scene769/view26. "
                "Among installed first10k frozen best16 cases with K>=3, R=3, predicted3, all3 shapes correct "
                "and conservation accepted, choose scene3017/view12: K3, teacher pairwise IoU0.1847/0/0; "
                "all three masks have exact saved-source witnesses. Third layer covers3.60% of free pixels. "
                "No localization probabilities were used to select this replacement.")
        elif (args.scene, args.view, args.split) == (769, 26, "validation"):
            args.selection_note = "Original outcome-inspected K3/R3/count3/shape3/conservation-accepted frozen validation illustration; teacher masks are highly overlapping."
        else:
            parser.error("For another sample, pass --selection-note describing its actual selection")
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "runtime_cache/matplotlib"))
    os.environ.setdefault("NUMBA_CACHE_DIR", str(ROOT / "runtime_cache/numba"))
    for name in ("MPLCONFIGDIR", "NUMBA_CACHE_DIR"):
        Path(os.environ[name]).mkdir(parents=True, exist_ok=True)
    from rind_assets_decomposition import _modules, sha256_file
    _modules(PHASE1)
    import torch
    from dataset_update import open_dataset

    best_root = args.best16_root.expanduser().resolve()
    decomposition = checkpoint_path(best_root, args.decomposition_checkpoint)
    saved = torch.load(decomposition, map_location="cpu", weights_only=True)
    config = saved["config"]
    if config["model"].get("decomposition_architecture") != "sequential_count_shape_v6":
        raise ValueError("Selected checkpoint is not the actual sequential v6 decomposition model")
    if saved["epoch"] != 46 and not args.decomposition_checkpoint:
        raise ValueError("Recorded illustrated example uses frozen epoch46; specify another checkpoint explicitly if intended")
    data_root = resolve(args.data_root or config["data_root"], PHASE2)
    index = resolve(args.index, ROOT) if args.index else best_root / "mask_records.json"
    if not index.is_file() and not args.index and config.get("cache_source_root"):
        index = resolve(config["cache_source_root"], PHASE2) / "mask_records.json"
    if not index.is_file():
        raise FileNotFoundError(f"Frozen mask_records.json missing: {index}; pass --index explicitly")
    epoch = int(saved["epoch"])
    del saved
    gc.collect()
    try:
        dataset = open_dataset(data_root)  # Validate all union component manifests.
    except (FileNotFoundError, ValueError) as error:
        raise RuntimeError(
            f"Raw RIND data unavailable or inconsistent at {data_root}. This visualization export needs real geometry and visibility arrays, in addition to training caches. Pass --data-root to the installed release/union. Original error: {error}") from error
    scene = dataset.get_scene(args.scene)
    view = scene["local_views"][args.view]
    source_count = len(scene["drivers"])
    if source_count < 2:
        raise ValueError("The selected architecture illustration must be a real multisource scene")
    observation = dataset.get_region(args.scene, *map(int, view))
    size = int(view[2])
    if observation["response"].shape != (size, size):
        raise ValueError("Raw response is not available for the chosen example")
    # Validate the exact frozen row before doing candidate rendering/inference.
    manifest = json.loads(index.read_text())
    row = next((r for r in manifest["records"][args.split]
                if int(r["scene_id"]) == args.scene and int(r["view_id"]) == args.view), None)
    if row is None or int(row["layer_count"]) < 2:
        raise ValueError("Selected multilayer example is absent from the supplied frozen split")
    if list(map(int, row["window"])) != list(map(int, view)):
        raise ValueError("Actual window does not match the frozen supervision record")
    del manifest, dataset, observation
    gc.collect()

    locator = (args.locator_checkpoint.expanduser().resolve() if args.locator_checkpoint else
               PHASE1 / "outputs/experiments/phase1_100k_multiscale_h20_memmap/response/seed_0/best.pt")
    if not locator.is_file():
        raise FileNotFoundError(f"Actual Phase1 100k best checkpoint missing: {locator}; pass --locator-checkpoint explicitly. Historical smaller models are not substituted.")
    state = torch.load(locator, map_location="cpu", weights_only=True)
    if "model_config" not in state or "model" not in state:
        raise ValueError("Locator file is not a canonical Phase1 model checkpoint")
    locator_epoch = int(state["epoch"])
    del state
    gc.collect()
    evaluation_rows = best_root / ("evaluation/seed_0/" + ("validation_" if args.split == "validation" else "") + "primary_metrics_windows.jsonl.gz")
    plan = {"scene_id": args.scene, "view_id": args.view, "split": args.split, "physical_source_count_K": source_count,
            "decomposition_checkpoint": str(decomposition), "decomposition_epoch": epoch,
            "locator_checkpoint": str(locator), "locator_epoch": locator_epoch,
            "data_root": str(data_root), "frozen_index": str(index),
            "output": str(args.output.resolve()), "training": False, "rl": "skipped; existing single-source prototype kept separate"}
    print(json.dumps(plan, indent=2), flush=True)
    if args.check:
        print("Preflight passed. No outputs/model updates were produced.", flush=True)
        return
    device = choose_device(args.device)
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but this Python environment cannot access CUDA")
    physics = "cuda" if device.startswith("cuda") else "numba"
    from export_architecture_assets import main as export_main
    sys.argv = ["export_architecture_assets.py", "--scene", str(args.scene), "--view", str(args.view), "--split", args.split,
                "--decomposition-checkpoint", str(decomposition), "--locator-checkpoint", str(locator),
                "--data-root", str(data_root), "--index", str(index),
                "--evaluation-rows", str(evaluation_rows), "--device", device,
                "--physics-backend", physics, "--candidate-chunk", "256",
                "--skip-rl", "--output", str(args.output.resolve()), "--selection-note", args.selection_note]
    start = time.perf_counter()
    export_main()
    output = args.output.resolve()
    metadata = json.loads((output / "metadata.json").read_text())
    archive = PHASE2 / "outputs/architecture_sample.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(output, arcname=output.name)
    print(f"Result archive: {archive} ({archive.stat().st_size / 1024**2:.2f} MiB)", flush=True)
    print(f"Student status: {metadata['student_decomposition']['status']} | elapsed={time.perf_counter()-start:.1f}s", flush=True)
    if metadata["unavailable_outputs"]:
        print("Some stages were not accepted/generated; preserve status.json and do not present them as successful.", flush=True)


if __name__ == "__main__":
    main()
