#!/usr/bin/env python3
"""Export traceable experimental images, never draw or invent model outputs.

One entry point; repository model/physics implementations remain authoritative.
Missing checkpoint-dependent panels are explicitly recorded, never substituted
with teacher masks or with predictions from an unrelated model generation.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont
PROJECT = Path(__file__).resolve().parents[1]
os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/rind-assets-numba")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/rind-assets-mpl")
from matplotlib import colormaps
from rind_assets_decomposition import _modules, infer_decomposition, recompute_teacher, sha256_file
from rind_assets_localization import generate_layer_teachers, load_locator, predict_layers


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def digest_array(array):
    a = np.ascontiguousarray(array)
    return hashlib.sha256(str(a.dtype).encode() + str(a.shape).encode() + a.tobytes()).hexdigest()


def scalar_png(path, values, *, vmax, invalid=None, cmap="viridis", log=False):
    """Color only; nearest integer pixel replication, no numerical resampling."""
    a = np.asarray(values)
    invalid = ~np.isfinite(a) if invalid is None else np.asarray(invalid, bool) | ~np.isfinite(a)
    if vmax <= 0 or np.any(a[~invalid] < 0):
        raise ValueError("Expected nonnegative map with a positive plotting maximum")
    scaled = np.clip(np.where(invalid, 0, a).astype(float) / vmax, 0, 1)
    if log:
        scaled = np.log1p(999 * scaled) / np.log(1000)
    rgba = np.round(colormaps[cmap](scaled) * 255).astype(np.uint8)
    rgba[invalid] = [185, 199, 212, 255]
    factor = max(1, math.ceil(1200 / min(a.shape)))
    image = Image.fromarray(rgba).resize((a.shape[1] * factor, a.shape[0] * factor), Image.Resampling.NEAREST)
    image.save(path, dpi=(600, 600))


def mask_png(path, mask, obstacle):
    mask = np.asarray(mask)
    if mask.dtype != np.dtype(bool):
        raise ValueError("Do not silently threshold a nonbinary scientific mask")
    rgb = np.repeat((mask.astype(np.uint8) * 255)[..., None], 3, axis=-1)
    rgb[np.asarray(obstacle, bool)] = [185, 199, 212]
    factor = max(1, math.ceil(1200 / min(mask.shape)))
    Image.fromarray(rgb).resize((mask.shape[1] * factor, mask.shape[0] * factor), Image.Resampling.NEAREST).save(path, dpi=(600, 600))


def save_scalar(out, name, values, vmax, obstacle=None, cmap="magma"):
    np.save(out / (name + ".npy"), values)
    scalar_png(out / (name + ".png"), values, vmax=vmax, invalid=obstacle, cmap=cmap)


def save_mask(out, name, mask, obstacle):
    np.save(out / (name + ".npy"), mask)
    mask_png(out / (name + ".png"), mask, obstacle)


def raster(values, physics, fill=0):
    shape = (len(physics["y_axis"]), len(physics["x_axis"]))
    result = np.full(shape, fill, dtype=np.asarray(values).dtype)
    result.flat[physics["grid_index"]] = values
    return result


def archived_row(path, scene_id, view_id):
    if not path.is_file():
        return None
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as stream:
        for line in stream:
            row = json.loads(line)
            if row.get("scene_id") == scene_id and row.get("view_id") == view_id:
                return row
    return None


def source_context(out, dataset, scene_id, window):
    """Exact geometry and truth markers exported separately as editable vectors."""
    scene = dataset.get_scene(scene_id)
    world = int(dataset.manifest["global_size"])
    types, params = scene["obstacle_types"], scene["obstacle_params"]
    sources = np.column_stack((scene["drivers"], scene["driver_strengths"]))
    np.save(out / "source_parameters_evaluation_only.npy", sources)
    np.savez(out / "scene_geometry.npz", obstacle_types=types, obstacle_params=params,
             obstacle_group_ids=scene["obstacle_group_ids"])
    geometry = {"scene_id": scene_id, "world_size": world, "window": window.tolist(),
                "obstacle_types": types.tolist(), "obstacle_params": params.tolist(),
                "obstacle_group_ids": scene["obstacle_group_ids"].tolist(),
                "sources_evaluation_only": sources.tolist(), "coordinate_direction": "x right, y down",
                "parameter_layout": {"0": "cx,cy,half_width,half_height,theta_radians",
                                     "1": "cx,cy,radius_x,radius_y,theta_radians",
                                     "2": "x1,y1,x2,y2,x3,y3", "3": "vertex_count,x1,y1,..."}}
    write_json(out / "scene_geometry.json", geometry)
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {world} {world}">', '<g id="obstacles" fill="#B9C7D4">']
    for kind, row in zip(types, params):
        kind = int(kind)
        if kind in (0, 1):
            cx, cy, a, b, angle = map(float, row[:5])
            if kind == 1:
                svg.append(f'<ellipse cx="{cx}" cy="{cy}" rx="{a}" ry="{b}" transform="rotate({math.degrees(angle)} {cx} {cy})"/>')
                continue
            vertices = np.array([[-a, -b], [a, -b], [a, b], [-a, b]])
            rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
            vertices = vertices @ rotation.T + [cx, cy]
        elif kind == 2:
            vertices = row[:6].reshape(3, 2)
        elif kind == 3:
            vertices = row[1:1 + 2 * int(row[0])].reshape(-1, 2)
        else:
            raise ValueError(f"Unsupported actual obstacle {kind}")
        points = " ".join(f"{x},{y}" for x, y in vertices)
        svg.append(f'<polygon points="{points}"/>')
    x, y, size = map(int, window)
    svg += ['</g>', f'<rect id="initial-window" x="{x}" y="{y}" width="{size}" height="{size}" fill="none" stroke="#00B9CC" stroke-width="2"/>',
            '<g id="true-sources-evaluation-only" stroke="#54D768" stroke-width="2">']
    for x, y, _ in sources:
        svg.append(f'<path d="M{x-6},{y}h12 M{x},{y-6}v12"/>')
    svg += ['</g>', '</svg>']
    (out / "scene_context.svg").write_text("\n".join(svg) + "\n")
    field = dataset.get_region(scene_id, 0, 0, world)
    save_scalar(out, "scene_total_response", field["response"], float(field["response"].max()), field["obstacle"])
    np.save(out / "scene_obstacle_mask.npy", field["obstacle"])
    return scene, sources


def contact_sheet(out):
    files = sorted(p for p in out.rglob("*.png") if p.name != "contact_sheet.png")
    font_path = "/System/Library/Fonts/Supplemental/Arial.ttf"
    try:
        font = ImageFont.truetype(font_path, 15)
    except OSError:
        font = ImageFont.load_default()
    columns, cell, label = 6, 280, 58
    sheet = Image.new("RGB", (columns * cell, math.ceil(len(files) / columns) * (cell + label)), "white")
    draw = ImageDraw.Draw(sheet)
    for i, path in enumerate(files):
        x, y = (i % columns) * cell, (i // columns) * (cell + label)
        with Image.open(path) as image:
            thumb = image.convert("RGB").resize((cell - 12, cell - 12), Image.Resampling.NEAREST)
        sheet.paste(thumb, (x + 6, y + 6))
        stem = path.stem
        # Identifiers belong in this QA contact sheet only, never panel images.
        for j in range(0, min(len(stem), 88), 30):
            draw.text((x + 6, y + cell + 17 * (j // 30)), stem[j:j + 30], font=font, fill="#17212B")
    sheet.save(out / "contact_sheet.png", dpi=(150, 150))


def verify_export(out, metadata):
    """Independent array/plot/support checks; no new evaluation definition."""
    from rind_phase1.teacher import teacher_probabilities
    a = out / "A_decomposition_teacher"
    b = out / "B_localization_teacher"
    c = out / "C_student"
    original = np.load(a / "A1_mixed_response.npy")
    obstacles = np.load(out / "local_obstacle_mask.npy")
    masks = np.stack([np.load(p) for p in sorted(a.glob("A2_teacher_mask_*.npy"))])
    strengths = np.load(a / "A2_teacher_strengths.npy")
    if masks.dtype != np.dtype(bool) or masks.shape[1:] != original.shape or masks[:, obstacles].any():
        raise AssertionError("Teacher masks changed, lost alignment, or include invalid pixels")
    error = float(abs(np.sum(masks * strengths[:, None, None], axis=0) - original).max())
    if error > 1e-9:
        raise AssertionError("Teacher reconstruction mismatch")
    if sha256_file(a / "A1_mixed_response.png") != sha256_file(c / "C1_student_input.png"):
        raise AssertionError("Student input PNG differs from original")
    query = np.load(out / "candidate_query_mask.npy")
    grid_index = np.load(out / "grid_index.npy")
    checks = []
    with np.load(b / "physical_teacher_cache.npz") as physics:
        for i, q in enumerate(physics["probability"], 1):
            canonical = teacher_probabilities(physics["physical_cost"][i - 1], physics["valid"],
                                               temperature=metadata["physical_teacher"]["temperature"])
            saved = np.load(b / f"B2_teacher_probability_{i:02d}.npy")
            if not np.array_equal(saved.ravel()[grid_index], q) or saved[~query].any():
                raise AssertionError("Export changed teacher values or assigned unqueried mass")
            difference = float(abs(canonical - q).max())
            if difference > 1e-12 or not np.isclose(saved.sum(), 1, rtol=0, atol=1e-12):
                raise AssertionError("Physical Gibbs target or normalization mismatch")
            checks.append({"layer": i, "sum": float(saved.sum()), "gibbs_max_abs_error": difference})
    png_count = 0
    for path in out.rglob("*.png"):
        if path.name == "contact_sheet.png":
            continue
        with Image.open(path) as image:
            if min(image.size) < 1200 or image.width != image.height:
                raise AssertionError(f"Panel resolution/aspect ratio: {path}")
        png_count += 1
    unavailable = metadata["student_decomposition"]["status"] == "unavailable"
    if unavailable and (list(c.glob("C2*.png")) or list(c.glob("C3*.png")) or list(c.glob("C4*.png"))):
        raise AssertionError("Student images exist without an actual student checkpoint")
    return {"status": "passed", "teacher_reconstruction_max_abs_error": error,
            "teacher_gibbs_checks": checks, "student_input_png_identical": True,
            "binary_masks_obstacle_excluded": True, "full_world_grid_zero_fill_checked": True,
            "scientific_pngs_at_least_1200px_square": png_count,
            "missing_student_panels_not_fabricated": unavailable,
            "rl_raw_minimum_reproduction_max_abs_error": metadata["active_observation"].get("raw_minimum_reproduction_max_abs_error")}


def export(args):
    started = time.perf_counter()
    np.random.seed(args.seed)
    _modules(PROJECT)
    from dataset_update import open_dataset
    from layered_residual import combine_layer_probabilities
    from rind_assets_rl import export_rl

    out = args.output.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    dirs = {letter: out / name for letter, name in {
        "A": "A_decomposition_teacher", "B": "B_localization_teacher", "C": "C_student", "D": "D_active_observation"}.items()}
    for directory in dirs.values():
        directory.mkdir(exist_ok=True)
    # Prevent stale student images being presented as this run's output.
    existing = list(dirs["C"].glob("C[234]*"))
    if existing:
        raise FileExistsError("Output already has student panels; choose a fresh --output to preserve prior experimental outputs")
    if args.skip_rl and any(dirs["D"].iterdir()):
        raise FileExistsError("Output has existing RL assets; use a fresh --output when skipping RL to avoid stale panels")

    dataset = open_dataset(args.data_root)
    scene_id, view_id = args.scene, args.view
    if not args.index.is_file():
        raise FileNotFoundError("Frozen evaluation index required: pass --index /path/to/mask_records.json")
    index = json.loads(args.index.read_text())
    recorded = next((r for r in index["records"].get(args.split, [])
                     if int(r["scene_id"]) == scene_id and int(r["view_id"]) == view_id), None)
    if recorded is None:
        raise ValueError("Sample is not in the requested frozen split index")
    scene = dataset.get_scene(scene_id)
    window = np.asarray(scene["local_views"][view_id], dtype=np.int64)
    x, y, size = map(int, window)
    original = dataset.get_region(scene_id, x, y, size)
    response = np.asarray(original["response"], dtype=np.float64)
    obstacle = np.asarray(original["obstacle"], dtype=bool)
    teacher = recompute_teacher(response, obstacle, window, scene)
    if teacher["status"] != "complete":
        raise RuntimeError(f"Actual teacher did not complete this window: {teacher}")
    masks, strengths = teacher["masks"], teacher["intensities"]
    if recorded["layer_count"] != len(masks) or not np.allclose(recorded["intensities"], strengths, atol=1e-12, rtol=0):
        raise ValueError("Recomputed teacher differs from frozen supervision record")
    reconstructed = np.sum(masks * strengths[:, None, None], axis=0)
    response_max = float(response.max())
    save_scalar(dirs["A"], "A1_mixed_response", response, response_max, obstacle)
    np.save(out / "local_obstacle_mask.npy", obstacle)
    np.save(dirs["A"] / "A2_teacher_strengths.npy", strengths)
    save_scalar(dirs["A"], "A2_teacher_reconstruction", reconstructed, response_max, obstacle)
    for i, mask in enumerate(masks, 1):
        save_mask(dirs["A"], f"A2_teacher_mask_{i:02d}", mask, obstacle)
    # One authoritative input image, copied byte-for-byte for panel C1.
    for suffix in ("npy", "png"):
        shutil.copyfile(dirs["A"] / f"A1_mixed_response.{suffix}", dirs["C"] / f"C1_student_input.{suffix}")
    save_mask(dirs["B"], "B1_single_layer_input", masks[0], obstacle)
    scene, sources = source_context(out, dataset, scene_id, window)

    # Ground truth is read only AFTER constructing the teacher's layer answers.
    true_masks = np.asarray(dataset.get_channels(scene_id, view_id)) > 0
    witness = []
    for mask in masks:
        ious = [np.logical_and(mask, m).sum() / max(1, np.logical_or(mask, m).sum()) for m in true_masks]
        exact = [int(i) for i, m in enumerate(true_masks) if np.array_equal(mask, m)]
        witness.append({"exact_generating_source_witness_indices": exact, "best_true_mask_iou": float(max(ious)),
                        "physically_realizable_by_saved_source": bool(exact)})

    physics_config = dict(spacing=args.spacing, temperature=.05, alpha=1., beta=0.,
                          boundary_lambda=2., boundary_sigma=1., shadow_screening=True, backend=args.physics_backend)
    if args.physics_backend == "cuda":
        physics_config["gpu_device"] = args.device
    physics_sources = [PROJECT / "scripts/rind_assets_localization.py",
                       PROJECT / "src/rind_phase1/physics.py", PROJECT / "src/rind_phase1/teacher.py",
                       PROJECT / "src/rind_phase1/search.py",
                       PROJECT.parent / "Phase2_Multi_Source/src/rind_phase2/data.py",
                       PROJECT.parent / "Phase2_Multi_Source/src/rind_phase2/physics.py",
                       PROJECT.parent / "Phase2_Multi_Source/research/layered_residual/layered_residual.py"]
    physics_sources += list((PROJECT.parent / "Phase2_Multi_Source/vendor/rind-dataset/rind_dataset").glob("*.py"))
    contract = {"scene": scene_id, "view": view_id, "config": physics_config,
                "manifest_sha256": sha256_file(dataset.root / "manifest.json"),
                "response_sha256": digest_array(response), "masks_sha256": digest_array(masks),
                "obstacle_sha256": digest_array(obstacle),
                "scene_obstacle_types_sha256": digest_array(scene["obstacle_types"]),
                "scene_obstacle_params_sha256": digest_array(scene["obstacle_params"]),
                "physics_code_sha256": {str(p.relative_to(PROJECT.parent)): sha256_file(p) for p in physics_sources}}
    cache = dirs["B"] / "physical_teacher_cache.npz"
    cache_metadata = dirs["B"] / "physical_teacher_cache.json"
    if cache.is_file() and cache_metadata.is_file():
        saved = json.loads(cache_metadata.read_text())
        if saved["contract"] != contract:
            raise ValueError("Existing physics cache belongs to different inputs or code; preserve it and choose a fresh --output")
        with np.load(cache, allow_pickle=False) as data:
            physics = {k: data[k] for k in data.files}
        physics["metadata"] = saved["metadata"]
        physics["metadata"]["reused_export_cache"] = True
    else:
        print("Rendering one shared candidate visibility pass for all actual teacher masks...", flush=True)
        physics = generate_layer_teachers(dataset, scene_id, view_id, masks, response, obstacle, **physics_config)
        np.savez_compressed(cache, **{k: v for k, v in physics.items() if k != "metadata"})
        write_json(cache_metadata, {"contract": contract, "metadata": physics["metadata"]})
    for name in ("candidate_xy", "grid_index", "x_axis", "y_axis"):
        np.save(out / f"{name}.npy", physics[name])
    np.save(dirs["B"] / "B2_valid_candidate_support.npy", raster(physics["valid"], physics))
    np.save(out / "candidate_query_mask.npy", raster(np.ones_like(physics["valid"]), physics))
    probabilities = []
    for i, probability in enumerate(physics["probability"], 1):
        values = raster(probability, physics)
        np.save(dirs["B"] / f"B2_teacher_probability_{i:02d}.npy", values)
        probabilities.append((dirs["B"] / f"B2_teacher_probability_{i:02d}", values))
        np.save(dirs["B"] / f"B2_physical_cost_{i:02d}.npy", raster(physics["physical_cost"][i - 1], physics, fill=np.nan))

    missing = []
    student_metadata = {"status": "unavailable", "reason": "Actual current Phase2 sequential student checkpoint is not installed locally; archived metrics do not contain masks."}
    locator_metadata = {"status": "unavailable", "reason": "Latest Phase1 100k localization checkpoint is not installed locally; historical weights are not silently substituted."}
    if args.decomposition_checkpoint is not None:
        student = infer_decomposition(args.decomposition_checkpoint, response, obstacle, window,
                                      teacher_masks=masks, device=args.device, seed=args.seed)
        arrays, student_metadata = student["arrays"], student["metadata"]
        for i, mask in enumerate(arrays["masks"], 1):
            save_mask(dirs["C"], f"C2_student_mask_{i:02d}", mask, obstacle)
        np.save(dirs["C"] / "C2_student_strengths.npy", arrays["strengths"])
        np.savez(dirs["C"] / "C2_native_inference.npz", **arrays)
        save_scalar(dirs["C"], "C2_student_reconstruction", arrays["reconstruction"], response_max, obstacle)
        if not student_metadata["constraint_accepted"]:
            missing.append({"panels": ["C3", "C4"], "reason": "Actual student decomposition was rejected by its conservation gate; no successful localization chain asserted."})
        elif args.locator_checkpoint is not None:
            model, _, locator_metadata = load_locator(args.locator_checkpoint, args.device)
            geometry = None
            if model.use_scene_geometry:
                if hasattr(dataset, "get_obstacle_tokens"):
                    geometry = {k: v[None] for k, v in dataset.get_obstacle_tokens(scene_id).items()}
                else:
                    # Union/component readers expose the same exact primitive
                    # geometry, without the Phase2Dataset convenience wrapper.
                    geometry = {"geometry_types": np.asarray(scene["obstacle_types"], np.int64)[None],
                                "geometry_params": np.asarray(scene["obstacle_params"], np.float32)[None],
                                "geometry_mask": np.ones((1, len(scene["obstacle_types"])), bool)}
            predictions = predict_layers(model, arrays["masks"], obstacle, window, physics["candidate_xy"],
                                         valid=physics["valid"], scene_geometry=geometry, chunk=args.candidate_chunk)
            locator_metadata.update(predictions["metadata"])
            locator_metadata["map_coordinates"] = predictions["map_coordinate"].tolist()
            locator_metadata["map_distance_to_nearest_true_source_evaluation_only"] = np.linalg.norm(
                predictions["map_coordinate"][:, None] - sources[None, :, :2], axis=-1).min(axis=1).tolist()
            existing_metrics = PROJECT.parent / "Phase2_Multi_Source/research/layered_residual/evaluate_metrics.py"
            spec = importlib.util.spec_from_file_location("rind_architecture_existing_metrics", existing_metrics)
            metric_module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(metric_module)
            layer_metrics = []
            for match in student_metadata["matching"]:
                slot = match["student_slot_zero_based"]
                found = np.flatnonzero(arrays["active_slot_indices"] == slot)
                if not len(found):
                    continue
                teacher_index = match["teacher_index_zero_based"]
                layer_metrics.append({"teacher_index_zero_based": teacher_index,
                    "student_slot_zero_based": slot, "mask_iou": match["iou"],
                    "distribution_metrics": metric_module._distribution_metrics(
                        physics["probability"][teacher_index], predictions["probability"][found[0]],
                        physics["candidate_xy"], physics["valid"], int(predictions["support"].sum()))})
            locator_metadata["teacher_matched_layer_metrics"] = layer_metrics
            locator_metadata["metric_implementation"] = str(existing_metrics)
            np.save(dirs["C"] / "C3_original_energy.npy", predictions["energy"])
            for i, probability in enumerate(predictions["probability"], 1):
                values = raster(probability, physics)
                np.save(dirs["C"] / f"C3_student_probability_{i:02d}.npy", values)
                probabilities.append((dirs["C"] / f"C3_student_probability_{i:02d}", values))
            # Existing aggregation requires float64 sum=1 tolerance1e-10.
            # Canonical Phase1 formal-inference probabilities use FP64 softmax.
            combined = combine_layer_probabilities(list(predictions["probability"]))
            values = raster(combined, physics)
            np.save(dirs["C"] / "C4_aggregated_probability.npy", values)
            probabilities.append((dirs["C"] / "C4_aggregated_probability", values))
        else:
            missing.append({"panels": ["C3", "C4"], "reason": locator_metadata["reason"]})
    else:
        missing.append({"panels": ["C2", "C3", "C4"], "reason": student_metadata["reason"]})
    # One common display scale across every directly comparable A--C field.
    probability_max = float(max(v.max() for _, v in probabilities))
    for stem, values in probabilities:
        scalar_png(stem.with_suffix(".png"), values, vmax=probability_max)
        scalar_png(stem.with_name(stem.name + "_log.png"), values, vmax=probability_max, log=True)

    index_path = args.index
    archived = archived_row(args.evaluation_rows, scene_id, view_id)
    rl_metadata = export_rl(dirs["D"], trace_path=args.rl_trace) if not args.skip_rl else {"status": "not_requested"}
    source_paths = [Path(__file__), PROJECT / "scripts/rind_assets_decomposition.py",
                    PROJECT / "scripts/rind_assets_localization.py", PROJECT / "scripts/rind_assets_rl.py",
                    PROJECT.parent / "Phase2_Multi_Source/research/implicit_slots/mask_only_data.py",
                    PROJECT.parent / "Phase2_Multi_Source/research/implicit_slots/sequential_count_shape.py",
                    PROJECT.parent / "Phase2_Multi_Source/research/implicit_slots/sequential_objective.py",
                    PROJECT / "src/rind_phase1/physics.py", PROJECT / "src/rind_phase1/teacher.py"]
    metadata = {
        "schema": "rind-authentic-architecture-assets-v1", "created_utc": datetime.now(timezone.utc).isoformat(),
        "scene_id": scene_id, "view_id": view_id, "dataset_root": str(dataset.root),
        "dataset_version": dataset.manifest, "dataset_manifest_sha256": sha256_file(dataset.root / "manifest.json"),
        "split": args.split, "world_dimensions": [1024, 1024], "window": window.tolist(),
        "physical_source_count_K": len(sources), "teacher_effective_layer_count_R": len(masks),
        "student_predicted_layer_count": student_metadata.get("predicted_count"),
        "teacher_effective_strengths": strengths.tolist(),
        "student_fitted_strengths": None if "arrays" not in locals() else arrays["strengths"].tolist(),
        "teacher": {k: v for k, v in teacher.items() if k not in ("masks", "intensities")},
        "teacher_physical_witness_diagnostic": witness,
        "teacher_reconstruction_max_error": float(abs(response - reconstructed).max()),
        "physical_teacher": physics["metadata"], "student_decomposition": student_metadata,
        "student_localization": locator_metadata,
        "aggregation_formula": "P_display(s)=max_r p_r(s)/sum_u max_r p_r(u); repository combine_layer_probabilities",
        "aggregation_semantics": "source-hypothesis visualization, not an exact multisource joint posterior or source occupancy probability",
        "coordinate_system": {"array_indexing": "yx", "x": "right", "y": "down", "origin": "top-left",
                              "candidate_centers": f"({args.spacing}*(column+0.5),{args.spacing}*(row+0.5))", "raster_shape": [len(physics["y_axis"]), len(physics["x_axis"])]},
        "candidate_grid": {"positions": "candidate_xy.npy", "raster_indices": "grid_index.npy",
                           "query_mask": "candidate_query_mask.npy", "valid_support": "B_localization_teacher/B2_valid_candidate_support.npy",
                           "queried_positions": len(physics["candidate_xy"]), "teacher_valid_positions": int(physics["valid"].sum()),
                           "missing_window_cells": "Unqueried and represented by zero mass in64x64 raster; use query mask to distinguish"},
        "visualization": {"response_colormap": "magma", "response_vmin": 0, "response_vmax": response_max,
                          "probability_colormap": "viridis", "probability_shared_vmin": 0, "probability_shared_vmax": probability_max,
                          "probability_quantity": "discrete probability mass, not density",
                          "explicit_log_view": "*_log.png: log1p(999*p/vmax)/log(1000), arrays unchanged",
                          "binary_mask_colors": {"0": "black", "1": "white", "invalid_obstacle_rgb": [185, 199, 212]},
                          "rendering": "integer nearest pixel replication to >=1200px;600dpi; no smoothing or numeric interpolation",
                          "titles_labels_borders_colorbars": "none in panel PNGs; labels on contact sheet only"},
        "selection": {"type": "outcome-inspected illustrative example, not representative performance evidence",
                      "procedure": args.selection_note,
                      "seed": args.seed, "frozen_index": str(index_path),
                      "frozen_index_sha256": sha256_file(index_path) if index_path.is_file() else None,
                      "frozen_teacher_record": recorded, "archived_student_evaluation_row": archived,
                      "evaluation_rows": str(args.evaluation_rows),
                      "evaluation_rows_sha256": sha256_file(args.evaluation_rows) if args.evaluation_rows.is_file() else None,
                      "critical_note": "Saved rowmetrics are evidence of a past evaluation only; never converted into images."},
        "active_observation": rl_metadata, "unavailable_outputs": missing,
        "source_code_sha256": {str(p.relative_to(PROJECT.parent)): sha256_file(p) for p in source_paths + physics_sources},
        "elapsed_seconds": time.perf_counter() - started, "training_performed": False,
    }
    write_json(out / "metadata.json", metadata)
    write_json(dirs["C"] / "status.json", {"student_decomposition": student_metadata, "student_localization": locator_metadata,
                                           "unavailable_outputs": missing, "archived_evaluation_only": archived})
    make_readme(out, metadata)
    contact_sheet(out)
    write_json(out / "QA_report.json", verify_export(out, metadata))
    inventory = [{"path": str(p.relative_to(out)), "sha256": sha256_file(p), "bytes": p.stat().st_size}
                 for p in sorted(out.rglob("*")) if p.is_file() and p.name not in ("file_manifest.json",)]
    write_json(out / "file_manifest.json", {"files": inventory})
    print(json.dumps({"output": str(out), "teacher_R": len(masks), "teacher_max_error": metadata["teacher_reconstruction_max_error"],
                      "student_status": student_metadata["status"], "unavailable_outputs": missing,
                      "elapsed_seconds": metadata["elapsed_seconds"]}, indent=2), flush=True)


def make_readme(out, metadata):
    missing = metadata["unavailable_outputs"]
    grid = metadata["candidate_grid"]
    scene, view = metadata["scene_id"], metadata["view_id"]
    count = metadata["dataset_version"]["num_scenes"]
    spacing = metadata["physical_teacher"]["spacing"]
    side = metadata["coordinate_system"]["raster_shape"][0]
    rl_exported = metadata["active_observation"].get("status", "").startswith("exported")
    rl = metadata["active_observation"]
    if rl_exported:
        informative_steps = [i for i, yes in enumerate(rl['informative']) if yes]
        rl_details = (f"Actual PPO test trajectory scene {rl['scene_id']}, {rl['steps']} saved observations. "
                      f"The first informative observation is history index {informative_steps[0] if informative_steps else 'none'}. "
                      "Actual indices 00/01/02 and final are preserved; additional informative snapshots are never relabeled. "
                      f"Final recorded metrics: `{json.dumps(rl['final_metrics'])}`. "
                      "Do not label this as successful exact source convergence. "
                      "D_active_trajectory.json contains actual actions, unique-pixel budgets, numerical checks and checkpoint/source hashes. "
                      "Coverage arrays are exact tile occupancy; expand by the native tile size to recover pixel coverage. "
                      "Unknown response is NaN and rendered blue-gray. Obstacle masks were not saved in this prototype, so zeros must not be assumed to be free space.")
    else:
        rl_details = "No RL trajectory was requested for this export."
    text = f"""# Authentic RIND architecture assets

These are experimental images, not a final architecture figure. No model was trained; no probability peaks, masks or response values were invented or edited.

## Multi-source example (A–C)

- Dataset: installed schema-v3, {count:,}-scene release; frozen **{metadata['split']}** scene {scene} / view {view}, window {metadata['window']} = [x, y, size].
- Physical sources K={metadata['physical_source_count_K']}; effective teacher layers R={metadata['teacher_effective_layer_count_R']}. These are different quantities.
- This example was selected after inspecting existing evaluation outcomes; it is illustrative, not an unbiased representative performance estimate.
- `A1`: exact float64 mixed response. Obstacles are invalid and shown blue-gray, zero free-space response remains dark magma.
- `A2`: current minimum-positive/BFS teacher's actual final binary masks and strengths. Reconstruction max error={metadata['teacher_reconstruction_max_error']:.3g}. Inference does not read source truth.
- `B1`: unchanged first teacher binary mask. Unit support is the locator input; effective strength is stored separately.
- `B2`: real physics teacher recomputed using the repository's shared uniform visibility pass, spacing {spacing:g}, tau 0.05, alpha 1, beta 0, lambda 2, sigma 1. The {side}×{side} world lattice contains {grid['queried_positions']:,} queries outside the observed window; {grid['teacher_valid_positions']:,} survive geometry and observed-zero screening. Every layer has its own normalized Gibbs probability vector.
- Grid values are discrete mass. Arrays use [y,x], origin top-left, y down. Zero-filled unqueried window cells are distinguished by `candidate_query_mask.npy`.
- `C1` is a byte-for-byte copy of A1. `C2–C4` require actual current decomposition and localization checkpoint binaries.

Current unavailable outputs: {json.dumps(missing, ensure_ascii=False)}

The exact archived best16 evaluation row is in metadata (when available). It contains no masks: it cannot be used to reconstruct or draw predicted masks. Historical locator-only weights cannot replace a decomposition model. Current student export status: **{metadata['student_decomposition']['status']}**. Check `C_student/status.json` before using any student panel. Rejected decompositions are never presented as a successful chain.

`scene_total_response.*`, `scene_geometry.*`, and `source_parameters_evaluation_only.npy` provide the original world context. `scene_context.svg` has independently editable true obstacles, window boundary, and source markers; truth is for illustration/evaluation only. No source marker is embedded into the scientific heatmaps.

## Active observation (D): separate single-source prototype

RL export requested/completed: **{rl_exported}**. The default is the actual saved PPO test trajectory scene 73469, native 16×16 tiles and a 64×64 location grid. It is a **different single-source scenario**, never an alleged validated multi-source extension of A–C. No policy inference is rerun. The saved float32 arrays are decoded untouched from the existing trajectory HTML. Exact trajectory provenance and limitations are in D metadata; if --skip-rl is used, this directory has no newly exported trajectory.

{rl_details}

## Visual conventions and editing

Panel PNGs contain no titles, labels, arrows, borders, coordinate ticks or colorbars. Native arrays are unchanged; PNG enlargement uses nearest pixels only. Directly comparable A–C probability fields share one `viridis` scale; D uses its own internally shared scale for its separate experiment. Response maps use `magma`, with recorded numeric limits. Only `*_log.png` uses the explicit logarithmic display transform recorded in metadata. Binary masks are black/white, invalid obstacle pixels blue-gray. Separate SVGs provide editable spatial overlays. Add all labels/colorbars/arrows in Figma. `contact_sheet.png` is a labeled QA sheet, not a scientific panel.

## Reproduce or finish missing student panels

From the Phase1 folder:

```bash
NUMBA_CACHE_DIR=/tmp/rind-assets-numba .venv/bin/python scripts/export_architecture_assets.py
```

After supplying both real trained checkpoints, use a fresh output folder to preserve this export:

```bash
NUMBA_CACHE_DIR=/tmp/rind-assets-numba .venv/bin/python scripts/export_architecture_assets.py \\
  --decomposition-checkpoint /path/to/frozen-best16-model.pt \\
  --locator-checkpoint /path/to/phase1-100k-best.pt \\
  --device cpu \\
  --output figures/rind_architecture_assets_complete
```

The original server checkpoint locations recorded by these experiments are:

```text
# Phase2 frozen epoch46 model-only snapshot (no optimizer needed)
/home/qq/yiyu/RIND_Phase2_Training_Minimal/Phase2_Multi_Source/outputs/masks_implicit_v6_best16/diagnostics/.checkpoint_snapshots/0553bf936fb1b061781689822a2edd43f94e3c3227c6062746b6ccf9d9c4fd0d/model.pt
# Expected snapshot SHA256
ae65d458d707dda3dc58a92a190192f3918297c7a94230067a0fedebcbf0f7c3
# Phase1 best checkpoint from the completed 100k experiment
/home/qq/yiyu/RIND_Phase2_Training_Minimal/Phase1_Single_Source_Single_Intensity/outputs/experiments/phase1_100k_multiscale_h20_memmap/response/seed_0/best.pt
```

These are recorded paths, not confirmation that the server is currently reachable. Retrieve the actual binaries, then pass their local paths above. No historical smaller model is used in their place.

The exporter uses the actual v6 predicted count and masks, runs the existing strict conservation gate, matches unordered teacher masks only after forward inference, then applies the shared Phase1 locator on exactly the same candidate queries. It preserves student prediction order. Layer aggregation reuses the repository's normalized pointwise maximum; it is a source-hypothesis visualization, not a joint multi-source posterior or per-pixel occupancy probability. Geometry is supplied to the locator only if that checkpoint explicitly requires it.

`metadata.json` records code, data, source-file hashes, arrays, normalization, plotting limits, missing dependencies and archived evaluation evidence. `file_manifest.json` hashes every exported file. Physics cache is reused only when all input/config/code contracts match; no repeated rendering is required on an identical rerun. Three small `scripts/rind_assets_*.py` adapters use the repository APIs; `export_architecture_assets.py` is the one entry point.
"""
    (out / "README.md").write_text(text)
    status = metadata['student_decomposition']['status']
    dependency_note = ("Missing dependencies are listed above. Checkpoint binaries cannot be recovered from summary metrics."
                       if missing else "All requested A–C checkpoint-dependent outputs were computed from the specified trained weights.")
    report = f"""# Export status

| Panels | Status | Evidence |
|---|---|---|
| A1–A2 | Exported | Real local response; actual current teacher; reconstruction max error {metadata['teacher_reconstruction_max_error']:.3g} |
| B1–B2 | Exported | Actual unit layer and physical Gibbs fields; {grid['queried_positions']} queried positions, {grid['teacher_valid_positions']} valid |
| C1 | Exported | Byte-identical A1 input |
| C2–C4 | {status} | See C_student/status.json; no teacher-for-student substitution |
| D | {'Exported single-source prototype' if rl_exported else 'Not requested'} | Separate scenario; not a validated multisource RL chain |

Same multi-source scene for A–C: **{scene}/{view}**, split **{metadata['split']}**, K={metadata['physical_source_count_K']}, R={metadata['teacher_effective_layer_count_R']}.

Selection: {metadata['selection']['procedure']} This is an outcome-inspected illustrative example, not an overall performance estimate.

Missing dependencies or rejected stages: {json.dumps(missing)} {dependency_note} No retraining was performed. No synthetic masks, Gaussian source peaks, smoothed fields or manually improved results were exported.
"""
    (out / "EXPORT_REPORT.md").write_text(report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PROJECT / "figures/rind_architecture_assets")
    parser.add_argument("--data-root", type=Path, default=PROJECT.parent / "Phase2_Multi_Source/data/raw/phase2-multi-source")
    parser.add_argument("--scene", type=int, default=769)
    parser.add_argument("--view", type=int, default=26)
    parser.add_argument("--split", default="validation")
    parser.add_argument("--seed", type=int, default=20261112)
    parser.add_argument("--spacing", type=float, default=16)
    parser.add_argument("--physics-backend", choices=("numba", "reference", "cuda"), default="numba")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--candidate-chunk", type=int, default=256)
    parser.add_argument("--decomposition-checkpoint", type=Path)
    parser.add_argument("--locator-checkpoint", type=Path)
    parser.add_argument("--index", type=Path, default=PROJECT.parent / "results/best16/mask_records.json")
    parser.add_argument("--evaluation-rows", type=Path, default=PROJECT.parent / "results/best16/evaluation/seed_0/validation_primary_metrics_windows.jsonl.gz")
    parser.add_argument("--rl-trace", type=Path, default=PROJECT.parent / "results/single_source_rl_frontier16_minimum_full/figures/scene73469_b65536_ppo.html")
    parser.add_argument("--skip-rl", action="store_true")
    parser.add_argument("--selection-note", default="Inspect the installed first 10k subset of frozen best16 evaluation; seek K=3/R=3, predicted count 3, all 3 shapes correct, and conservation accepted. No installed test case met all criteria; choose the smallest scene ID eligible validation example, scene769/view26.")
    args = parser.parse_args()
    if (args.scene, args.view, args.split) != (769, 26, "validation") and "smallest scene ID eligible" in args.selection_note:
        parser.error("For another real sample, pass --selection-note describing its actual selection procedure")
    export(args)


if __name__ == "__main__":
    main()
