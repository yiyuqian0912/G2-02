"""Read genuine cached teachers and query an explicitly selected Phase1 model.

This helper does not select checkpoints, invent targets, alter cached masks,
resample candidate grids, or train models.  The publication-asset exporter owns
sample selection, plotting and output filenames.  Teacher-mask predictions must
be labelled as oracle-mask diagnostics, never autonomous student decomposition.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np


PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT / "src"))


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_cached_layer_teachers(directory):
    """Return unmodified arrays and provenance from an actual teacher book.

    The cache is authoritative for spacing, temperature, physical costs and
    support.  In particular, a spacing-8 cache is not silently redrawn as a
    spacing-16 experiment.  Each probability vector is checked against the
    repository's canonical Gibbs normalizer without replacing its saved values.
    """
    from rind_phase1.teacher import teacher_probabilities

    directory = Path(directory).resolve()
    report_path = directory / "report.json"
    report = json.loads(report_path.read_text())
    layers = []
    source_hashes = {str(report_path): sha256(report_path)}
    for detail in report.get("layers", []):
        path = directory / f"layer-{int(detail['step']):02d}.npz"
        if not path.is_file():
            raise FileNotFoundError(f"Teacher layer cache missing: {path}")
        with np.load(path, allow_pickle=False) as archive:
            arrays = {key: archive[key].copy() for key in archive.files}
        required = {"layer_response", "candidate_xy", "grid_index", "x_axis",
                    "y_axis", "valid", "physical_cost", "probability",
                    "residual_before", "residual_after"}
        missing = required - arrays.keys()
        if missing:
            raise ValueError(f"Incomplete cached teacher {path}: {sorted(missing)}")
        mask = arrays["layer_response"]
        if mask.ndim != 2 or not np.isin(mask, (0, 1)).all():
            raise ValueError(f"Cached layer response is not binary: {path}")
        candidate = arrays["candidate_xy"]
        probability = arrays["probability"]
        valid = arrays["valid"]
        if (candidate.ndim != 2 or candidate.shape[1] != 2 or
                probability.shape != (len(candidate),) or
                valid.shape != probability.shape or valid.dtype != np.dtype(bool)):
            raise ValueError(f"Candidate/probability support misaligned: {path}")
        canonical = teacher_probabilities(arrays["physical_cost"], valid,
                                          temperature=float(report["temperature"]))
        gibbs_error = float(np.max(np.abs(canonical - probability), initial=0))
        if not np.allclose(canonical, probability, rtol=1e-7, atol=1e-12):
            raise ValueError(f"Cached probabilities disagree with physical costs: {path}")
        strength = float(detail["intensity"])
        residual_error = float(np.max(np.abs(
            arrays["residual_before"] - strength * mask - arrays["residual_after"]),
            initial=0))
        if residual_error > 1e-9:
            raise ValueError(f"Cached residual subtraction is inconsistent: {path}")
        source_hashes[str(path)] = sha256(path)
        layers.append({
            "arrays": arrays, "detail": detail, "path": str(path),
            "checks": {"gibbs_max_abs_error": gibbs_error,
                       "peeling_max_abs_error": residual_error,
                       "probability_sum": float(probability.sum(dtype=np.float64))},
        })
    return {"report": report, "layers": layers, "source_sha256": source_hashes,
            "probability_semantics": "discrete mass on saved uniform candidate support",
            "arrays_modified": False}


def load_locator(checkpoint_path, device="cpu"):
    """Load precisely the requested checkpoint, with no automatic fallback.

    Returns ``(model, checkpoint, provenance)`` using the canonical Phase1
    loader.  The caller must identify its actual experiment/model generation.
    """
    import torch
    from rind_phase1.train import load_model

    path = Path(checkpoint_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Requested localization checkpoint missing: {path}")
    model, checkpoint = load_model(path)
    model.to(torch.device(device)).eval().requires_grad_(False)
    provenance = {
        "path": str(path), "sha256": sha256(path),
        "epoch": checkpoint.get("epoch"),
        "model_config": checkpoint["model_config"],
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "interface_version": checkpoint.get("interface_version"),
    }
    return model, checkpoint, provenance


def generate_layer_teachers(dataset, scene_id, view_id, masks, observed, obstacle,
                            *, spacing=16, temperature=0.05, alpha=1.0, beta=0.0,
                            boundary_lambda=0.0, boundary_sigma=1.0,
                            shadow_screening=True, tolerance=1e-12,
                            backend="numba", gpu_device=None):
    """Generate real Phase1 physical targets with the existing Phase2 adapter.

    Expensive candidate visibility is rendered once and reused for all actual
    teacher layers by the repository implementation.  CandidateDomain uses the
    full world minus the observation window; the output includes exact grid
    indices for restoring excluded window cells as zero mass on a world map.
    A source is not placed at ground-truth coordinates to construct the targets.
    """
    import time

    phase2 = PROJECT.parent / "Phase2_Multi_Source"
    for path in (phase2 / "src", phase2 / "research/layered_residual",
                 phase2 / "vendor/rind-dataset"):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    from layered_residual import _phase1_layers_from_one_uniform_pass
    from rind_phase1.search import CandidateDomain, uniform_grid
    from rind_phase2.physics import JointResponseEvaluator

    masks = np.asarray(masks)
    observed = np.asarray(observed, dtype=np.float64)
    obstacle = np.asarray(obstacle)
    if masks.ndim != 3 or masks.shape[1:] != observed.shape:
        raise ValueError("Layer masks and observed response must be aligned")
    if not np.isin(masks, (0, 1)).all() or not np.isfinite(observed).all():
        raise ValueError("Real binary masks and finite observed response required")
    if obstacle.dtype != np.dtype(bool) or obstacle.shape != observed.shape:
        raise ValueError("Aligned boolean obstacle mask required")
    if np.any(masks[:, obstacle]):
        raise ValueError("Layer masks cannot include obstacle interiors")
    started = time.perf_counter()
    evaluator = JointResponseEvaluator(dataset, int(scene_id), int(view_id),
                                       backend=backend, gpu_device=gpu_device,
                                       gpu_batch_size=1024)
    if not np.array_equal(evaluator.observation["obstacle"], obstacle):
        raise ValueError("Passed obstacles disagree with actual scene/view")
    # Tolerate only floating point storage differences, not another window.
    if not np.allclose(evaluator.observed_response, observed, rtol=0, atol=2e-7):
        raise ValueError("Passed mixed response disagrees with actual scene/view")
    domain = CandidateDomain(tuple(evaluator.observation["window"]),
                             int(evaluator.world_size), False)
    grid = uniform_grid(domain, spacing)
    valid, costs, probability, screening = _phase1_layers_from_one_uniform_pass(
        evaluator, grid, [np.asarray(mask, dtype=np.float64) for mask in masks],
        observed, obstacle, temperature=temperature, alpha=alpha, beta=beta,
        boundary_lambda=boundary_lambda, boundary_sigma=boundary_sigma,
        shadow_screening=shadow_screening, tolerance=tolerance)
    if not probability:
        raise ValueError("Physical teacher found no candidate surviving the actual support")
    q = np.stack(probability)
    metadata = {
        "computed_for_export": True,
        "implementation": "layered_residual._phase1_layers_from_one_uniform_pass",
        "scene_id": int(scene_id), "view_id": int(view_id),
        "spacing": float(spacing), "temperature": float(temperature),
        "alpha": float(alpha), "beta": float(beta),
        "boundary_lambda": float(boundary_lambda), "boundary_sigma": float(boundary_sigma),
        "requested_backend": backend, "resolved_backend": evaluator.resolved_backend,
        "gpu_device": evaluator.gpu_device,
        "shadow_screening": screening, "grid": grid.metadata(),
        "elapsed_seconds": time.perf_counter() - started,
        "physical_source_truth_used_as_target": False,
        "probability_semantics": "discrete equal-prior Gibbs compatibility mass",
        "single_source_realizability_check": "finite grid only; exact matches recorded, not continuous proof",
        "minimum_physical_cost": costs[:, valid].min(axis=1).tolist(),
        "exact_grid_matches": ((costs == 0) & valid[None]).sum(axis=1).tolist(),
        "probability_sums_float64": q.sum(axis=1, dtype=np.float64).tolist(),
    }
    return {"candidate_xy": grid.candidate_xy.copy(), "grid_index": grid.grid_index.copy(),
            "x_axis": grid.x_axis.copy(), "y_axis": grid.y_axis.copy(),
            "valid": valid.copy(), "physical_cost": costs.copy(),
            "probability": q, "metadata": metadata}


def predict_layers(model, masks, obstacle, window, candidate_xy, *, valid=None,
                   scene_geometry=None, chunk=256, normalization_dtype="float64"):
    """Score actual binary layer masks at exactly the supplied world queries.

    ``scene_geometry``, when required by the selected checkpoint, must contain
    the canonical batched ``geometry_types/geometry_params/geometry_mask``
    inputs.  Geometry is rejected for geometry-blind models.  A world-normalized
    model assigns mass to *all supplied candidates*, including invalid ones;
    its outputs are never multiplied by the teacher-valid mask.  A geometry-
    normalized model requires explicit validity and normalizes on that support.

    No input binarization, interpolation, strength scaling or silent masking is
    applied.  The default float64 softmax matches canonical Phase1 ``predict``;
    float32 is available explicitly for Phase2 / RL inference parity.
    """
    import torch
    from rind_phase1.model import student_distribution

    masks = np.asarray(masks)
    if masks.ndim == 2:
        masks = masks[None]
    obstacle = np.asarray(obstacle)
    window = np.asarray(window)
    xy = np.asarray(candidate_xy)
    if (masks.ndim != 3 or not len(masks) or masks.shape[1] != masks.shape[2]
            or not np.isin(masks, (0, 1)).all()):
        raise ValueError("Expected actual binary layer masks [R,L,L]")
    if obstacle.shape != masks.shape[1:] or obstacle.dtype != np.dtype(bool):
        raise ValueError("Aligned boolean obstacle mask required")
    if window.shape != (3,) or int(window[2]) != masks.shape[-1]:
        raise ValueError("Window (x,y,size) must match the native layer shape")
    if (xy.ndim != 2 or xy.shape[1] != 2 or not len(xy)
            or not np.isfinite(xy).all()):
        raise ValueError("Finite world-coordinate candidate positions [N,2] required")
    if np.any(masks[:, obstacle]):
        raise ValueError("Layer masks contain active obstacle pixels")
    if type(chunk) is not int or chunk < 1:
        raise ValueError("Positive candidate chunk required")
    if normalization_dtype not in ("float32", "float64"):
        raise ValueError("normalization_dtype must be float32 or float64")
    normalization_torch_dtype = (torch.float64 if normalization_dtype == "float64"
                                 else torch.float32)
    if model.normalization_support == "geometry":
        valid = np.asarray(valid)
        if valid.dtype != np.dtype(bool) or valid.shape != (len(xy),) or not valid.any():
            raise ValueError("Geometry-normalized model requires aligned explicit validity")
        support = valid
    else:
        support = np.ones(len(xy), dtype=bool)
    supplied = scene_geometry is not None
    if bool(model.use_scene_geometry) != supplied:
        raise ValueError("Scene geometry must be supplied exactly when checkpoint requires it")
    device = next(model.parameters()).device
    geometry = {}
    if supplied:
        expected = {"geometry_types", "geometry_params", "geometry_mask"}
        if set(scene_geometry) != expected:
            raise ValueError(f"Scene geometry needs exactly {sorted(expected)}")
        dtypes = {"geometry_types": torch.long, "geometry_params": torch.float32,
                  "geometry_mask": torch.bool}
        geometry = {key: torch.as_tensor(value, device=device, dtype=dtypes[key])
                    for key, value in scene_geometry.items()}
        if any(value.shape[0] != 1 for value in geometry.values()):
            raise ValueError("Provide one batched scene geometry shared by all layers")
    obstacle_tensor = torch.as_tensor(obstacle[None], dtype=torch.bool, device=device)
    window_tensor = torch.as_tensor(window[None], dtype=torch.float32, device=device)
    support_tensor = torch.as_tensor(support[None], dtype=torch.bool, device=device)
    xy_tensor = torch.as_tensor(xy, dtype=torch.float32, device=device)
    energy_rows, probability_rows = [], []
    was_training = model.training
    model.eval()
    try:
        with torch.inference_mode():
            for mask in masks:
                response = torch.as_tensor(mask[None], dtype=torch.float32, device=device)
                encoded = model.encode_observation(response, obstacle_tensor, window_tensor,
                                                   **geometry)
                energy = torch.cat([
                    model.score_encoded(encoded, xy_tensor[None, start:start + chunk]).float()
                    for start in range(0, len(xy), chunk)
                ], dim=1)
                _, probability = student_distribution(energy.to(normalization_torch_dtype),
                                                       support_tensor)
                energy_rows.append(energy[0].cpu().numpy())
                probability_rows.append(probability[0].cpu().numpy())
    finally:
        model.train(was_training)
    energy = np.stack(energy_rows)
    probability = np.stack(probability_rows)
    return {
        "energy": energy, "probability": probability, "support": support.copy(),
        "map_coordinate": xy[probability.argmax(axis=1)].copy(),
        "metadata": {
            "normalization_support": model.normalization_support,
            "candidate_count": len(xy), "normalization_count": int(support.sum()),
            "candidate_chunk": chunk, "model_input": "unchanged unit binary mask",
            "probability_semantics": "discrete mass on supplied candidate grid",
            "probability_sums_float64": probability.sum(axis=1, dtype=np.float64).tolist(),
            "energy_dtype": "float32", "normalization_dtype": normalization_dtype,
            "arrays_postprocessed": False,
        },
    }
