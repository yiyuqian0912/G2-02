"""Adapters for authentic architecture-asset exports; never train a model.

The student adapter keeps its predicted order and runs the existing v6
conservation gate.  Teacher masks are used only *after* forward inference, by
the same unordered shape matching used in formal evaluation.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import sys

import numpy as np


def _modules(project_root=None):
    phase1 = Path(project_root).resolve() if project_root else Path(__file__).resolve().parents[1]
    phase2 = phase1.parent / "Phase2_Multi_Source"
    for path in (phase2 / "research/implicit_slots", phase2 / "research/layered_residual",
                 phase2 / "src", phase2 / "vendor/rind-dataset", phase1 / "src", phase2):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    return phase2


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def recompute_teacher(response, obstacle, window, scene_geometry, *, max_layers=32,
                      tolerance=1e-12, project_root=None):
    """Run the repository's current local arithmetic teacher, unchanged.

    This teacher does not check physical single-source realizability; that is
    a separate diagnostic to record alongside the localization teacher costs.
    """
    _modules(project_root)
    from mask_only_data import local_decomposition
    return local_decomposition(
        np.asarray(response, dtype=np.float64), np.asarray(obstacle, dtype=bool),
        np.asarray(window), scene_geometry["obstacle_types"], scene_geometry["obstacle_params"],
        max_layers=max_layers, tolerance=tolerance)


def load_decomposer(checkpoint_path,device='cpu',project_root=None):
    _modules(project_root)
    import torch
    from train_decomposition import make_model
    path=Path(checkpoint_path).expanduser().resolve()
    saved=torch.load(path,map_location='cpu',weights_only=True)
    if saved['config']['model'].get('decomposition_architecture')!='sequential_count_shape_v6':raise ValueError('Expected v6 model')
    model=make_model(saved['config'],saved['config'].get('global_size',1024),torch.device(device),initialize=False)
    model.load_state_dict(saved['model'],strict=True);model.eval().requires_grad_(False)
    # Drop large optimizer/state dictionaries after loading frozen weights.
    header={k:v for k,v in saved.items() if k not in ('model','optimizer')}
    return {'model':model,'saved':header,'path':path,'sha256':sha256_file(path),'device':str(torch.device(device))}


def infer_decomposition(checkpoint_path, response, obstacle, window, *, teacher_masks=None,
                        device="cpu", seed=0, project_root=None, loaded=None):
    """Return native v6 predictions and optional exact evaluation matching.

    ``response`` is transported as float32, exactly as MaskRecords does. No
    image resizing, intensity normalization, teacher count, teacher strength,
    teacher order, or teacher intermediate residual is supplied to forward.
    ``teacher_masks`` controls evaluation matching only and may be omitted.

    Returns ``{"arrays": ..., "metadata": ...}``; masks preserve native
    predicted order. A rejected result remains rejected and must not be
    described as a valid decomposition or used as a successful full pipeline.
    """
    checkpoint_path = Path(checkpoint_path).expanduser().resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Trained Phase2 decomposition checkpoint unavailable: {checkpoint_path}")
    _modules(project_root)
    import torch
    from train_decomposition import make_model
    from sequential_objective import activation_assignment

    torch.manual_seed(seed)
    target_device = torch.device(device)
    bundle=loaded or load_decomposer(checkpoint_path,device,project_root)
    if bundle['path']!=checkpoint_path or bundle['device']!=str(target_device):raise ValueError('Frozen decomposer identity/device mismatch')
    saved = bundle['saved']
    config = saved["config"]
    architecture = config["model"].get("decomposition_architecture")
    if architecture != "sequential_count_shape_v6":
        raise ValueError(f"Expected the actual v6 sequential decomposition checkpoint, got {architecture!r}")
    response32 = np.asarray(response, dtype=np.float32)
    obstacle = np.asarray(obstacle, dtype=bool)
    window = np.asarray(window, dtype=np.float32)
    if response32.ndim != 2 or obstacle.shape != response32.shape or window.shape != (3,):
        raise ValueError("Misaligned response, obstacle mask, or window")
    if not np.isfinite(response32).all() or not np.isfinite(window).all():
        raise ValueError("Nonfinite observation")
    global_size = config.get("global_size", 1024)
    # make_model uses the global scene side solely for coordinate normalization.
    model = bundle['model']
    batch = {
        "response": torch.from_numpy(response32.copy())[None].to(target_device),
        "obstacle": torch.from_numpy(obstacle.copy())[None].to(target_device),
        "window": torch.from_numpy(window.copy())[None].to(target_device),
    }
    use_amp = target_device.type == "cuda" and config["training"].get("amp_dtype") == "bfloat16"
    with torch.inference_mode():
        with torch.autocast(target_device.type, dtype=torch.bfloat16, enabled=use_amp):
            output = model(batch["response"], batch["obstacle"], batch["window"], verify_constraints=True)
        active = output["active_slots"][0].bool()
        active_indices = active.nonzero(as_tuple=False).flatten()
        masks = output["mask_probability"][0, active] >= .5
        strengths = output["intensity"][0, active]
        reconstructed = output["reconstruction"][0]
        residual = output["residual"][0]
        accepted = bool(output["constraint_accepted"][0])
        closure = float((reconstructed - batch["response"][0].double()).abs().max())
        tolerance = float(output["constraint_tolerance"][0])
        if float(residual.min()) < 0:
            raise RuntimeError("Existing decoder returned a negative residual")
        if accepted and closure > tolerance * 1.01:
            raise RuntimeError("Accepted decomposition violates the existing conservation gate")
        matches = []
        if teacher_masks is not None:
            truth = np.asarray(teacher_masks, dtype=bool)
            capacity = int(config["model"]["max_slots"])
            if truth.ndim != 3 or truth.shape[1:] != response32.shape or len(truth) > capacity:
                raise ValueError("Misaligned teacher mask set for evaluation")
            padded = np.zeros((capacity, *response32.shape), dtype=bool)
            padded[:len(truth)] = truth
            batch["teacher_mask"] = torch.from_numpy(padded)[None].to(target_device)
            batch["layer_mask"] = (torch.arange(capacity, device=target_device) < len(truth))[None]
            assignment = activation_assignment(output, batch)[0]
            free = ~batch["obstacle"][0]
            for teacher_index in range(len(truth)):
                slot = int(assignment[teacher_index])
                enabled = bool(output["active_slots"][0, slot])
                prediction = (output["mask_probability"][0, slot] >= .5) & enabled
                target = batch["teacher_mask"][0, teacher_index]
                intersection = int((target & prediction & free).sum())
                union = int(((target | prediction) & free).sum())
                matches.append({"teacher_index_zero_based": teacher_index,
                                "student_slot_zero_based": slot,
                                "student_enabled": enabled,
                                "iou": intersection / max(1, union)})

    def cpu(value):
        return value.detach().cpu().numpy()

    arrays = {"masks": cpu(masks), "strengths": cpu(strengths),
              "response_input_float32": response32, "reconstruction": cpu(reconstructed),
              "residual": cpu(residual), "active_slot_indices": cpu(active_indices),
              "soft_masks": cpu(output["soft_mask_probability"][0, active]),
              "provisional_strengths": cpu(output["provisional_intensity"][0, active]),
              "internal_residual": cpu(output["internal_residual"][0])}
    metadata = {
        "checkpoint_path": str(checkpoint_path), "checkpoint_sha256": bundle['sha256'],
        "checkpoint_epoch": int(saved["epoch"]), "architecture": architecture,
        "checkpoint_signature": saved.get("signature"),
        "predicted_count": int(output["predicted_count"][0]),
        "executed_nonzero_layers": int(output["executed_layers"][0]),
        "constraint_accepted": accepted, "constraint_verified": bool(output["_constraint_verified"]),
        "max_abs_reconstruction_error_against_model_input_float32": closure,
        "constraint_tolerance": tolerance, "minimum_residual": float(residual.min()),
        "model_input_dtype": "float32", "device": str(target_device),
        "amp_dtype": "bfloat16" if use_amp else "none", "seed": seed,
        "teacher_inputs_used_by_forward": False,
        "prediction_order": "native student order; no post-inference layer reordering",
        "matching_protocol": "enabled-shape-only-empty-padding-compacted-v2",
        "matching": matches,
        "single_source_realizability_checked": False,
        "status": "accepted" if accepted else "rejected_unresolved",
    }
    return {"arrays": arrays, "metadata": metadata}
