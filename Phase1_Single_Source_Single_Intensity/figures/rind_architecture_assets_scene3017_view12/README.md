# Authentic RIND architecture assets

These are experimental images, not a final architecture figure. No model was trained; no probability peaks, masks or response values were invented or edited.

## Multi-source example (A–C)

- Dataset: installed schema-v3, 10,000-scene release; frozen **validation** scene 3017 / view 12, window [0, 640, 128] = [x, y, size].
- Physical sources K=3; effective teacher layers R=3. These are different quantities.
- This example was selected after inspecting existing evaluation outcomes; it is illustrative, not an unbiased representative performance estimate.
- `A1`: exact float64 mixed response. Obstacles are invalid and shown blue-gray, zero free-space response remains dark magma.
- `A2`: current minimum-positive/BFS teacher's actual final binary masks and strengths. Reconstruction max error=0. Inference does not read source truth.
- `B1`: unchanged first teacher binary mask. Unit support is the locator input; effective strength is stored separately.
- `B2`: real physics teacher recomputed using the repository's shared uniform visibility pass, spacing 16, tau 0.05, alpha 1, beta 0, lambda 2, sigma 1. The 64×64 world lattice contains 4,032 queries outside the observed window; 2,521 survive geometry and observed-zero screening. Every layer has its own normalized Gibbs probability vector.
- Grid values are discrete mass. Arrays use [y,x], origin top-left, y down. Zero-filled unqueried window cells are distinguished by `candidate_query_mask.npy`.
- `C1` is a byte-for-byte copy of A1. `C2–C4` require actual current decomposition and localization checkpoint binaries.

Current unavailable outputs: [{"panels": ["C2", "C3", "C4"], "reason": "Actual current Phase2 sequential student checkpoint is not installed locally; archived metrics do not contain masks."}]

The exact archived best16 evaluation row is in metadata (when available). It contains no masks: it cannot be used to reconstruct or draw predicted masks. Historical locator-only weights cannot replace a decomposition model. Current student export status: **unavailable**. Check `C_student/status.json` before using any student panel. Rejected decompositions are never presented as a successful chain.

`scene_total_response.*`, `scene_geometry.*`, and `source_parameters_evaluation_only.npy` provide the original world context. `scene_context.svg` has independently editable true obstacles, window boundary, and source markers; truth is for illustration/evaluation only. No source marker is embedded into the scientific heatmaps.

## Active observation (D): separate single-source prototype

RL export requested/completed: **False**. The default is the actual saved PPO test trajectory scene 73469, native 16×16 tiles and a 64×64 location grid. It is a **different single-source scenario**, never an alleged validated multi-source extension of A–C. No policy inference is rerun. The saved float32 arrays are decoded untouched from the existing trajectory HTML. Exact trajectory provenance and limitations are in D metadata; if --skip-rl is used, this directory has no newly exported trajectory.

No RL trajectory was requested for this export.

## Visual conventions and editing

Panel PNGs contain no titles, labels, arrows, borders, coordinate ticks or colorbars. Native arrays are unchanged; PNG enlargement uses nearest pixels only. Directly comparable A–C probability fields share one `viridis` scale; D uses its own internally shared scale for its separate experiment. Response maps use `magma`, with recorded numeric limits. Only `*_log.png` uses the explicit logarithmic display transform recorded in metadata. Binary masks are black/white, invalid obstacle pixels blue-gray. Separate SVGs provide editable spatial overlays. Add all labels/colorbars/arrows in Figma. `contact_sheet.png` is a labeled QA sheet, not a scientific panel.

## Reproduce or finish missing student panels

From the Phase1 folder:

```bash
NUMBA_CACHE_DIR=/tmp/rind-assets-numba .venv/bin/python scripts/export_architecture_assets.py
```

After supplying both real trained checkpoints, use a fresh output folder to preserve this export:

```bash
NUMBA_CACHE_DIR=/tmp/rind-assets-numba .venv/bin/python scripts/export_architecture_assets.py \
  --decomposition-checkpoint /path/to/frozen-best16-model.pt \
  --locator-checkpoint /path/to/phase1-100k-best.pt \
  --device cpu \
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
