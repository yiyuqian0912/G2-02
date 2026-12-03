# RIND authentic architecture assets — final selected illustration

## A–C: one real three-source example

Frozen validation scene **3017**, view **12**, world1024×1024, window[x=0,y=640,size=128]. Physical source count K=3; effective teacher count R=3; actual student prediction count3. This example was selected after inspecting shape diversity and existing evaluation outcomes. It is illustrative, not representative of overall performance.

- A1 is the original float64 mixed response, with invalid obstacles distinguished from dark free pixels.
- A2 contains the actual minimum-positive/BFS teacher masks and strengths. Shapes are a diagonal band, lower region and upper-left triangle; their pairwise IoU is0.1847/0/0.
- B1 is unchanged teacher unit mask1. B2 contains actual physical Gibbs fields using the existing one-pass visibility teacher: spacing16,tau0.05,alpha1,beta0,lambda2,sigma1, geometry plus original-shadow screening.
- C1 is byte-identical A1. C2 is the actual autonomous frozenbest16epoch46 output. It predicts3 masks and passes the existing conservation gate, maximum error1.6378e-8 againstfloat32 modelinput. Matched masks are pixel-identical to teachers, but raw prediction order is preserved.
- C3 is the actual Phase1 100k epoch18 locator (20,030,020parameters), queried on each student unit mask. Its geometry-blind world normalization includes all4032 supplied candidates, not just2521teacher-valid candidates.
- C4 exactly reuses normalized pointwise max over per-layer location masses. It is a source-hypothesis display, not an exact multi-source joint posterior or per-point source occupancy probability.

**Matching for layout:** teacher1→student02; teacher2→student01; teacher3→student03. C3 numbering follows student order. Do not compare same-numbered teacher/student files without applying this mapping. Original files were not reordered or edited.

Coordinates use[y,x], xright, ydown. Candidate axes have centres8,24,...,1016. The64×64 raster contains4032 queriedworld-minus-window points; unqueried cells have zero mass and are separately marked in candidate_query_mask.npy. All original probability values are preserved. Comparable A–C probability panels share one linear scale; *_log.png explicitly uses the saved log display transform. NPY values do not change. Masks are black/white; invalid obstacles are blue-gray. PNG panels are>=1200px, with nearest-pixel display enlargement only, no smoothing or titles/borders. Use scene_context.svg for editable obstacle/window/source overlays; true sources are evaluation-only.

**Interpretation:** decomposition works exactly for this example, but localization still differs from its physical teacher. Matched Dice@90 is0.5304/0.2945/0.7255. Grid resolution and hardshadow screening also limit the teacher: nearest grid candidates to all3continuous true sources are excluded. Do not label the complete example as accurate source recovery. See REVIEW.zh-CN.md and additional_diagnostics.json.

## D: separate actual single-source RL prototype

Actual saved PPO test trajectory **scene73469**,256observations of16×16 tiles,64×64 location grid. This is a different single-source scenario, not a multi-source continuation of A–C. Step00/01/02 genuinely have uniform beliefs; actual11/12 snapshots are provided separately without relabeling time. Final MAPerror is131.32px, so no claim of precise source convergence. Its float32 probabilities and acquired tile patches are decoded unchanged from an existing saved trajectory. Coverage is exact64×64 native tileoccupancy; repeat both axes16times for1024×1024pixelcoverage. Unknown response is NaN and blue-gray; obstacle masks were not saved, so savedzero cannot be assumed free space.

D uses its own internally shared probability scale, separate from A–C. Coverageperimeters and actualnextwindow rectangles are editableSVGs. Original actions, budgets, sourcefiles and checkpoint hashes are in D_active_trajectory.json.

## Files and reproducibility

- metadata.json: current scientific metadata for A–C and separately identifiedD; checkpoints, hashes, supports, plottinglimits, evaluationmatching.
- provenance/: unmodified original server metadata/manifest/QA, preserving what was actually computed.
- file_manifest.json: complete assembled-file hashes.
- contact_sheet.png: labeled QA only; add publication labels/colorbars/arrows in Figma as separate vectors.
- REVIEW.zh-CN.md: numeric interpretation, limits and original-model correspondence.

No model was retrained. No scientific arrays, prediction masks or source peaks were synthesized, smoothed, sharpened or adjusted. The ZIP retains figures/ and scripts/ paths relative to thePhase1folder. To reproduce on the training server, use the separate same-nameRIND_Architecture_Export_Update.tar.gz update and run:

```bash
./run_export_architecture_sample.sh --scene 3017 --view 12 --split validation
```

Oldscene769results remain preserved in their original downloadedfolder; the previous partialcanonicalexport is retained under figures/_previous_exports/.
