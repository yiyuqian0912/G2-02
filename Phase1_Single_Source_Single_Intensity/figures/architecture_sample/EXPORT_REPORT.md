# Export status

| Panels | Status | Evidence |
|---|---|---|
| A1–A2 | Exported | Real local response; actual current teacher; reconstruction max error 0 |
| B1–B2 | Exported | Actual unit layer and physical Gibbs fields; 4032 queried positions, 2414 valid |
| C1 | Exported | Byte-identical A1 input |
| C2–C4 | accepted | See C_student/status.json; no teacher-for-student substitution |
| D | Not requested | Separate scenario; not a validated multisource RL chain |

Same multi-source scene for A–C: **769/26**, split **validation**, K=3, R=3.

Selection: Inspect the installed first 10k subset of frozen best16 evaluation; seek K=3/R=3, predicted count 3, all 3 shapes correct, and conservation accepted. No installed test case met all criteria; choose the smallest scene ID eligible validation example, scene769/view26. This is an outcome-inspected illustrative example, not an overall performance estimate.

Missing dependencies or rejected stages: [] All requested A–C checkpoint-dependent outputs were computed from the specified trained weights. No retraining was performed. No synthetic masks, Gaussian source peaks, smoothed fields or manually improved results were exported.
