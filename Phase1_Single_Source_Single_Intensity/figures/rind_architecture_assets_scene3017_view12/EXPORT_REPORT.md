# Export status

| Panels | Status | Evidence |
|---|---|---|
| A1–A2 | Exported | Real local response; actual current teacher; reconstruction max error 0 |
| B1–B2 | Exported | Actual unit layer and physical Gibbs fields; 4032 queried positions, 2521 valid |
| C1 | Exported | Byte-identical A1 input |
| C2–C4 | unavailable | See C_student/status.json; no teacher-for-student substitution |
| D | Not requested | Separate scenario; not a validated multisource RL chain |

Same multi-source scene for A–C: **3017/12**, split **validation**, K=3, R=3.

Selection: Outcome-inspected replacement for highly overlapping scene769/view26. Among installed first10k frozen best16 K>=3/R3/count3/shape3/conservation-accepted examples, selected validation3017/view12 retaining K3 with pairwise teacher IoU0.1847,0,0. Third layer covers3.60 percent of free pixels. Localization predictions were not used for this choice. This is an outcome-inspected illustrative example, not an overall performance estimate.

Missing dependencies or rejected stages: [{"panels": ["C2", "C3", "C4"], "reason": "Actual current Phase2 sequential student checkpoint is not installed locally; archived metrics do not contain masks."}] Missing dependencies are listed above. Checkpoint binaries cannot be recovered from summary metrics. No retraining was performed. No synthetic masks, Gaussian source peaks, smoothed fields or manually improved results were exported.
