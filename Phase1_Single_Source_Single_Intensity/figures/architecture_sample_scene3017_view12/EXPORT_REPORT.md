# Export status

| Panels | Status | Evidence |
|---|---|---|
| A1–A2 | Exported | Real local response; actual current teacher; reconstruction max error 0 |
| B1–B2 | Exported | Actual unit layer and physical Gibbs fields; 4032 queried positions, 2521 valid |
| C1 | Exported | Byte-identical A1 input |
| C2–C4 | accepted | See C_student/status.json; no teacher-for-student substitution |
| D | Not requested | Separate scenario; not a validated multisource RL chain |

Same multi-source scene for A–C: **3017/12**, split **validation**, K=3, R=3.

Selection: Outcome-inspected illustration replacing highly overlapping scene769/view26. Among installed first10k frozen best16 cases with K>=3, R=3, predicted3, all3 shapes correct and conservation accepted, choose scene3017/view12: K3, teacher pairwise IoU0.1847/0/0; all three masks have exact saved-source witnesses. Third layer covers3.60% of free pixels. No localization probabilities were used to select this replacement. This is an outcome-inspected illustrative example, not an overall performance estimate.

Missing dependencies or rejected stages: [] All requested A–C checkpoint-dependent outputs were computed from the specified trained weights. No retraining was performed. No synthetic masks, Gaussian source peaks, smoothed fields or manually improved results were exported.
