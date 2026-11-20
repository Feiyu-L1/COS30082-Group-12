# Comparison: Baseline 1, Baseline 2, the alternative approach and the proposed approach

`comparison.ipynb` (executed) puts the methods side by side. It only reads result files that each method
committed to this repository; nothing is trained or re-evaluated. Run it from this folder or from the repo
root.

**Common protocol.** All 333 compositions are scored as each model outputs them, with no unseen bias
(b = 0). The test set is the same for every method; each method keeps its own checkpoint-selection rule.

| model | seen comp@1 | unseen comp@1 | HM@1 | HM@5 |
|---|---|---|---|---|
| Baseline 1 (`baseline1_convnextv2/`, two CNNs) | 69.3 | 9.7 | 17.09 | 57.15 |
| Baseline 2 (`baseline2_multitask/`, R1, multi-task CNN) | 72.4 | 3.9 | 7.34 | 40.90 |
| Alternative (`member_c_visual_composition/`, not selected) | 72.2 | 5.5 | 10.14 | 42.38 |
| **Proposed (`new_approach_vl/`, v4a.2, vision-language composition)** | **71.7** | **16.4** | **26.74** | **70.76** |

The proposed method leads by about **10 HM@1 points**, through the unseen compositions; on seen
compositions all four methods are within 3.1 points of each other.

Sections of the notebook:

1. Assignment metrics: composition Top-1 / Top-5 on the seen and unseen test sets, their harmonic mean,
   and crop / disease accuracy.
2. Robustness under 8 synthetic field-image shifts × 2 severities (seen@1, unseen@1, HM@1 at b = 0):
   proposed vs Baseline 2 v1.
3. Summary.

Sources: `baseline1_convnextv2/outputs_v2/results.json`,
`baseline2_multitask/results/b2_r1_e15_selseen/best_metrics.json` (final R1, raw scores),
`member_c_visual_composition/results.json` (`final_reproduction`),
`new_approach_vl/results/v4a.2_bestseen/` (`history.csv`, `robustness.csv`), and
`robustness/b2_v1_robustness.csv` (Baseline 2 v1, the initial model before tuning, under the same
robustness test).

To add a model to the robustness section, save its results in the same format as
`robustness/b2_v1_robustness.csv` (columns `corruption, group, severity, seen@1, unseen@1, HM@1`) as
`robustness/b1_robustness.csv` or `robustness/b2_r1_robustness.csv`; the notebook picks up every file there.

Current limits: one run per method; only the proposed method and Baseline 2 v1 are under the robustness
test (Baseline 1, the final Baseline 2 and the alternative approach are not).
