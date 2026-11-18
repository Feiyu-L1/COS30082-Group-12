# Comparison: Baseline 1, Baseline 2 and the proposed approach

`comparison.ipynb` (executed) puts the methods side by side. It only reads result files that each method
committed to this repository; nothing is trained or re-evaluated. Run it from this folder or from the repo
root.

**Common protocol.** All 333 compositions are scored as each model outputs them, with no unseen bias
(b = 0). The test set is the same for every method; each method keeps its own checkpoint-selection rule.

| model | seen comp@1 | unseen comp@1 | HM@1 | HM@5 |
|---|---|---|---|---|
| Baseline 1 (`baseline_1/`, two CNNs) | 69.3 | 9.6 | 16.87 | 56.31 |
| Baseline 2 (`baseline2_multitask/`, R1, multi-task CNN) | 60.7 | 8.0 | 14.15 | 53.09 |
| **Proposed (`new_approach_vl/`, v4a.2, vision-language composition)** | **71.7** | **16.4** | **26.74** | **70.76** |

The proposed method leads by about **10 HM@1 points**, mostly through the unseen compositions.

Sections of the notebook:

1. Assignment metrics: composition Top-1 / Top-5 on the seen and unseen test sets, their harmonic mean,
   and crop / disease accuracy.
2. Robustness under 8 synthetic field-image shifts × 2 severities (seen@1, unseen@1, HM@1 at b = 0):
   proposed vs Baseline 2 v1.
3. Summary.

Sources: `baseline_1/outputs/outputs/results.json`, `baseline2_multitask/results/r1/eval/metrics.json`
(plain scores, with its TTA), `new_approach_vl/results/v4a.2_bestseen/` (`history.csv`, `robustness.csv`),
and `robustness/b2_v1_robustness.csv` (Baseline 2 v1, the initial model from release `v1`, under the same
robustness test).

To add a model to the robustness section, save its results in the same format as
`robustness/b2_v1_robustness.csv` (columns `corruption, group, severity, seen@1, unseen@1, HM@1`) as
`robustness/b1_robustness.csv` or `robustness/b2_r1_robustness.csv`; the notebook picks up every file there.

Current limits: one run per method; Baseline 2 is under the robustness test with its initial model (v1)
because the final R1 checkpoint is not published; Baseline 1 is not under the robustness test.
