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
2. Robustness under 8 synthetic field-image shifts × 2 severities (seen@1, unseen@1, HM@1 at b = 0),
   all four models on the same corrupted images.
3. Summary.

Sources: `baseline1_convnextv2/outputs_v2/results.json`,
`baseline2_multitask/results/b2_r1_e15_selseen/best_metrics.json` (final R1, raw scores),
`member_c_visual_composition/results.json` (`final_reproduction`),
`new_approach_vl/results/v4a.2_bestseen/` (`history.csv`, `robustness.csv`), and
`robustness/b1_robustness.csv`, `b2_r1_robustness.csv`, `alt_robustness.csv` (the released checkpoints of
Baseline 1, Baseline 2 R1 and the alternative approach under the robustness test of section 10 of
`new_approach_vl/vl.ipynb`: same corruptions, severities and random seed).
`robustness/b2_v1_robustness.csv` (Baseline 2 v1, the initial model before tuning) is kept for reference
and not used.

Under the shifts the proposed method keeps the highest HM@1 (strong severity, mean over the 8 shifts: 23.2
vs 9.2, 7.2 and 4.2) and loses the smallest share of its clean HM@1 (13% vs 30–43%).

The robustness test uses 256 px copies of the test images (short side 256, JPEG quality 95). On these
copies Baseline 1 scores clean seen 68.0, unseen 8.6, HM@1 15.2, a little below its reported numbers on the
original images; the other three models match their reported numbers.

Current limits: one run per method; the robustness shifts are synthetic, not real field photos.
