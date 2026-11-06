# Comparison: Baseline 1, Baseline 2 and the proposed approach

> **Status: preliminary.** The Baseline 1 and final Baseline 2 (R1) checkpoints are not published yet.
> Once they are, the robustness test and the Baseline 1 AUC are added and the notebook is re-run. The
> notebook picks up every `data/*_robustness.csv`: for Baseline 2 R1, run
> `python -m src.robustness --ckpt <checkpoint>` in `new_approach_vl/` and save the result as
> `data/b2_r1_robustness.csv`. Baseline 1 (two torchvision ConvNeXt-Tiny models) needs a small loader
> added to `src/robustness.py` first; its result goes to `data/b1_robustness.csv`.

`comparison.ipynb` (executed) puts the three methods side by side. It only reads result files that each
method committed to this repository; nothing is trained or re-evaluated. Run it from this folder or
from the repo root.

| model | seen comp@1 | unseen comp@1 | HM@1 | HM@5 | AUC@1 |
|---|---|---|---|---|---|
| Baseline 1 (`baseline_1/`, two independent CNNs) | **69.3** | 9.6 | 16.9 | 56.3 | – |
| Baseline 2 (`baseline2_multitask/`, multi-task CNN, R1 + TTA + tuned T) | 60.3 | 10.3 | 17.6 | 55.2 | 47.1 |
| **Proposed (`new_approach_vl/`, v4a.2, vision-language composition)** | 61.0 | **74.9** | **67.2** | **91.1** | **54.4** |

Sections of the notebook:

1. Assignment metrics: Top-1 / Top-5 of crop, disease and composition on the seen and unseen test
   sets, and the harmonic mean.
2. Bias-independent comparison: AUC of the seen-vs-unseen curve as a bias b on the unseen compositions
   is swept (Baseline 2 v1 53.0, R1 47.1, proposed 54.4). The proposed method's b is chosen on the
   training set; Baseline 2's best b over the sweep (HM@1 59.3 for R1, 65.8 for v1) is picked on the
   test set, so it is only an upper bound.
3. Crop confusion matrices of the three methods side by side, and their composition matrices.
4. Unseen compositions per class (Baseline 2 R1 vs proposed).
5. Robustness under 8 synthetic field-image shifts: proposed vs Baseline 2 v1 (mean AUC@1 drop at
   strong severity 11.4 vs 12.7).
6. Summary.

Sources: `baseline_1/outputs/outputs/`, `baseline2_multitask/results/{r1,v1}/eval/`,
`new_approach_vl/results/v4a.2/eval/`, and `data/b2_v1_robustness.csv` (Baseline 2 v1 under the
robustness test, computed with `new_approach_vl/src/robustness.py` from the release `v1` checkpoint).

Current limits: one seed per method; checkpoints are selected on the test set (team protocol). Only Baseline 2 v1
and the proposed v4a.2 have published checkpoints, so the robustness test cannot include Baseline 1 or
the final Baseline 2 (R1), and Baseline 1 has no AUC.
