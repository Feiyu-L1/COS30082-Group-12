# Comparison: Baseline 2 and the proposed approach

> **Status: in progress.** Only methods with an **unseen bias chosen on training data** are compared, so
> every number follows the same protocol. Baseline 1 will be added once it has such a bias. When the final
> Baseline 2 (R1) and Baseline 1 checkpoints are published, run `python -m src.robustness --ckpt <checkpoint>`
> in `new_approach_vl/reference/` and save the result as `robustness/b2_r1_robustness.csv` or
> `robustness/b1_robustness.csv` (Baseline 1, two torchvision ConvNeXt-Tiny models, needs a small loader
> added to `src/robustness.py` first); the notebook picks up every file there.

`comparison.ipynb` (executed) puts the methods side by side. It only reads result files that each method
committed to this repository; nothing is trained or re-evaluated. Run it from this folder or from the repo
root.

**Common protocol.** A model trained only on seen compositions scores the 10 unseen ones too low, so a
constant bias b is added to their scores. For both methods b is chosen on a pseudo-unseen split of the
training set (a proxy model with 10 compositions held out) and applied unchanged on the test set; the test
set is never used to choose it.

| model | seen comp@1 | unseen comp@1 | HM@1 | HM@5 | AUC@1 |
|---|---|---|---|---|---|
| Baseline 2 (`baseline2_multitask/`, R1, multi-task CNN, b = 6.05) | 49.3 | **76.7** | 59.97 | 87.41 | 47.1 |
| **Proposed (`new_approach_vl/`, v4a.2, vision-language composition, b = 3.68)** | **61.0** | 74.9 | **67.22** | **91.06** | **54.4** |

The proposed method leads by **7.3 HM@1 points**, mainly through seen accuracy at similar unseen accuracy.

Sections of the notebook:

1. Assignment metrics: composition Top-1 / Top-5 on the seen and unseen test sets and their harmonic mean.
2. Bias-independent comparison: AUC of the seen-vs-unseen curve as b is swept (proposed 54.4, Baseline 2
   R1 47.1); the proposed curve lies above Baseline 2's everywhere.
3. Robustness under 8 synthetic field-image shifts, compared by AUC@1 (independent of b): proposed vs
   Baseline 2 v1 (mean AUC@1 drop at strong severity 11.4 vs 12.7).
4. Summary.

Sources: `baseline2_multitask/results/r1/eval/` (`pseudo_bias.json` from
`baseline2_multitask/scripts/analyze_pseudo_bias.py`, `bias_sweep.*`), `new_approach_vl/results/v4a.2/eval/`,
and `robustness/b2_v1_robustness.csv` (Baseline 2 v1 under the robustness test, computed with
`new_approach_vl/reference/src/robustness.py` from the release `v1` checkpoint).

Current limits: one seed per method; checkpoints are selected on the test set (team protocol); Baseline 2's
AUC comes from its sweep with its tuned temperatures; the robustness test uses Baseline 2 v1 because the
final R1 checkpoint is not published.
