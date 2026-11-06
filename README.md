# COS30082 Group 12 — Out-of-Distribution Plant Disease Identification

| Folder | Content |
|---|---|
| `baseline2_multitask/` | Baseline 2: single ConvNeXt V2 backbone, multi-task crop + disease heads; user interface (`app/`) |
| `new_approach_vl/` | Proposed new approach: vision-language composition embedding (frozen CLIP text vectors + ConvNeXt V2 image backbone), versions v1–v4a.2 (final: v4a.2, HM@1 67.2, HM@5 91.1, AUC@1 54.4) |
| `comparison/` | Comparison of Baseline 1, Baseline 2 and the proposed approach (`comparison.ipynb`): metrics, AUC, confusion matrices, unseen per class, robustness. Preliminary: Baseline 1 / Baseline 2 R1 checkpoints pending |

Datasets (`data/`) and model checkpoints (`*.pt`) are not committed. Checkpoints are attached to GitHub Releases.
