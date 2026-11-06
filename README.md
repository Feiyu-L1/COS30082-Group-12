# COS30082 Group 12 — Out-of-Distribution Plant Disease Identification

| Folder | Content |
|---|---|
| `baseline2_multitask/` | Baseline 2: single ConvNeXt V2 backbone, multi-task crop + disease heads; user interface (`app/`) |
| `new_approach_vl/` | Proposed new approach: vision-language composition embedding (frozen CLIP text vectors + ConvNeXt V2 image backbone), versions v1–v4a.1 (provisional final: v4a.1, HM@1 65.1 vs Baseline 2 11.7; AUC@1 52.4 vs 52.6) |

Datasets (`data/`) and model checkpoints (`*.pt`) are not committed. Checkpoints are attached to GitHub Releases.
