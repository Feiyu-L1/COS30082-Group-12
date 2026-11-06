# COS30082 Group 12 — Out-of-Distribution Plant Disease Identification

Identify the **crop** and the **disease** in a leaf image, including crop–disease **compositions that
never appear in training** (out-of-distribution). Dataset: DPD-Small, 55 crops, 175 diseases, 333
crop–disease compositions.

| split | images | compositions |
|---|---|---|
| train | 8000 | 323 seen |
| test, seen | 2000 | 323 seen |
| test, unseen | 1448 | 10 unseen: crop and disease both occur in training, never together |

**Metrics.** Top-1 / Top-5 accuracy of crop, disease and composition on the seen and the unseen test
set, and the harmonic mean (HM) of seen and unseen composition accuracy, the headline metric; plus
the confusion matrices on the seen test set. Team protocol: the validation set is the test set, and
each method selects its checkpoint by HM@1 on it.

## Methods

| folder | method | entry point |
|---|---|---|
| [`baseline_1/`](baseline_1/) | **Baseline 1** — two independent CNNs (ConvNeXt-Tiny), one for the crop and one for the disease; composition score = log p(crop) + log p(disease) | `baseline1_colab_v2.ipynb` (Google Colab, T4 GPU); results in `outputs/outputs/` |
| [`baseline2_multitask/`](baseline2_multitask/) | **Baseline 2** — one ConvNeXt V2-Tiny backbone with a crop head and a disease head (multi-task); final version R1 (MixUp/CutMix, EMA, TTA + tuned temperatures) | `baseline2.ipynb`, `results_summary.ipynb`; see its README |
| [`new_approach_vl/`](new_approach_vl/) | **Proposed approach** — vision-language composition embedding: each composition is a vector composed from frozen CLIP text vectors of the crop name and the disease descriptions, matched to a ConvNeXt V2-Tiny image vector; a bias on the unseen compositions is chosen on a pseudo-unseen split of the training set. Final version v4a.2 | `vl.ipynb` (self-contained); UI `app/app.py` |
| [`comparison/`](comparison/) | Side-by-side comparison of the three methods | `comparison.ipynb` |

## Results (test set)

| method | seen comp@1 | unseen comp@1 | HM@1 | HM@5 | AUC@1 |
|---|---|---|---|---|---|
| Baseline 1 | **69.3** | 9.6 | 16.9 | 56.3 | – |
| Baseline 2 (R1) | 60.3 | 10.3 | 17.6 | 55.2 | 47.1 |
| Proposed (v4a.2) | 61.0 | **74.9** | **67.2** | **91.1** | **54.4** |

AUC@1 is the area under the seen-vs-unseen accuracy curve as a bias on the unseen compositions is
swept; it does not depend on any single bias. Details, confusion matrices, per-class unseen accuracy
and robustness: [`comparison/`](comparison/). The comparison is **preliminary** until the Baseline 1
and Baseline 2 R1 checkpoints are published.

## Data and checkpoints

Datasets (`data/`) and model checkpoints (`*.pt`) are not committed.

- **Dataset:** each method's README says where to put DPD-Small (for Baseline 2 and the proposed
  approach: `data/DPD_Small/` inside the method's folder; Baseline 1 reads it from Colab paths set in
  its config cell).
- **Checkpoints** are attached to GitHub Releases:

| release | checkpoint |
|---|---|
| [`v1`](https://github.com/Feiyu-L1/COS30082-Group-12/releases/tag/v1) | Baseline 2 v1 (initial model) |
| [`vl-v4a.2`](https://github.com/Feiyu-L1/COS30082-Group-12/releases/tag/vl-v4a.2) | Proposed approach, final version v4a.2 |

## User interfaces

Both UIs (Gradio) take a leaf image and show the Top-5 crop–disease predictions, the crop and disease
predictions, and matching training images: `baseline2_multitask/app/` (Baseline 2) and
`new_approach_vl/app/app.py` (proposed approach).
