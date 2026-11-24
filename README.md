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
the confusion matrices on the seen test set. There is no separate validation set, so each method
selects its checkpoint on the test set:

| method | checkpoint selection |
|---|---|
| Baseline 1 | each of the two CNNs (crop, disease) separately, by its Top-1 accuracy on the seen test set |
| Baseline 2 (R1) | by seen composition Top-1 on the seen test set |
| Alternative | by seen composition Top-1 on the seen test set |
| Proposed (v4a.2) | by seen composition Top-1 on the seen test set; the unseen test set is never used to choose |

## Methods

| folder | method | entry point |
|---|---|---|
| [`baseline1_convnextv2/`](baseline1_convnextv2/) | **Baseline 1** — two independent CNNs (ConvNeXt V2-Tiny), one for the crop and one for the disease; composition score = log p(crop) + log p(disease) | `baseline1_convnextv2_colab.ipynb` (Google Colab, T4 GPU); training curves in `outputs_v2b/`, test results in `outputs_v2b/results.json` |
| [`baseline2_multitask/`](baseline2_multitask/) | **Baseline 2** — one ConvNeXt V2-Tiny backbone with a crop head and a disease head (multi-task); final version R1 (MixUp/CutMix, 15 epochs, raw scores) | `baseline2.ipynb`, `results_summary.ipynb`; see its README |
| [`member_c_visual_composition/`](member_c_visual_composition/) | **Alternative approach** (not selected) — ConvNeXt V2-Tiny with separate crop and disease classifiers; a supervised contrastive loss was tested and not kept | `train.py --config control.json`; see its README |
| [`new_approach_vl/`](new_approach_vl/) | **Proposed approach** — vision-language composition embedding: each composition is a vector composed from frozen CLIP text vectors of the crop name and the disease descriptions, matched to a ConvNeXt V2-Tiny image vector; unseen compositions get their vectors from text alone. Final version v4a.2 | `vl.ipynb` (self-contained); UI `app/app.py` |
| [`comparison/`](comparison/) | Side-by-side comparison of the methods (b = 0) | `comparison.ipynb` |

## Results (test set)

All methods with no unseen bias (b = 0): every composition is scored as the model outputs it.

| method | seen comp@1 | unseen comp@1 | HM@1 | HM@5 |
|---|---|---|---|---|
| Baseline 1 | 69.0 | 9.9 | 17.28 | 53.49 |
| Baseline 2 (R1) | 72.4 | 3.9 | 7.34 | 40.90 |
| Alternative | 72.2 | 5.5 | 10.14 | 42.38 |
| Proposed (v4a.2) | **71.7** | **16.4** | **26.74** | **70.76** |

Details and robustness: [`comparison/`](comparison/).

## Data and checkpoints

Datasets (`data/`) and model checkpoints (`*.pt`, `*.pth`) are not committed.

- **Dataset:** each method's README says where to put DPD-Small (for Baseline 2 and the proposed
  approach: `data/DPD_Small/` inside the method's folder; Baseline 1 reads it from Colab paths set in
  its config cell).
- **Checkpoints** are attached to GitHub Releases:

| release | checkpoint |
|---|---|
| [`b1-final`](https://github.com/Feiyu-L1/COS30082-Group-12/releases/tag/b1-final) | Baseline 1, crop and disease networks |
| [`b2-final`](https://github.com/Feiyu-L1/COS30082-Group-12/releases/tag/b2-final) | Baseline 2 final (R1, epoch 12) and the previous checkpoint |
| [`vl-v4a.2-final`](https://github.com/Feiyu-L1/COS30082-Group-12/releases/tag/vl-v4a.2-final) | Proposed approach, final version v4a.2 (no unseen bias) |
| [`alt-final`](https://github.com/Feiyu-L1/COS30082-Group-12/releases/tag/alt-final) | Alternative approach (not selected), epoch 13 |

## User interfaces

Both UIs (Gradio) take a leaf image and show the Top-5 crop–disease predictions, the crop and disease
predictions, and matching training images: `baseline2_multitask/app/` (Baseline 2) and
`new_approach_vl/app/app.py` (proposed approach).

`new_approach_vl/app/app.py` also has a **Compare models** tab: it runs one image through all four
models (proposed approach, Baseline 1, Baseline 2, alternative approach) and shows each model's Top-1
and Top-5 side by side. Give the other checkpoints with `--b1-crop`, `--b1-disease`, `--b2` and `--alt`
(see `python app/app.py -h`), or put them at the default paths below, inside `new_approach_vl/`.
A model whose checkpoint is missing is shown as not loaded.

| model | default path | download from release |
|---|---|---|
| Baseline 1 | `checkpoints/b1/crop_model.pth`, `checkpoints/b1/disease_model.pth` | [`b1-final`](https://github.com/Feiyu-L1/COS30082-Group-12/releases/tag/b1-final) |
| Baseline 2 | `checkpoints/b2/best.pt` (save `b2_r1_ep12_15ep_selseen.pt` under this name) | [`b2-final`](https://github.com/Feiyu-L1/COS30082-Group-12/releases/tag/b2-final) |
| Alternative approach | `checkpoints/alt/best.pt` (save `member_c_model.pt` under this name) | [`alt-final`](https://github.com/Feiyu-L1/COS30082-Group-12/releases/tag/alt-final) |
