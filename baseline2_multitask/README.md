# Baseline 2 — Multi-task CNN (crop + disease) · v1 + recipe-tuned R1

> **Final (reported) model** = R1 recipe, 15 epochs, epoch 12 selected by seen composition Top-1
> (the same rule as Baseline 1 and the proposed approach; unseen test images never influence the
> choice), raw scores (no TTA, no temperature): seen comp@1 72.35 / unseen comp@1 3.87 /
> HM@1 7.34 / HM@5 40.90. Results: `results/b2_r1_e15_selseen/`. Checkpoint
> `b2_r1_ep12_15ep_selseen.pt` in the
> [b2-final release](https://github.com/Feiyu-L1/COS30082-Group-12/releases/tag/b2-final), which
> also holds the previous HM@1-selected R1 checkpoint (`b2_r1_ep3_30ep_hmsel.pt`).
>
> **v1** = initial model (before hyperparameter tuning).
> Results: `results/v1/` (Mac M1 Pro). Its checkpoint is no longer published.
> **R0** = the initial config re-run on Windows/RTX 4060 (fair reference for Windows numbers):
> `results/r0_win/`. **R1** = same backbone and architecture, recipe-tuned (multi-task
> MixUp/CutMix, EMA, RandomErasing; first run 30 epochs): `results/r1/`; config
> `configs/baseline2_r1.yaml` (now 15 epochs, selection by seen composition Top-1, as in the final model). `results_summary.ipynb` shows all assignment-required metrics
> (Top-1/Top-5, harmonic mean, confusion matrices) for every run side by side.

A shared ConvNeXt V2-Tiny backbone (`convnextv2_tiny.fcmae_ft_in22k_in1k`, timm) with two
linear heads: crop (55 classes) and disease (175 classes).

- **Loss:** `λ_crop · CE(crop) + λ_disease · CE(disease)`, with label smoothing.
- **Composition prediction:** each of the 333 known crop–disease compositions (323 seen + 10
  unseen) is scored as `log P(crop) + log P(disease)`, and Top-N is taken over that score. This
  lets the model predict unseen combinations of crops and diseases it has seen separately.
  `src/evaluate.py --tune-temp` grid-searches a per-head temperature for this score
  (`log P(crop/T_c) + log P(disease/T_d)`): the disease head is consistently overconfident, and
  flattening it (T_d ≈ 2.6–3.5) while sharpening crop (T_c ≈ 0.3) improves HM. `--tta`
  additionally averages logits over horizontal flips.
- **Transfer learning:** the backbone is frozen for the first `warmup_frozen_epochs` (heads only).
  After that comes full fine-tuning, with backbone lr = `lr × backbone_lr_mult`, linear warmup,
  then cosine decay.
- **R1 recipe additions** (`configs/baseline2_r1.yaml`; otherwise identical to the initial
  config, so R0 vs R1 is a clean ablation): multi-task MixUp/CutMix
  (`train.mixup_alpha`/`cutmix_prob`; one permutation and λ shared by both labels — this attacks
  the crop↔disease co-occurrence shortcut), EMA weights (`train.ema_decay`; both raw and EMA are
  evaluated each epoch and the better one becomes that epoch's `best.pt` candidate), RandomErasing
  (`augment.random_erasing`), rotation ±30°, wider RRC, 30 epochs (15 in the final run). All new keys default to off,
  so old configs run unchanged.
- **Validation:** the validation set is the test set (seen + unseen), as the team decided. The
  final model is selected by seen composition Top-1 (`train.select_metric: seen/comp_top1`). The
  earlier runs below were selected by `hm_top1`, so their test numbers are slightly optimistic. Say this in
  the report. Note: on Windows both runs selected an *early* epoch (2/3) — unseen accuracy
  spikes while the backbone is still near-frozen, then decays as seen accuracy grows, so
  HM@1-based selection favours undertrained checkpoints. Report the final-epoch model as well.

## Layout

```
configs/baseline2_initial.yaml   all hyperparameters (initial config)
configs/baseline2_r1.yaml        recipe-tuned config (MixUp/CutMix + EMA + RE + 30 ep)
scripts/prepare_cache.py         pre-resize images to 256 px short side (run once)
scripts/make_results_notebook.py (re)builds + executes results_summary.ipynb
src/train.py                     training
src/evaluate.py                  full evaluation of a checkpoint (--tta, --tune-temp)
src/ema.py  src/mixup.py         EMA weights; multi-task MixUp/CutMix
app/app.py                       user interface (Gradio)
baseline2.ipynb                  training log + results notebook (v1, Mac)
results_summary.ipynb            all runs vs assignment metrics (auto-generated)
src/model.py  src/data.py  src/engine.py  src/metrics.py
results/<run>/                   committed results (v1, r0_win, r1, tuning runs b2_r1_*; final: b2_r1_e15_selseen)
runs/<run_name>/                 local runs: config.yaml, history.csv, best.pt, last.pt, eval/
```

## Setup

Run all commands **from this `baseline2_multitask/` folder**. Paths in the config are relative to it.

macOS (Apple Silicon):
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Windows (NVIDIA GPU), in PowerShell:
```powershell
python -m venv .venv; .venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available())"   # must print True
```

Data (not in git): put the extracted dataset at `baseline2_multitask/data/DPD_Small/`, so that it contains
`DPD_Small_dataset/` and the three csv files. Then build the cache once:
```bash
python scripts/prepare_cache.py
```

## Train / evaluate

```bash
python -m src.train --config configs/baseline2_initial.yaml
python -m src.evaluate --ckpt runs/b2_convnextv2t_initial/best.pt
```

`evaluate` writes the following to `runs/<run>/eval/`:

- `summary.csv`: Top-1/Top-5 for crop, disease and composition on seen and unseen, plus HM
- `cm_seen_composition.{csv,png}`: required confusion matrix on the seen test set (323 classes)
- `cm_seen_crop.{csv,png}` and `cm_seen_disease.csv`
- `unseen_per_class.csv`: accuracy for each of the 10 unseen compositions

## Notebook (training log + results)

`baseline2.ipynb` (this folder) records the training process and shows the results:
dataset overview, config, training curves from `history.csv`, a fresh evaluation of `best.pt`
(about 1.5 min on MPS), confusion matrices, unseen-composition error analysis and example
predictions. It loads the logged run by default. Set `RUN_TRAINING = True` in section 3 to retrain.
Open it with the `.venv` kernel, or re-run it headless:

```bash
python -m jupyter nbconvert --to notebook --execute --inplace baseline2.ipynb
```

## User interface (assignment Section 4)

```bash
pip install gradio
python -m app.app
```

Then open the URL it prints (default http://localhost:7860, or the next free port). The page has:

- **Model selector:**
  - A dropdown lists every `*.pt` under `runs/`. `best.pt` entries show their HM@1.
  - Below it, the selected model's backbone, epoch and test metrics are shown.
  - Selecting a model re-predicts the current image. A model loads on first selection (a progress
    bar shows while its training images are indexed); after that, switching is instant.
  - **🔄 Refresh list** picks up checkpoints trained after the UI was started.
  - Options:
    - `--default <path>`: model selected at startup
    - `--ckpt <path>`: add a checkpoint outside `runs/`; can be repeated
    - `--runs-dir <dir>`: folder scanned for checkpoints
- **Input:** upload or drag in a leaf photo, or click one of the 8 example test images.
  Four examples come from seen compositions and four from unseen ones.
- **Output:**
  - Top-5 crop–disease classes with probabilities. Combinations that never occur in training
    are tagged `[unseen combination]`.
  - Crop Top-3 and disease Top-3.
  - A warning when confidence is below 30%.
- **Matching training images:**
  - The 8 nearest training images in the model's feature space (cosine similarity).
  - 8 training examples of the predicted class. If the predicted class is an unseen
    combination, it shows training images of the same crop and of the same disease instead.

On first start, features for the 8000 training images are computed and cached as
`<ckpt>_train_feats.npy`, which takes about 2 min on Mac. After that, startup takes a few seconds
and one prediction takes under 0.1 s.

The selector supports checkpoints saved by `src/train.py`: a two-head `MultiTaskNet` with any
timm backbone, so tuned Baseline 2 runs (v2, …) work directly. A model with a different
architecture (e.g. the group's proposed approach) needs a small loader class in `app/app.py`
that provides the same `__call__` outputs.

## Initial results (Mac M1 Pro, `configs/baseline2_initial.yaml`, best epoch 11 by HM@1)

| split | crop top1/top5 | disease top1/top5 | composition top1/top5 |
|---|---|---|---|
| seen   | 91.60 / 97.50 | 73.35 / 91.75 | 71.80 / 90.65 |
| unseen | 71.62 / 88.19 | 13.54 / 27.90 |  6.35 / 25.90 |
| **HM** |  |  | **11.67 / 40.29** |

Training took about 8 min per epoch on MPS (~2 h total).

Observations useful for tuning:

- The bottleneck is the **disease head on unseen images**. Crop is still 72% accurate there.
- When the crop is right, the disease head mostly predicts a disease that co-occurred with that
  crop in training: corn 100%, tomato 94% of predictions (e.g. tomato_early_blight is predicted
  as late_blight or septoria). So the disease head relies on crop appearance and does not learn
  crop-independent symptom features.
- The unseen metrics swing a lot between epochs (HM@1 between 0.09 and 0.12 after epoch 4).
  Seen accuracy plateaus around epoch 9.

## Recipe-tuned results (Windows / RTX 4060, R0 vs R1)

All rows below are with `--tta --tune-temp` evaluation (hflip TTA + per-head temperature for
the composition score). "best" = checkpoint selected by HM@1 during training; "final" = last
epoch. Full numbers: `results_summary.ipynb` / `results/*/eval/`.

| model | seen comp@1 | unseen comp@1 | HM@1 | HM@5 |
|---|---|---|---|---|
| v1 (Mac), raw composition score | 71.80 | 6.35 | 11.67 | 40.29 |
| v1 + TTA + tuned T (no retraining) | 72.55 | 6.63 | 12.15 | 38.34 |
| R0 initial cfg, best @ep2 | 56.40 | 9.46 | 16.20 | 48.51 |
| R0 initial cfg, final @ep15 | 72.15 | 5.66 | 10.50 | 41.24 |
| **R1 recipe, best @ep3** | 60.30 | **10.29** | **17.58** | **55.15** |
| R1 recipe, final @ep30 | 72.10 | 2.83 | 5.45 | 37.29 |

The final reported model is not in this table: R1, 15 epochs, epoch 12 selected by seen
composition Top-1, raw scores: 72.35 / 3.87 / 7.34 / 40.90 (`results/b2_r1_e15_selseen/`).

What we learned (report material):

- **MixUp/CutMix + calibration lifts unseen transfer**: unseen comp@1 6.35 → 10.29 and
  comp@5 25.90 → 40.88 on the best R1 checkpoint; HM@1 11.67 → 17.58 (+51% relative).
- **The disease head stays overconfident**: the tuned temperature always flattens disease
  (T_d 2.6–3.5) and sharpens crop (T_c 0.3) — the composition score should trust the crop head.
- **Unseen accuracy decays with training** (R0: 8.15→4.97, R1: 8.01→2.76 unseen comp@1 from
  best-epoch to final): the crop↔disease co-occurrence shortcut consolidates as the model fits
  the seen classes. MixUp slows this down (R1 holds unseen longer and reaches higher seen at the
  same time) but does not remove it. Early stopping / EMA + tuned inference is the practical
  combination; a fully general solution is exactly what the proposed approach (member C) should
  address.
- **HM@1 checkpoint selection chases noise**: it picked epoch 2/3 (backbone nearly frozen,
  seen only ~56–60%) on both Windows runs. EMA stabilises the per-epoch unseen metrics but the
  selection metric itself remains the problem — report both best and final checkpoints.

## Hyperparameter tuning (handoff)

No code changes are needed. Either copy the config, or override keys on the command line, and
give every experiment its own `run_name`:

```bash
python -m src.train --config configs/baseline2_initial.yaml run_name=b2_lr5e-4 train.lr=5e-4
python -m src.train --config configs/baseline2_initial.yaml run_name=b2_lam_d2 loss.lambda_disease=2.0
```

Main knobs: `train.lr`, `train.backbone_lr_mult`, `train.epochs`, `train.warmup_frozen_epochs`,
`train.weight_decay`, `loss.lambda_crop/lambda_disease`, `loss.label_smoothing`,
`augment.*`, `model.drop_rate`, `model.drop_path_rate`, `data.img_size`, `data.batch_size`,
plus the R1 recipe keys `train.mixup_alpha`, `train.cutmix_prob`, `train.ema_decay`,
`augment.random_erasing` (all default off).

Each run's `history.csv` has per-epoch metrics, so runs can be compared directly.

## Mac vs Windows notes

- **Device / precision are automatic** (`device: auto`, `amp: auto`). On Mac the code uses MPS
  with fp32. On Windows with an NVIDIA GPU it uses CUDA with fp16 mixed precision, which is
  faster and can afford a larger batch.
- **Results are not bit-identical across machines.** Hardware, precision and batch size all
  change the numbers slightly, even with the same seed. Before tuning, **re-run the initial
  config on the Windows machine** and use that run as the reference point. Compare tuned runs
  against it, not against the Mac numbers.
- If you change `data.batch_size`, scale `train.lr` roughly in proportion (e.g. bs 64 → lr 2e-3).
- Windows DataLoader workers are capped at 4 automatically. If you get errors about worker
  processes, set `data.num_workers=0`.
- **16 GB RAM with no page file** (the tuning machine): run training with `data.num_workers=2`
  and do not run evaluations/notebooks at the same time, or DLL loading fails with
  `WinError 1455` ("the paging file is too small for this operation to be completed"). With
  workers=2 a full run stays comfortably inside memory.
- **RTX 4060 Laptop 8 GB**: batch 48 works but hits the power cap (~83 W, ~85 °C) and runs
  ~5× slower per epoch than batch 32 (2.2 s/it vs 3.5 it/s). Batch 32 is the sweet spot;
  batch 64 OOMs with the display using ~1.4 GB of VRAM.
- Checkpoints (`.pt`) load on either OS (`map_location="cpu"`). They can be shared directly.
- The dataset has 0 case-only name collisions. Some file names contain spaces and parentheses;
  that is fine on Windows.
