# Baseline 2 — Multi-task CNN (crop + disease) · v1

> **v1** = initial model (before hyperparameter tuning).
> Results: `results/v1/`. Checkpoint `best.pt` (112 MB, too big for git): download from the
> [v1 release](https://github.com/Feiyu-L1/COS30082-Group-12/releases/tag/v1) and put it at
> `runs/b2_convnextv2t_initial/best.pt` to evaluate it, start tuning from it, or use it in the UI.

A shared ConvNeXt V2-Tiny backbone (`convnextv2_tiny.fcmae_ft_in22k_in1k`, timm) with two
linear heads: crop (55 classes) and disease (175 classes).

- **Loss:** `λ_crop · CE(crop) + λ_disease · CE(disease)`, with label smoothing.
- **Composition prediction:** each of the 333 known crop–disease compositions (323 seen + 10
  unseen) is scored as `log P(crop) + log P(disease)`, and Top-N is taken over that score. This
  lets the model predict unseen combinations of crops and diseases it has seen separately.
- **Transfer learning:** the backbone is frozen for the first `warmup_frozen_epochs` (heads only).
  After that comes full fine-tuning, with backbone lr = `lr × backbone_lr_mult`, linear warmup,
  then cosine decay.
- **Validation:** the validation set is the test set (seen + unseen), as the team decided. The
  best checkpoint is selected by `hm_top1`, so test numbers are slightly optimistic. Say this in
  the report.

## Layout

```
configs/baseline2_initial.yaml   all hyperparameters (initial config)
scripts/prepare_cache.py         pre-resize images to 256 px short side (run once)
src/train.py                     training
src/evaluate.py                  full evaluation of a checkpoint
app/app.py                       user interface (Gradio)
baseline2.ipynb                  training log + results notebook
src/model.py  src/data.py  src/engine.py  src/metrics.py
runs/<run_name>/                 config.yaml, history.csv, best.pt, last.pt, eval/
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

## Hyperparameter tuning (handoff)

No code changes are needed. Either copy the config, or override keys on the command line, and
give every experiment its own `run_name`:

```bash
python -m src.train --config configs/baseline2_initial.yaml run_name=b2_lr5e-4 train.lr=5e-4
python -m src.train --config configs/baseline2_initial.yaml run_name=b2_lam_d2 loss.lambda_disease=2.0
```

Main knobs: `train.lr`, `train.backbone_lr_mult`, `train.epochs`, `train.warmup_frozen_epochs`,
`train.weight_decay`, `loss.lambda_crop/lambda_disease`, `loss.label_smoothing`,
`augment.*`, `model.drop_rate`, `model.drop_path_rate`, `data.img_size`, `data.batch_size`.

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
- Checkpoints (`.pt`) load on either OS (`map_location="cpu"`). They can be shared directly.
- The dataset has 0 case-only name collisions. Some file names contain spaces and parentheses;
  that is fine on Windows.
