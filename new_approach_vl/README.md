# Proposed new approach — semantic composition embedding (vision-language) · v1–v4a.2

> Versions v1, v1.1, v1.2, v2, v3, v4a, v4b, v4c, v4a.1 and v4a.2. **Final version: v4a.2.**
> Per-version results (history, best metrics, config, calibration) are in `results/<version>/`;
> v4a.1 and v4a.2 also have the full evaluation (`eval/`: Top-1/5 summary, seen confusion matrices, per-class
> unseen accuracy, robustness). Checkpoints (`*.pt`, ~115 MB each) are not committed; the final
> v4a.2 checkpoint is in the [vl-v4a.2 release](https://github.com/Feiyu-L1/COS30082-Group-12/releases/tag/vl-v4a.2)
> (`vl_v4a.2_best.pt`): save it as `runs/vl_v4a.2_unseen_bias/best.pt` to run `vl_evaluate` or the UI.
> `vl.ipynb` is executed and shows every result, figure and confusion matrix.

## Setup

Same environment and data layout as `../baseline2_multitask/` (see its README): create the venv,
`pip install -r requirements.txt`, put the dataset at `data/DPD_Small/` **inside this folder**, and
build the image cache once with `python scripts/prepare_cache.py`. Run every command from this
folder. `src/` is self-contained: it holds the shared training / evaluation code, the same as Baseline
2's, plus `vl_*.py` and `calibrate.py`.

## Results (test set; best epoch by HM@1, as for the baselines)

| version | change | best epoch | seen comp@1 | unseen comp@1 | HM@1 | HM@5 | last-epoch HM@1 | AUC@1 |
|---|---|---|---|---|---|---|---|---|
| v1 | initial method | 9 | 69.35 | 13.60 | 22.75 | 68.19 | 16.81 | 48.6 |
| v1.1 | + logit adjustment (tau 1) | 4 | 60.70 | 20.23 | 30.35 | 56.54 | 25.43 | 40.6 |
| v1.2 | logit adjustment tau 0.5 | 7 | 68.15 | 17.75 | 28.16 | 59.87 | 21.45 | 44.1 |
| v2 | v1.1 + attribute-marginal loss (rejected) | 1 | 47.75 | 10.77 | 17.58 | 49.14 | 10.96 | 33.7 |
| v3 | v1 + unseen bias chosen on the training set | 4 | 59.65 | 69.27 | 64.10 | 89.99 | 58.73 | 50.2 |
| v4a | v1, MLP composer → plain sum | 8 | 68.05 | 16.64 | 26.75 | 69.55 | 23.89 | 50.7 |
| v4b | v1, learnable text residuals off | 9 | 69.95 | 12.57 | 21.31 | 63.15 | 16.48 | 48.4 |
| v4c | v4a + residuals off | 10 | 70.45 | 16.02 | 26.11 | 66.84 | 23.70 | 50.9 |
| v4a.1 | v4a + unseen bias (v3 recipe) | 6 | 58.55 | 73.27 | 65.09 | 89.85 | 62.90 | 52.4 |
| **v4a.2** | **v4a.1, disease vectors averaged over 3 descriptions** | 6 | 60.95 | **74.93** | **67.22** | **91.06** | **63.64** | **54.4** |
| Baseline 1 final (two independent CNNs) | | – | 69.28 | 9.61 | 16.87 | 56.31 | | – |
| Baseline 2 final (R1 recipe, TTA + tuned T) | | 3 | 60.30 | 10.29 | 17.58 | 55.15 | | 47.1 |
| Baseline 2 v1 (initial, reference) | | 11 | 71.80 | 6.35 | 11.67 | 40.29 | | 52.6 |

- v3 / v4a.1 / v4a.2 use bias b = 3.45 / 3.90 / 3.68 (best epoch), chosen by a proxy run on a
  pseudo-unseen split of the training set. The test set is never used to choose b. Without the bias
  (b = 0), HM@1 is 21.81 / 22.18 / 22.90.
- **2×2 ablation (v1, v4a, v4b, v4c; judged by AUC@1):** the sum composer adds about +2.3 AUC@1 whether
  the residuals are on or off; the residuals change it by ±0.2. Single seed: ±1.5 is within noise.
- **v4a.1** beat v3 under the selection rule: HM@1 65.09 vs 64.10 (tie, < 3 points), HM@5 89.85 vs
  89.99, and it leads at the last epoch (62.90 vs 58.73).
- **v4a.2** (final) averages each disease's text vector over three visual descriptions: the original
  one plus two extra (`configs/vl_descriptions_extra.json`, written per disease, not chosen from test
  errors; vectors built by `scripts/build_multi_desc_embeddings.py`). It beats v4a.1 under the rule:
  HM@1 67.22 vs 65.09 (tie), HM@5 91.06 vs 89.85, last epoch 63.64 vs 62.90. AUC@1 rises 52.4 → 54.4,
  so the model itself is better, not only b. Its AUC@1 is 7.3 points above the final Baseline 2 (R1,
  47.1) and 1.8 above the untuned Baseline 2 v1 (52.6); AUC@5 88.5 vs 79.1 / 87.1. Per unseen class it
  helps tomato_early_blight (65.5 → 73.5 %) and hurts mango_anthracnose (84.2 → 66.3 %); single seed.
- Baseline numbers are the teammates' reported finals, copied into `baselines/` (see its README).
  The robustness test and calibration curves use Baseline 2 v1, whose checkpoint is in the v1 release;
  the R1 checkpoint is not published.
- AUC@1 (area under the seen-vs-unseen curve, from `src/calibrate.py`) does not depend on b. On AUC the
  VL model and Baseline 2 are close, so most of v3's HM gain comes from choosing b well.
- The plot of the calibration curves (Baseline 2, v1, v3, v4a–c) is `results/calibration_curves.png`.
- Seen-test confusion matrices of v4a.2 are in `results/v4a.2/eval/` (v4a.1's, with b and with b = 0,
  in `results/v4a.1/`); `results/cm_seen_crop_b2_vs_v4a1.png` compares v4a.1's crop matrix with
  Baseline 2, and `vl.ipynb` section 7 shows the same for v4a.2. With b, 383 of 2000 seen images are
  predicted as an unseen composition (154 of them were right without b; v4a.1: 467 / 183), mostly
  similar diseases of the same crop (e.g. tomato leaf spots → tomato_early_blight).

### Robustness to field-image conditions (`src/robustness.py`, `results/robustness/`)

Every test image is re-evaluated under 8 synthetic shifts at two severities (lighting: dark,
overexposed, low contrast; quality: blur, noise, JPEG; viewpoint: rotation + perspective; background:
random occlusion). No retraining; the corruption of each image is fixed, so both models see the same
images. Mean change of AUC@1 vs the clean test set (points):

| group | mild (B2 / v4a.2 / v4a.1) | strong (B2 / v4a.2 / v4a.1) |
|---|---|---|
| lighting | −0.6 / −2.0 / −1.4 | −3.2 / −4.8 / −4.3 |
| image quality | −9.7 / −7.4 / −6.6 | −26.0 / −22.0 / −20.9 |
| viewpoint | −2.2 / +0.1 / +0.3 | −3.0 / −0.9 / −1.8 |
| background (occlusion) | −2.4 / −2.6 / −3.0 | −10.4 / −9.8 / −9.1 |
| all 8 | −4.4 / −3.8 / −3.3 | −12.7 / −11.4 / −10.8 |

v4a.2 loses slightly more than v4a.1 but starts 2 points higher, so its AUC@1 under strong corruption
is still the highest (43.0 vs v4a.1 41.6 and Baseline 2 39.9).

```bash
python -m src.robustness --ckpt runs/b2_convnextv2t_initial/best.pt runs/vl_v4a.1_unseen_bias/best.pt runs/vl_v4a.2_unseen_bias/best.pt
```

Each crop–disease composition is represented by a **vector built from text**, not by a row of a
classifier. The image is projected into the same space, and the prediction is the composition
whose vector is closest (cosine similarity). An unseen composition (e.g. tomato + early blight)
gets its vector from the text of its two parts, so it can be scored without any of its images.

- **Image side (same as the baselines):** `convnextv2_tiny.fcmae_ft_in22k_in1k` → 768-d feature →
  dropout + linear projection to 512-d → L2 normalise.
- **Class side:** a **frozen** CLIP ViT-B/16 text encoder (text tower only, used once offline)
  encodes the 55 crop names and, for each of the 175 diseases, its name plus a short **visual
  symptom description** (`configs/vl_descriptions.json`). The vectors are mean-centred and
  normalised.
  - Learnable residuals (start at 0, L2-penalised) let the training images correct each crop /
    disease vector.
  - A composer `t(c, d) = normalise(c + d + MLP([c; d]))` combines them. The MLP's last layer
    starts at zero, so the composer starts as a plain sum.
- **Score / loss:** `s(x, c, d) = scale · cos(z(x), t(c, d))`, with a learnable scale (init
  1/0.07). Cross-entropy (label smoothing 0.1) is taken over the 323 seen compositions only. At
  test time all 333 compositions are ranked.
- **Crop / disease Top-k:** these come from the composition scores, as the log-sum-exp over each
  crop's or disease's compositions. This gives the same metric table as the baselines.
- **Kept identical to Baseline 2:** data, augmentation, 224 px input, transfer schedule (2 frozen
  epochs + fine-tuning at 0.1× backbone lr, cosine), AdamW, 15 epochs, batch size 32, validation
  set = test set, and selection by `hm_top1`.

## Files

```
configs/vl_initial.yaml            all hyperparameters of the proposed method (v1)
configs/vl_v1.1.yaml               v1.1 (= v1 + logit adjustment)
configs/vl_versions.yaml           version list read by vl.ipynb
configs/vl_descriptions.json       readable names + visual descriptions (check the `_check` ones)
configs/text_emb/*.npz             cached text vectors (committed; training does not need open_clip)
scripts/build_text_embeddings.py   rebuild the text vectors (needs `pip install open_clip_torch`)
configs/vl_v4a.yaml, vl_v4b.yaml, vl_v4c.yaml        2×2 ablation (composer × text residuals)
configs/vl_v4a.1_proxy.yaml, vl_v4a.1.yaml           v4a.1: proxy run, then main run
configs/vl_v4a.2_proxy.yaml, vl_v4a.2.yaml           final version (v4a.2): proxy run, then main run
configs/vl_descriptions_extra.json                  two extra visual descriptions per disease (v4a.2)
scripts/build_multi_desc_embeddings.py              builds `dis_multi` in configs/text_emb/ViT-B-16_openai_multi.npz
src/vl_model.py  src/vl_train.py  src/vl_evaluate.py
src/calibrate.py                   seen/unseen calibration curves and AUC
src/robustness.py                  corrupted-test-set evaluation (lighting, quality, viewpoint, occlusion)
```

## Run

```bash
python -m src.vl_train --config configs/vl_initial.yaml
python -m src.vl_evaluate --ckpt runs/vl_convnextv2t_initial/best.pt
```

`vl_evaluate` writes the same `eval/` files as Baseline 2 (`summary.csv`, confusion matrices,
`unseen_per_class.csv`). It applies the unseen bias stored in the checkpoint (v3, v4a.1, v4a.2);
`--unseen_bias 0` evaluates the raw model into `eval_b0/`. The composition matrix CSV has an extra
column counting seen images predicted as an unseen composition.

Only after editing `vl_descriptions.json`, or to try another CLIP model, rebuild the text vectors:
```bash
python scripts/build_text_embeddings.py                       # ViT-B-16 / openai (default)
```

## Versions

Each version changes one thing relative to its parent and has its own config and run directory, so
no run is overwritten. The list is `configs/vl_versions.yaml`; `vl.ipynb` trains the version named
by `VERSION` and compares all trained versions in section 10.

| version | config | run dir | change |
|---|---|---|---|
| v1 | `configs/vl_initial.yaml` | `runs/vl_convnextv2t_initial` | initial method |
| v1.1 | `configs/vl_v1.1.yaml` | `runs/vl_v1.1_logit_adjust` | + logit adjustment, `loss.logit_adjust_tau: 1.0` |
| v1.2 | `configs/vl_v1.2.yaml` | `runs/vl_v1.2_logit_adjust_tau0.5` | v1.1 with `loss.logit_adjust_tau: 0.5` |
| v2 | `configs/vl_v2.yaml` | `runs/vl_v2_attr_marginal` | v1.1 + attribute-marginal loss, `loss.attr_weight: 0.5` (rejected) |
| v3 | `configs/vl_v3_proxy.yaml`, then `configs/vl_v3.yaml` | `runs/vl_v3_proxy_pseudo_unseen`, `runs/vl_v3_unseen_bias` | v1 + unseen bias b chosen on a pseudo-unseen split of the training set |
| v4a | `configs/vl_v4a.yaml` | `runs/vl_v4a_sum` | v1 with `vl.compose: sum` |
| v4b | `configs/vl_v4b.yaml` | `runs/vl_v4b_no_residual` | v1 with `vl.learn_residual: false` |
| v4c | `configs/vl_v4c.yaml` | `runs/vl_v4c_sum_no_residual` | v4a with `vl.learn_residual: false` |
| v4a.1 | `configs/vl_v4a.1_proxy.yaml`, then `configs/vl_v4a.1.yaml` | `runs/vl_v4a.1_proxy_pseudo_unseen`, `runs/vl_v4a.1_unseen_bias` | v4a + the v3 unseen bias (proxy re-trained with the sum composer) |
| v4a.2 | `configs/vl_v4a.2_proxy.yaml`, then `configs/vl_v4a.2.yaml` | `runs/vl_v4a.2_proxy_pseudo_unseen`, `runs/vl_v4a.2_unseen_bias` | v4a.1 with `vl.text_emb: ..._multi.npz`, `vl.disease_key: dis_multi` (3 descriptions per disease, averaged) |

**Selected final version: v4a.2** (`runs/vl_v4a.2_unseen_bias/best.pt`, epoch 6, b = 3.68). Rule:
highest best-epoch HM@1; gaps under 3 points are a tie, broken by HM@5, and the winner must also lead
at the last epoch. v4a.2 vs v4a.1: HM@1 67.22 vs 65.09 (tie), HM@5 91.06 vs 89.85, last-epoch HM@1
63.64 vs 62.90. (Earlier picks: v4a.1, which beat v3 the same way; v1.1, before the unseen bias was
added.)

Logit adjustment (Menon et al., ICLR 2021): during training only, `tau * log(prior)` is added to
each seen composition's logit (prior = its share of the training images). The model then has to
beat frequent compositions by a larger margin, so at test time it is less biased towards them;
rare seen compositions and the unseen ones gain. Nothing is tuned on the test set.

Attribute-marginal loss (v2): the crop and disease scores are log-sum-exp marginals of the
composition scores over all 333 compositions, unseen ones included. The loss adds
`attr_weight * (CE(crop marginal) + CE(disease marginal))`, so an unseen composition gains from
images that share its crop or its disease. Only the unseen compositions' names are used, never
their images.

Unseen bias (v3): at test time a constant b is added to the 10 unseen compositions' scores. b is
chosen without the test set. `scripts/make_pseudo_split.py` holds out 10 seen compositions of the
training set as pseudo-unseen (writes `configs/pseudo_split/`). A proxy run trained on the rest
sweeps b on that split every epoch, and the main run evaluates epoch e with the proxy's b of epoch e:

```bash
python scripts/make_pseudo_split.py
python -m src.vl_train --config configs/vl_v3_proxy.yaml
python -m src.vl_train --config configs/vl_v3.yaml
```

To add a version: copy the parent's config, change one setting plus `version` and `run_name`, and
add an entry to `configs/vl_versions.yaml`.

## Ablations (one flag each; give every run its own `run_name`)

| question | override |
|---|---|
| do the visual descriptions help? | `vl.disease_key=dis_name` |
| does the text help at all? (control) | `vl.text_source=random` |
| learned composer vs plain sum (done: v4a, v4c) | `vl.compose=sum` |
| compose from parts vs one sentence per composition | `vl.compose=prompt vl.comp_key=comp_desc` |
| learnable text corrections (done: v4b, v4c) | `vl.learn_residual=false` |

## Text-space sanity check (from `build_text_embeddings.py`)

The script prints each disease's nearest neighbours in the text space:

- **Names only:** names dominate. `early_blight` → `late_blight` with cosine 0.99, although the
  two look very different.
- **Name + visual description:** `early_blight` → `early_leaf_spot`, `alternaria_leaf_spot`,
  `brown_spot` (similar-looking target / brown spots), and `late_blight` is no longer in its top 5.

This motivates using the descriptions.

## User interface (`app/app.py`)

```bash
python -m app.app --port 7861     # every checkpoint under runs/ is selectable; default: v4a.2
```

Upload a leaf image: the UI shows the Top-5 crop–disease classes (unseen ones are tagged), the crop and
disease Top-3, the most similar training images and training examples of the predicted class. It loads
both Baseline 2 (`MultiTaskNet`) and proposed-method (`VLCompNet`) checkpoints. For the proposed
method it applies the checkpoint's unseen bias b (v4a.2: 3.68), so its predictions match `vl_evaluate`
exactly (checked on 120 test images). This copy needs this folder's `src/` (it imports `vl_*.py`);
`../baseline2_multitask/app/` is the Baseline 2-only version.

## Seen/unseen calibration (any checkpoint)

Models trained only on seen compositions prefer them at test time. **Calibration** fixes this
without changing any weights: it adds one constant `b` to the scores of the 10 unseen
compositions before ranking, and `src/calibrate.py` sweeps `b`. It works for Baseline 2 and for
the proposed method, so both can be compared the same way.

```bash
python -m src.calibrate --ckpt runs/b2_convnextv2t_initial/best.pt runs/vl_convnextv2t_initial/best.pt
```

It reports three things per checkpoint:

- **b = 0:** the raw numbers.
- **AUC:** the area under the seen-vs-unseen accuracy curve. It does not depend on any single
  `b`, and it is the standard metric in generalised and compositional zero-shot work.
- **Oracle HM:** the best HM over all `b`. Here `b` is picked on the test set, so report it only
  as an upper bound.

Outputs per run are `eval/calibration.{csv,json}` and `eval/test_scores.pt` (a cache; delete it
after retraining). The joint plot goes to `runs/calibration_curves.png`.

Baseline 2 (initial run):

| | seen@1 | unseen@1 | HM@1 | AUC@1 | oracle HM@1 (seen / unseen) |
|---|---|---|---|---|---|
| b = 0 | 71.80 | 6.35 | 11.67 | 52.60 | 63.23 (61.45 / 65.12) |

Even for Baseline 2, most of the gap between seen and unseen is this bias, not an inability to
recognise the unseen compositions. Methods should therefore be compared on **AUC** as well as on
raw HM, and every model should be calibrated in the same way.
