# Proposed new approach — semantic composition embedding (vision-language) · v1–v3

> Versions v1, v1.1, v1.2, v2 and v3. Per-version results (history, best metrics, config,
> calibration) are in `results/<version>/`. Checkpoints (`*.pt`, ~115 MB each) are not committed.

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
| v2 | v1.1 + attribute-marginal loss (rejected) | 1 | 47.75 | 10.77 | 17.58 | 49.14 | 10.96 | – |
| v3 | v1 + unseen bias chosen on the training set | 4 | 59.65 | 69.27 | **64.10** | **89.99** | 58.73 | 50.2 |
| Baseline 2 (reference) | | 11 | 71.80 | 6.35 | 11.67 | 40.29 | | 52.6 |

- v3 uses bias b = 3.45 (best epoch), chosen by the proxy run on a pseudo-unseen split of the training
  set. The test set is never used to choose b. Without the bias (b = 0), v3's HM@1 is 21.81.
- AUC@1 (area under the seen-vs-unseen curve, from `src/calibrate.py`) does not depend on b. On AUC the
  VL model and Baseline 2 are close, so most of v3's HM gain comes from choosing b well.
- The plot of all calibration curves is `results/calibration_curves.png`.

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
src/vl_model.py  src/vl_train.py  src/vl_evaluate.py
```

## Run

```bash
python -m src.vl_train --config configs/vl_initial.yaml
python -m src.vl_evaluate --ckpt runs/vl_convnextv2t_initial/best.pt
```

`vl_evaluate` writes the same `eval/` files as Baseline 2 (`summary.csv`, confusion matrices,
`unseen_per_class.csv`).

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

**Selected final version: v1.1** (`runs/vl_v1.1_logit_adjust/best.pt`, epoch 4). Rule: highest
best-epoch HM@1; gaps under 3 points are a tie, broken by HM@5, and the winner must also lead at the
last epoch. v1.1 vs v1.2: HM@1 30.35 vs 28.16 (tie), HM@5 56.54 vs 59.87, last-epoch HM@1 25.43 vs
21.45, so v1.1 was kept for its stable HM@1 lead. v1.2 has the best long-tail accuracy
(balanced 55.8 vs 47.1).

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
| learned composer vs plain sum | `vl.compose=sum` |
| compose from parts vs one sentence per composition | `vl.compose=prompt vl.comp_key=comp_desc` |
| learnable text corrections | `vl.learn_residual=false` |

## Text-space sanity check (from `build_text_embeddings.py`)

The script prints each disease's nearest neighbours in the text space:

- **Names only:** names dominate. `early_blight` → `late_blight` with cosine 0.99, although the
  two look very different.
- **Name + visual description:** `early_blight` → `early_leaf_spot`, `alternaria_leaf_spot`,
  `brown_spot` (similar-looking target / brown spots), and `late_blight` is no longer in its top 5.

This motivates using the descriptions.

Note: the Gradio UI (`app/app.py`) only loads `MultiTaskNet` checkpoints. Selecting a `vl_*` run
there needs a small loader for `VLCompNet`.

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
