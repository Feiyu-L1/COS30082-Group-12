# Reference code

Not needed to run `../vl.ipynb`. This folder documents **how the input files and the results were
made**: the scripts that built `../inputs/`, and the modular training code with which all versions
(v1 … v4a.2) and the robustness test were run. The notebook's code is a self-contained version of
the same method and training recipe (final version only); loading the v4a.2 checkpoint into it
reproduces the v4a.2 test results exactly.

Run every command from this folder; paths point to `../data/`, `../inputs/` and `../runs/`.

## How the input files were made

| file in `../inputs/` | made by | notes |
|---|---|---|
| `vl_descriptions.json` | written by hand | readable name + one visual description per disease |
| `vl_descriptions_extra.json` | written by hand | two more visual descriptions per disease (v4a.2); not chosen from test errors |
| `text_emb/ViT-B-16_openai.npz` | `scripts/build_text_embeddings.py` | CLIP ViT-B/16 text vectors of crop names and disease names / descriptions (needs `open_clip_torch`) |
| `text_emb/ViT-B-16_openai_multi.npz` | `scripts/build_multi_desc_embeddings.py` | the file above plus `dis_multi`: each disease averaged over its 3 descriptions |
| `pseudo_split/` | `scripts/make_pseudo_split.py` | 10 seen compositions of the **training** set held out as pseudo-unseen + 20 % pseudo-seen validation; reads no test data |

`scripts/prepare_cache.py` resizes the images to a shorter side of 256 px (`../data/cache_256/`).

## Code

| file | purpose |
|---|---|
| `src/vl_model.py` | the model, with all variants used during development (MLP / sum / prompt composer, residuals on / off) |
| `src/vl_train.py` | training of one version from its config; proxy runs sweep b, main runs apply the proxy's b |
| `src/vl_evaluate.py` | full evaluation of a checkpoint: metric tables, confusion matrices, per-class unseen accuracy |
| `src/calibrate.py` | sweep of the unseen bias b, seen-vs-unseen curves and AUC |
| `src/robustness.py` | re-evaluation under 8 synthetic field-image shifts (lighting, quality, viewpoint, occlusion) |
| `src/data.py`, `metrics.py`, `engine.py`, `config.py`, `utils.py`, `train.py`, `model.py`, `evaluate.py` | shared data loading, metrics, training-loop helpers (originally from the team's common code base) |
| `configs/vl_*.yaml` | one config per version (`*_proxy.yaml`: the proxy run that chooses b) |
| `configs/vl_versions.yaml` | the version list: parent, change and result of each version (read by the notebook) |

```bash
python -m src.vl_train --config configs/vl_v4a.2_proxy.yaml   # proxy run: chooses b per epoch
python -m src.vl_train --config configs/vl_v4a.2.yaml         # main run, evaluated with the proxy's b
python -m src.vl_evaluate --ckpt ../runs/vl_v4a.2_unseen_bias/best.pt
python -m src.calibrate --ckpt ../runs/vl_v4a.2_unseen_bias/best.pt
python -m src.robustness --ckpt ../runs/vl_v4a.1_unseen_bias/best.pt ../runs/vl_v4a.2_unseen_bias/best.pt
```

The configs stored in `../results/<version>/config.yaml` are the ones the runs used, with the paths
of the original layout (before this folder existed).
