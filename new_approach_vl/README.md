# Proposed new approach — semantic composition embedding (vision-language)

Every crop–disease composition is a vector built from **text**: a frozen CLIP encoding of the crop name
plus the mean of three visual descriptions of the disease. An image goes through a ConvNeXt V2-Tiny
backbone and a linear projection into the same space and is classified by the closest composition
vector (cosine similarity). An unseen composition gets its vector from the text of its two parts, so
it can be scored although no image of it was seen in training. All 333 compositions (323 seen + 10
unseen) are scored the same way; no score adjustment is applied at test time.

**Everything is in [`vl.ipynb`](vl.ipynb)** (executed): data, model, training, evaluation, confusion
matrices, unseen-composition analysis, example predictions and robustness. It contains all the code
and runs from top to bottom, locally or on Google Colab.

## Results (final version v4a.2, test set)

| | crop@1 | disease@1 | composition@1 | composition@5 |
|---|---|---|---|---|
| seen | 92.2 | 73.5 | 71.7 | 89.2 |
| unseen | 75.1 | 21.9 | 16.4 | 58.6 |
| **HM (seen, unseen)** | | | **26.7** | **70.8** |

Training: 15 epochs, cross-entropy over the 323 seen compositions. Checkpoint: the epoch with the best
seen composition Top-1 on the seen test set (the team's validation set) is kept — epoch 15 in this
run. The unseen test set is never used to choose. The table and the checkpoint are from seed 42,
trained on an Apple M1 Pro.

Over three seeds (42, 0, 1) with the same settings (mean ± standard deviation):

| seen composition@1 | unseen composition@1 | HM@1 | unseen composition@5 |
|---|---|---|---|
| 72.0 ± 0.3 | 16.3 ± 0.5 | 26.6 ± 0.7 | 56.7 ± 2.7 |

## Run

1. `pip install -r requirements.txt` (on Windows with an NVIDIA GPU, install torch / torchvision from
   the CUDA index first).
2. Put the dataset at `data/DPD_Small/` inside this folder (the three CSVs and `DPD_Small_dataset/`).
   On first run the notebook builds a resized image cache in `data/cache_256/`.
3. Open `vl.ipynb` and run all cells from this folder.
   - `RUN_TRAINING = None` (section 4) trains only if `runs/vl_v4a.2_bestseen/best.pt` is missing
     (about 1.9 h on an M1 Pro). To skip training, download `vl_v4a.2_best.pt` from the GitHub release
     [vl-v4a.2-final](https://github.com/Feiyu-L1/COS30082-Group-12/releases/tag/vl-v4a.2-final) and
     save it as `runs/vl_v4a.2_bestseen/best.pt`.
   - On Colab, follow the instructions at the top of the notebook.
4. Optional web demo (Gradio): `python app/app.py` from this folder, after the checkpoint is in place.
   Upload a leaf image to see the Top-5 crop–disease compositions and the most similar training images.
   Crop and disease are shown in green when right and red when wrong (for test images), and every
   composition is tagged seen or unseen. A second tab compares all four models on the same image; give
   the other checkpoints with `--b1-crop`, `--b1-disease`, `--b2` and `--alt` (see `python app/app.py -h`).
   By default they are read from `checkpoints/` in this folder:

   | model | default path | download from release |
   |---|---|---|
   | Baseline 1 | `checkpoints/b1/crop_model.pth`, `checkpoints/b1/disease_model.pth` | [b1-final](https://github.com/Feiyu-L1/COS30082-Group-12/releases/tag/b1-final) |
   | Baseline 2 | `checkpoints/b2/best.pt` (save `b2_r1_ep12_15ep_selseen.pt` under this name) | [b2-final](https://github.com/Feiyu-L1/COS30082-Group-12/releases/tag/b2-final) |
   | Alternative approach | `checkpoints/alt/best.pt` (save `member_c_model.pt` under this name) | [alt-final](https://github.com/Feiyu-L1/COS30082-Group-12/releases/tag/alt-final) |

   A model whose checkpoint is missing is shown as not loaded.

## Folder

| path | content |
|---|---|
| `vl.ipynb` | the method: all code and results |
| `requirements.txt` | Python packages |
| `app/app.py` | web demo (Gradio): the proposed model, plus a side-by-side comparison of all four models |
| `inputs/text_emb/ViT-B-16_openai_multi.npz` | pre-computed CLIP ViT-B/16 text vectors of the crop names and disease descriptions (so CLIP is not needed) |
| `inputs/vl_descriptions.json`, `inputs/vl_descriptions_extra.json` | the disease descriptions behind the vectors |
| `results/v4a.2_bestseen/history.csv` | per-epoch training loss and test accuracies of the final run |
| `results/v4a.2_bestseen/robustness.csv`, `robustness.png` | accuracy under 8 synthetic image shifts × 2 severities (the code is in section 10 of `vl.ipynb`; set `RUN_ROBUSTNESS = True` to recompute) |

The checkpoint (`vl_v4a.2_best.pt`, 109 MB) is too large for git and is attached to a GitHub release.
