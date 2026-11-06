# Proposed new approach — semantic composition embedding (vision-language)

Every crop–disease composition is a vector built from **text** (a frozen CLIP encoding of the crop
name plus visual descriptions of the disease), and an image is classified by the closest composition
vector. An unseen composition gets its vector from the text of its two parts, so it can be predicted
without any image of it. A bias on the unseen compositions, chosen on a pseudo-unseen split of the
training set, balances seen and unseen accuracy.

**Everything is in [`vl.ipynb`](vl.ipynb)** (executed): data, text vectors, model, training, evaluation,
confusion matrices, unseen-composition analysis, development history and robustness. It contains all
the code and runs from top to bottom.

## Results (final version v4a.2, test set)

| | seen comp@1 | seen comp@5 | unseen comp@1 | unseen comp@5 | HM@1 | HM@5 | AUC@1 |
|---|---|---|---|---|---|---|---|
| without the unseen bias (b = 0) | 68.7 | 89.6 | 13.7 | 62.9 | 22.9 | 73.9 | 54.4 |
| **with b = 3.68 (chosen on training data)** | 61.0 | 86.1 | **74.9** | **96.7** | **67.2** | **91.1** | 54.4 |

9 of the 10 unseen compositions reach 58–91 % Top-1. AUC@1 is the area under the seen-vs-unseen
curve as b is swept; it does not depend on b. One seed; the best epoch is selected on the test set
(team protocol).

## Run

1. `pip install -r requirements.txt` (on Windows with an NVIDIA GPU, install torch / torchvision from
   the CUDA index first).
2. Put the dataset at `data/DPD_Small/` inside this folder (the three CSVs and `DPD_Small_dataset/`).
3. Open `vl.ipynb` and run all cells from this folder.
   - `BUILD_CACHE = True` (section 2) builds a resized image cache once; training is much faster with it.
   - `RUN_TRAINING = None` (section 5) trains what is missing: a proxy run that chooses b (~1.5 h on an
     M1 Pro), then the main run (~2 h). To skip training, download `vl_v4a.2_best.pt` from the
     [vl-v4a.2 release](https://github.com/Feiyu-L1/COS30082-Group-12/releases/tag/vl-v4a.2) and save it
     as `runs/vl_v4a.2_unseen_bias/best.pt`.

**User interface:** `python app/app.py` (Gradio) loads `runs/vl_v4a.2_unseen_bias/best.pt`. Upload a leaf
image to see the Top-5 crop–disease classes (unseen ones tagged), the crop and disease Top-3, the most
similar training images and training examples of the predicted class.

## Folder

| path | content |
|---|---|
| `vl.ipynb` | the method: all code and results |
| `app/app.py` | user interface (self-contained, same model definition as the notebook) |
| `inputs/text_emb/` | pre-computed CLIP text vectors (so CLIP is not needed to train) |
| `inputs/vl_descriptions.json`, `inputs/vl_descriptions_extra.json` | disease names and visual descriptions behind the vectors |
| `inputs/pseudo_split/` | pseudo-unseen split of the training set, used to choose b (no test data) |
| `results/` | results of every version (`<version>/`: history, best metrics, config, calibration) and of the robustness test |
| `reference/` | not needed to run the notebook: the code that produced the input files, the earlier versions and the robustness test (see `reference/README.md`) |
