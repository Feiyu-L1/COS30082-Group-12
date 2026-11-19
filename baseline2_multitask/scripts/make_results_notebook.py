"""Build and execute results_summary.ipynb — the assignment-required metrics dashboard.

Shows, for every run found under runs/ (plus the committed results/v1 Mac reference):
  1. Top-1 / Top-5 accuracy tables (crop / disease / composition x seen / unseen)
  2. Harmonic mean of seen vs unseen composition accuracy (incl. TTA/temperature-tuned)
  3. Training curves (HM@1, seen / unseen comp@1 per epoch; EMA curves when present)
  4. The required confusion matrix on the seen test set (full PNG + top-confusion pairs)
  5. Per-class accuracy of the 10 unseen compositions
  6. A compact report-ready summary table

    python scripts/make_results_notebook.py
"""
import os

import nbformat
from nbclient import NotebookClient

MD, CODE = "markdown", "code"

cells = []

cells.append((MD, """# Baseline 2 — Results Summary (assignment-required metrics)

**COS30082 · Unseen Plant Disease Identification · Baseline 2 (multi-task CNN, ConvNeXtV2-Tiny backbone)**

Everything the assignment requires (§3.3 System Evaluation) is in this notebook:

| Requirement | Section |
|---|---|
| Top-1 / Top-5 accuracy | §1 |
| Harmonic mean (between seen and unseen comp accuracy) | §2 |
| Confusion matrix (seen test set) | §4 |

Model variants: **v1 (Mac)** = initial result from a teammate's M1 Pro (committed to git);
**v1+TTA+T** = the same checkpoint with horizontal-flip TTA and per-head temperature calibration
(no retraining); **initial_win (R0)** = the initial config re-run on Windows/RTX 4060 as the
fair reference; **r1** = recipe-tuned version (MixUp/CutMix + EMA + RandomErasing + 30 epochs).
"""))

cells.append((CODE, """import glob, json, os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Image, display
from matplotlib.image import imread

def discover(pattern):
    out = {}
    for p in sorted(glob.glob(pattern)):
        run_dir = os.path.dirname(os.path.dirname(p))
        name = os.path.basename(run_dir)
        try:
            m = json.load(open(p, encoding="utf-8"))
        except Exception:
            continue
        out[name] = {"dir": run_dir, "metrics": m,
                     "history": os.path.join(run_dir, "history.csv")}
    return out

runs = {**discover(os.path.join("results", "*", "eval", "metrics.json")),   # committed (Mac)
        **discover(os.path.join("runs", "*", "eval", "metrics.json"))}      # local runs

LABEL = {"v1": "v1 (Mac, initial)", "b2_convnextv2t_initial": "v1 + TTA + tuned T (no retrain)",
         "b2_convnextv2t_initial_win": "R0: initial cfg (Win), best ckpt @ep2",
         "b2_convnextv2t_initial_win_last": "R0: initial cfg (Win), final epoch 15",
         "b2_convnextv2t_r1": "R1: recipe (Win), best ckpt @ep3",
         "b2_convnextv2t_r1_last": "R1: recipe (Win), final epoch 30",
         "b2_r1_lamd2": "R1 + lambda_disease=2.0",
         "b2_r1_mx01": "R1 + mixup_alpha=0.1",
         "b2_r1_mx04": "R1 + mixup_alpha=0.4",
         "b2_r1_selhm5": "R1, select ckpt by HM@5",
         "b2_r1_ema85": "R1 + ema_decay=0.9985",
         "b2_r1_ema995": "R1 + ema_decay=0.9995",
         "b2_r1_ls005": "R1 + label_smoothing=0.05",
         "b2_r1_ls015": "R1 + label_smoothing=0.15",
         "b2_r1_blr005": "R1 + backbone_lr_mult=0.05",
         "b2_r1_blr02": "R1 + backbone_lr_mult=0.2",
         "b2_r1_e15": "R1 recipe, 15-epoch rerun (ep5)",
         "b2_r1_e15_selseen": "R1 15-ep, ckpt by SEEN top-1 (ep12)"}
def label(name):
    return LABEL.get(name, name)

print(f"{len(runs)} run(s) with eval results:")
for n, r in runs.items():
    ep = r["metrics"].get("epoch", "?")
    sel = r["metrics"].get("selection", "")
    tta = " TTA" if r["metrics"].get("tta") else ""
    print(f"  - {label(n):45s} epoch {ep} {sel}{tta}")"""))

cells.append((MD, "## 1. Top-1 / Top-5 accuracy (required)\nTop-1 / Top-5 of the three tasks on the seen / unseen test sets for every run. `comp(T)` is the composition prediction after temperature calibration."))
cells.append((CODE, """rows = []
for n, r in runs.items():
    m = r["metrics"]
    for split in ("seen", "unseen"):
        for task in ("crop", "disease", "comp"):
            k1, k5 = f"{split}/{task}_top1", f"{split}/{task}_top5"
            if k1 in m:
                rows.append({"model": label(n), "split": split, "task": task,
                             "top1": 100*m[k1], "top5": 100*m[k5]})
        k1, k5 = f"tuned/{split}/comp_top1", f"tuned/{split}/comp_top5"
        if k1 in m:
            rows.append({"model": label(n), "split": split, "task": "comp(T)",
                         "top1": 100*m[k1], "top5": 100*m[k5]})
df = pd.DataFrame(rows)
df.style.format({"top1": "{:.2f}", "top5": "{:.2f}"}).hide(axis="index")"""))

cells.append((MD, "## 2. Harmonic mean of seen vs unseen composition accuracy (required)"))
cells.append((CODE, """rows = []
for n, r in runs.items():
    m = r["metrics"]
    row = {"model": label(n)}
    if "hm_top1" in m:
        row.update({"HM@1": 100*m["hm_top1"], "HM@5": 100*m["hm_top5"]})
    if "tuned/hm_top1" in m:
        row.update({"HM@1 (tuned T)": 100*m["tuned/hm_top1"], "HM@5 (tuned T)": 100*m["tuned/hm_top5"]})
    if len(row) > 1:
        rows.append(row)
hm = pd.DataFrame(rows).set_index("model")
hm.round(2)"""))

cells.append((CODE, """ax = hm[["HM@1", "HM@1 (tuned T)"]].dropna(how="all").plot.bar(rot=15, figsize=(7, 3),
        color=["#4C72B0", "#DD8452"], ylabel="HM top-1 (%)", title="Harmonic mean (higher = better)")
for c in ax.containers:
    ax.bar_label(c, fmt="%.2f", fontsize=8)
ax.legend(loc="lower right", fontsize=8); plt.tight_layout(); plt.show()"""))

cells.append((MD, "## 3. Training curves (validation metrics per epoch)"))
cells.append((CODE, """hist_runs = {n: r for n, r in runs.items() if os.path.exists(r["history"])}
fig, axes = plt.subplots(1, 3, figsize=(14, 3.2))
for n, r in hist_runs.items():
    h = pd.read_csv(r["history"])
    style = "--" if "(Mac)" in label(n) else "-"
    axes[0].plot(h.epoch, 100*h.hm_top1, style, label=label(n))
    axes[1].plot(h.epoch, 100*h["seen/comp_top1"], style, label=label(n))
    axes[2].plot(h.epoch, 100*h["unseen/comp_top1"], style, label=label(n))
    if "ema/hm_top1" in h:
        axes[0].plot(h.epoch, 100*h["ema/hm_top1"], ":", alpha=.8, label=label(n)+" (EMA)")
    b = h.hm_top1.idxmax()
    axes[0].scatter(h.epoch[b], 100*h.hm_top1[b], marker="*", s=70, zorder=5,
                    color=axes[0].lines[-1].get_color())
for ax, t in zip(axes, ["HM@1", "seen comp@1", "unseen comp@1"]):
    ax.set_title(t); ax.set_xlabel("epoch"); ax.grid(alpha=.25)
axes[0].legend(fontsize=7); plt.tight_layout(); plt.show()"""))

cells.append((MD, """## 4. Confusion matrix (seen test set, required)

Full 323×323 row-normalised confusion matrices (PNG; the original files live in each run's
`eval/cm_seen_composition.png`), followed by the top-25 most frequent confusion pairs."""))
cells.append((CODE, """for n, r in runs.items():
    png = os.path.join(r["dir"], "eval", "cm_seen_composition.png")
    if not os.path.exists(png):
        continue
    print(f"### {label(n)}")
    display(Image(filename=png, width=520))"""))
cells.append((CODE, """frames = []
for n, r in runs.items():
    f = os.path.join(r["dir"], "eval", "cm_seen_composition.csv")
    if not os.path.exists(f):
        continue
    cm = pd.read_csv(f, index_col=0)
    cm = cm / np.maximum(cm.sum(axis=1).to_numpy()[:, None], 1)
    pairs = (cm.stack().reset_index()                # true -> pred rate
              .query("level_0 != level_1 and index > 0")  # exclude diagonal & zero
              .sort_values(0, ascending=False).head(25))
    pairs.columns = ["true", "pred", "rate"]
    pairs.insert(0, "model", label(n))
    frames.append(pairs)
if frames:
    top = pd.concat(frames)
    top["rate"] = (100*top["rate"]).round(1)
    top.sort_values("rate", ascending=False).head(25).style.hide(axis="index")"""))

cells.append((MD, "## 5. Per-class accuracy of the 10 unseen compositions"))
cells.append((CODE, """frames = []
for n, r in runs.items():
    f = os.path.join(r["dir"], "eval", "unseen_per_class.csv")
    if not os.path.exists(f):
        continue
    d = pd.read_csv(f).set_index("name")
    s = (100*d["top1"]).round(1)
    s.name = label(n)
    frames.append(pd.concat([d["n"], s], axis=1))
if frames:
    tbl = pd.concat(frames, axis=1)
    print("Each cell = (top-1) accuracy % (n = number of test images of this class)")
    display(tbl.sort_index().style.format(precision=1))
else:
    print("no unseen_per_class.csv found")"""))

cells.append((MD, "## 6. Report-ready summary table (comp = crop×disease composition prediction)"))
cells.append((CODE, """rows = []
for n, r in runs.items():
    m = r["metrics"]
    row = {"model": label(n)}
    for tag, pre in (("", ""), ("tuned/", "(tuned T) ")):
        if f"{tag}hm_top1" in m:
            row[f"seen comp@1{pre}"] = round(100*m[f"{tag}seen/comp_top1"], 2)
            row[f"seen comp@5{pre}"] = round(100*m[f"{tag}seen/comp_top5"], 2)
            row[f"unseen comp@1{pre}"] = round(100*m[f"{tag}unseen/comp_top1"], 2)
            row[f"unseen comp@5{pre}"] = round(100*m[f"{tag}unseen/comp_top5"], 2)
            row[f"HM@1{pre}"] = round(100*m[f"{tag}hm_top1"], 2)
            row[f"HM@5{pre}"] = round(100*m[f"{tag}hm_top5"], 2)
    rows.append(row)
summary = pd.DataFrame(rows).set_index("model")
print("Assignment requirements: Top-1/Top-5 + HM + seen confusion matrix (§4)")
summary"""))


def main():
    nb = nbformat.v4.new_notebook(metadata={
        "kernelspec": {"name": "python3", "language": "python", "display_name": "Python 3"},
        "language_info": {"name": "python"}})
    for kind, src in cells:
        nb.cells.append(nbformat.v4.new_markdown_cell(src) if kind == MD
                        else nbformat.v4.new_code_cell(src))
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "results_summary.ipynb")
    nbformat.write(nb, path)
    print(f"wrote {path}, executing ...")
    client = NotebookClient(nb, timeout=900, kernel_name="python3",
                            resources={"metadata": {"path": os.path.dirname(path)}})
    client.execute()
    nbformat.write(nb, path)
    print(f"executed OK -> {path}")


if __name__ == "__main__":
    main()
