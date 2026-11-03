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

cells.append((MD, """# Baseline 2 — 结果汇总（作业要求指标）

**COS30082 · Unseen Plant Disease Identification · Baseline 2 (multi-task CNN, ConvNeXtV2-Tiny backbone)**

作业（§3.3 System Evaluation）要求的指标，本 notebook 全部给出：

| 要求 | 对应章节 |
|---|---|
| Top-1 / Top-5 accuracy | §1 |
| Harmonic mean（seen 与 unseen comp 准确率之间） | §2 |
| Confusion matrix（seen 测试集） | §4 |

模型变体：**v1 (Mac)** = 队友 M1 Pro 上的初始结果（git 提交）；**v1+TTA+T** = 同一 checkpoint 加
水平翻转 TTA 与逐头温度校准（免训练）；**initial_win (R0)** = 同初始配置在 Windows/RTX4060 上的
参考复跑；**r1** = 训练配方升级版（MixUp/CutMix + EMA + RandomErasing + 30ep + bs64）。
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
         "b2_convnextv2t_r1_last": "R1: recipe (Win), final epoch 30"}
def label(name):
    return LABEL.get(name, name)

print(f"{len(runs)} run(s) with eval results:")
for n, r in runs.items():
    ep = r["metrics"].get("epoch", "?")
    sel = r["metrics"].get("selection", "")
    tta = " TTA" if r["metrics"].get("tta") else ""
    print(f"  - {label(n):45s} epoch {ep} {sel}{tta}")"""))

cells.append((MD, "## 1. Top-1 / Top-5 准确率（作业要求）\n各 run 在 seen / unseen 测试集上三个任务的 Top-1 / Top-5。`comp(T)` 为温度校准后的组合预测。"))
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

cells.append((MD, "## 2. Harmonic Mean（seen 与 unseen comp 准确率的调和平均，作业要求）"))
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

cells.append((MD, "## 3. 训练曲线（每个 epoch 的验证集指标）"))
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

cells.append((MD, """## 4. Confusion Matrix（seen 测试集，作业要求）

完整 323×323 行归一化混淆矩阵（PNG，原图存于各 run 的 `eval/cm_seen_composition.png`），
下面同时给出 top-25 最常见的混淆对。"""))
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

cells.append((MD, "## 5. Unseen 10 个组合的逐类准确率"))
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
    print("每格 = top-1 准确率 %（n = 该类测试图数）")
    display(tbl.sort_index().style.format(precision=1))
else:
    print("no unseen_per_class.csv found")"""))

cells.append((MD, "## 6. 报告用汇总表（comp = crop×disease 组合预测）"))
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
print("作业要求：Top-1/Top-5 + HM + seen 混淆矩阵（§4）")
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
