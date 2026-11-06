"""Full evaluation of a trained checkpoint: Top-1/Top-5, harmonic mean, confusion matrices.

    python -m src.evaluate --ckpt runs/b2_convnextv2t_initial/best.pt

Outputs go to <run_dir>/eval/ next to the checkpoint.
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from .data import label_space
from .engine import evaluate
from .metrics import confusion_matrix
from .model import MultiTaskNet
from .train import build_loaders
from .utils import get_device, use_amp


def plot_cm(cm, labels, title, path, normalize=True):
    m = cm.astype(float)
    if normalize:
        m = m / np.maximum(m.sum(axis=1, keepdims=True), 1)
    n = len(labels)
    size = max(8, n * 0.18)
    fig, ax = plt.subplots(figsize=(size, size))
    im = ax.imshow(m, cmap="Blues", vmin=0, vmax=1 if normalize else None)
    ax.set_title(title)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    if n <= 80:
        ax.set_xticks(range(n), labels, rotation=90, fontsize=6)
        ax.set_yticks(range(n), labels, fontsize=6)
    fig.colorbar(im, ax=ax, fraction=0.03)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    device = get_device(args.device)
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    amp = use_amp(cfg.get("amp", "auto"), device)
    out_dir = os.path.join(os.path.dirname(args.ckpt), "eval")
    os.makedirs(out_dir, exist_ok=True)

    comps, crop_names, disease_names = label_space(cfg["data"]["root"])
    comp_ids = torch.tensor(comps.index.values)
    comp_crop = torch.tensor(comps["crop"].values, device=device)
    comp_disease = torch.tensor(comps["disease"].values, device=device)

    m = cfg["model"]
    model = MultiTaskNet(m["backbone"], len(crop_names), len(disease_names), pretrained=False,
                         drop_rate=m["drop_rate"], drop_path_rate=m["drop_path_rate"])
    model.load_state_dict(ckpt["model"])
    model.to(device)
    dcfg = model.backbone.pretrained_cfg
    _, val_loaders, _ = build_loaders(cfg, dcfg["mean"], dcfg["std"])

    metrics, preds = evaluate(model, val_loaders, device, comp_crop, comp_disease, comp_ids, amp)
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump({"checkpoint": args.ckpt, "epoch": ckpt.get("epoch"), **metrics}, f, indent=2)

    # summary table (report-ready)
    rows = []
    for split in ("seen", "unseen"):
        for task in ("crop", "disease", "comp"):
            rows.append({"split": split, "task": task,
                         "top1": metrics[f"{split}/{task}_top1"], "top5": metrics[f"{split}/{task}_top5"]})
    rows.append({"split": "HM(seen,unseen)", "task": "comp",
                 "top1": metrics["hm_top1"], "top5": metrics["hm_top5"]})
    summary = pd.DataFrame(rows)
    summary.to_csv(os.path.join(out_dir, "summary.csv"), index=False)
    print(summary.to_string(index=False, float_format=lambda v: f"{v * 100:.2f}"))

    # confusion matrices on the seen test set
    p = preds["seen"]
    seen_comp_ids = comps.index[~comps["unseen"]].values
    comp_pred = comp_ids[p["comp_logits"].argmax(1)].numpy()
    cm = confusion_matrix(p["comp"].numpy(), comp_pred, seen_comp_ids)
    comp_labels = comps.loc[seen_comp_ids, "comp_name"].values
    pd.DataFrame(cm, index=comp_labels, columns=comp_labels).to_csv(
        os.path.join(out_dir, "cm_seen_composition.csv"))
    plot_cm(cm, comp_labels, "Seen test — crop-disease composition (row-normalised)",
            os.path.join(out_dir, "cm_seen_composition.png"))

    crop_pred = p["crop_logits"].argmax(1).numpy()
    cm_crop = confusion_matrix(p["crop"].numpy(), crop_pred, crop_names.index.values)
    pd.DataFrame(cm_crop, index=crop_names.values, columns=crop_names.values).to_csv(
        os.path.join(out_dir, "cm_seen_crop.csv"))
    plot_cm(cm_crop, crop_names.values, "Seen test — crop (row-normalised)",
            os.path.join(out_dir, "cm_seen_crop.png"))

    dis_pred = p["disease_logits"].argmax(1).numpy()
    cm_dis = confusion_matrix(p["disease"].numpy(), dis_pred, disease_names.index.values)
    pd.DataFrame(cm_dis, index=disease_names.values, columns=disease_names.values).to_csv(
        os.path.join(out_dir, "cm_seen_disease.csv"))

    # per-composition accuracy for unseen classes (which unseen combos transfer)
    u = preds["unseen"]
    u_pred = comp_ids[u["comp_logits"].argmax(1)].numpy()
    u_true = u["comp"].numpy()
    per = [{"comp": c, "name": comps.loc[c, "comp_name"], "n": int((u_true == c).sum()),
            "top1": float((u_pred[u_true == c] == c).mean())} for c in np.unique(u_true)]
    pd.DataFrame(per).to_csv(os.path.join(out_dir, "unseen_per_class.csv"), index=False)
    print(f"saved -> {out_dir}")


if __name__ == "__main__":
    main()
