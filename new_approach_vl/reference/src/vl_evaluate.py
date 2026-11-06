"""Full evaluation of a proposed-method checkpoint; same outputs as src/evaluate.py.

    python -m src.vl_evaluate --ckpt runs/vl_convnextv2t_initial/best.pt

Writes to <run_dir>/eval/: metrics.json, summary.csv, cm_seen_composition.{csv,png},
cm_seen_crop.{csv,png}, cm_seen_disease.csv, unseen_per_class.csv.

The unseen bias stored in the checkpoint (v3 / v4a.1; 0 for the others) is applied, as in training.
--unseen_bias overrides it (e.g. 0 for the raw model). The composition matrix has one extra column,
"(any unseen comp)", counting seen images predicted as an unseen composition.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import torch

from .data import label_space
from .evaluate import plot_cm
from .metrics import confusion_matrix
from .train import build_loaders
from .utils import get_device, use_amp
from .vl_train import build_model, evaluate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--unseen_bias", type=float, default=None, help="default: the checkpoint's value")
    args = ap.parse_args()

    device = get_device(args.device)
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    amp = use_amp(cfg.get("amp", "auto"), device)
    bias = float(ckpt.get("unseen_bias", 0.0) if args.unseen_bias is None else args.unseen_bias)
    out_dir = os.path.join(os.path.dirname(args.ckpt), "eval" if args.unseen_bias is None else f"eval_b{bias:g}")
    os.makedirs(out_dir, exist_ok=True)

    comps, crop_names, disease_names = label_space(cfg["data"]["root"])
    comp_ids = torch.tensor(comps.index.values)
    model = build_model(cfg, comps, pretrained=False)
    model.load_state_dict(ckpt["model"])
    model.to(device)
    dcfg = model.backbone.pretrained_cfg
    _, val_loaders, _ = build_loaders(cfg, dcfg["mean"], dcfg["std"])

    unseen_mask = torch.tensor(comps["unseen"].values)
    metrics, preds = evaluate(model, val_loaders, device, comp_ids, amp, unseen_bias=bias, unseen_mask=unseen_mask)
    print(f"unseen bias b = {bias:g}")
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump({"checkpoint": args.ckpt, "epoch": ckpt.get("epoch"), "unseen_bias": bias, **metrics}, f, indent=2)

    rows = [{"split": s, "task": t, "top1": metrics[f"{s}/{t}_top1"], "top5": metrics[f"{s}/{t}_top5"]}
            for s in ("seen", "unseen") for t in ("crop", "disease", "comp")]
    rows.append({"split": "HM(seen,unseen)", "task": "comp", "top1": metrics["hm_top1"], "top5": metrics["hm_top5"]})
    summary = pd.DataFrame(rows)
    summary.to_csv(os.path.join(out_dir, "summary.csv"), index=False)
    print(summary.to_string(index=False, float_format=lambda v: f"{v * 100:.2f}"))

    p = preds["seen"]
    seen_comp_ids = comps.index[~comps["unseen"]].values
    comp_pred = comp_ids[p["comp_logits"].argmax(1)].numpy()
    cm = confusion_matrix(p["comp"].numpy(), comp_pred, seen_comp_ids)
    comp_labels = comps.loc[seen_comp_ids, "comp_name"].values
    to_unseen = [int(((p["comp"].numpy() == c) & np.isin(comp_pred, comps.index[comps["unseen"]].values)).sum())
                 for c in seen_comp_ids]
    pd.DataFrame(np.column_stack([cm, to_unseen]), index=comp_labels,
                 columns=list(comp_labels) + ["(any unseen comp)"]).to_csv(os.path.join(out_dir, "cm_seen_composition.csv"))
    print(f"seen images predicted as an unseen composition: {sum(to_unseen)} / {len(comp_pred)}")
    plot_cm(cm, comp_labels, "Seen test — crop-disease composition (row-normalised)",
            os.path.join(out_dir, "cm_seen_composition.png"))

    cm_crop = confusion_matrix(p["crop"].numpy(), p["crop_logits"].argmax(1).numpy(), crop_names.index.values)
    pd.DataFrame(cm_crop, index=crop_names.values, columns=crop_names.values).to_csv(
        os.path.join(out_dir, "cm_seen_crop.csv"))
    plot_cm(cm_crop, crop_names.values, "Seen test — crop (row-normalised)", os.path.join(out_dir, "cm_seen_crop.png"))

    cm_dis = confusion_matrix(p["disease"].numpy(), p["disease_logits"].argmax(1).numpy(), disease_names.index.values)
    pd.DataFrame(cm_dis, index=disease_names.values, columns=disease_names.values).to_csv(
        os.path.join(out_dir, "cm_seen_disease.csv"))

    u = preds["unseen"]
    u_pred = comp_ids[u["comp_logits"].argmax(1)].numpy()
    u_true = u["comp"].numpy()
    per = [{"comp": c, "name": comps.loc[c, "comp_name"], "n": int((u_true == c).sum()),
            "top1": float((u_pred[u_true == c] == c).mean())} for c in np.unique(u_true)]
    pd.DataFrame(per).to_csv(os.path.join(out_dir, "unseen_per_class.csv"), index=False)
    print(f"saved -> {out_dir}")


if __name__ == "__main__":
    main()
