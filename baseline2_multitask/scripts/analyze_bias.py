"""Unseen-bias sweep for Baseline 2 checkpoints — same mechanism as new_approach_vl's calibration.

Adds a constant b to the scores of the 10 unseen compositions before ranking and sweeps b,
tracing the seen/unseen trade-off (the VL approach's v3/v4a.1 'unseen bias'). Reports:
  - b=0 (raw) and the temperature-tuned operating point (from eval/metrics.json)
  - AUC@1/@5 (bias-independent, the standard generalised ZSL metric)
  - oracle-best HM over b (upper bound only; b picked on the test set)
  - the operating point at the VL-chosen biases (3.45 / 3.90) for reference

    python scripts/analyze_bias.py --ckpt runs/b2_r1_blr005/best.pt [runs/... ]
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # noqa: E402
from src.data import label_space
from src.engine import predict
from src.model import MultiTaskNet
from src.train import build_loaders
from src.utils import get_device, use_amp


def compose(lc, ld, comp_crop, comp_disease, tc, td):
    return (torch.log_softmax(lc / tc, dim=1)[:, comp_crop]
            + torch.log_softmax(ld / td, dim=1)[:, comp_disease])


def accuracy(scores, target, k):
    return (scores.topk(k, dim=1).indices == target[:, None]).any(1).float().mean().item()


def auc(df, k):
    pts = df[[f"unseen_top{k}", f"seen_top{k}"]].to_numpy()
    pts = pts[np.lexsort((-pts[:, 1], pts[:, 0]))]
    x, y = [], []
    for u, s in pts:
        if x and u == x[-1]:
            continue
        x.append(u)
        y.append(s)
    return float(np.trapezoid(y, x))


def sweep(data, mask, biases):
    rows = []
    for b in biases:
        r = {"bias": float(b)}
        for split, (s, t) in data.items():
            sb = s + b * mask
            for k in (1, 5):
                r[f"{split}_top{k}"] = accuracy(sb, t, k)
        for k in (1, 5):
            r[f"hm_top{k}"] = 2 * r[f"seen_top{k}"] * r[f"unseen_top{k}"] / max(1e-9, r[f"seen_top{k}"] + r[f"unseen_top{k}"])
        rows.append(r)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", nargs="+", required=True)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    device = get_device(args.device)

    for path in args.ckpt:
        run_dir = os.path.dirname(path)
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        cfg = ckpt["config"]
        amp = use_amp(cfg.get("amp", "auto"), device)
        comps, crop_names, disease_names = label_space(cfg["data"]["root"])
        comp_ids = torch.tensor(comps.index.values)
        comp_crop = torch.tensor(comps["crop"].values, device=device)
        comp_disease = torch.tensor(comps["disease"].values, device=device)
        mask = torch.tensor(comps["unseen"].values, dtype=torch.float)

        m = cfg["model"]
        model = MultiTaskNet(m["backbone"], len(crop_names), len(disease_names), pretrained=False,
                             drop_rate=m["drop_rate"], drop_path_rate=m["drop_path_rate"])
        model.load_state_dict(ckpt["model"])
        model.to(device).eval()
        dcfg = model.backbone.pretrained_cfg
        _, loaders, _ = build_loaders(cfg, dcfg["mean"], dcfg["std"])

        # temperatures chosen by our earlier --tune-temp evaluation, if present
        metrics_path = os.path.join(run_dir, "eval", "metrics.json")
        T = json.load(open(metrics_path)).get("temp", {"crop": 1.0, "disease": 1.0}) if os.path.exists(metrics_path) \
            else {"crop": 1.0, "disease": 1.0}

        preds = {s: predict(model, ld, device, comp_crop, comp_disease, amp) for s, ld in loaders.items()}
        data, gaps = {}, []
        for s, p in preds.items():
            lc, ld = p["crop_logits"].float(), p["disease_logits"].float()
            s_raw = compose(lc, ld, comp_crop.cpu(), comp_disease.cpu(), 1.0, 1.0)
            s_tun = compose(lc, ld, comp_crop.cpu(), comp_disease.cpu(), T["crop"], T["disease"])
            data[s] = (s_tun, torch.searchsorted(comp_ids, p["comp"]))  # tuned scores as the operating point
            gaps.append(s_raw[:, ~comps.unseen.values].max(1).values - s_raw[:, comps.unseen.values].max(1).values)
        q = torch.quantile(torch.cat(gaps).float(), torch.linspace(0, 1, 200))
        lo, hi = q[0].item() - 1e-3, q[-1].item() + 1e-3
        pad = 0.25 * (hi - lo)
        biases = np.unique(np.concatenate([[0.0], q.numpy(), [3.45, 3.9], np.linspace(lo - pad, hi + pad, 60)]))

        df = sweep(data, mask, biases)
        name = os.path.basename(run_dir)
        out = {"checkpoint": path, "temp": T, "auc_top1": auc(df, 1), "auc_top5": auc(df, 5)}
        for k in (1, 5):
            raw = df.loc[(df.bias - 0).abs().idxmin()]
            best = df.loc[df[f"hm_top{k}"].idxmax()]
            out[f"top{k}"] = {
                "b=0": {c: raw[c] for c in (f"seen_top{k}", f"unseen_top{k}", f"hm_top{k}")},
                "oracle": {"bias": best.bias, **{c: best[c] for c in (f"seen_top{k}", f"unseen_top{k}", f"hm_top{k}")}},
            }
        vl_points = {}
        for b in (3.45, 3.9):  # the VL-chosen biases, for reference
            row = df.loc[(df.bias - b).abs().idxmin()]
            vl_points[round(row.bias, 2)] = {c: row[c] for c in ("seen_top1", "unseen_top1", "hm_top1", "hm_top5")}
        out["vl_bias_points"] = vl_points

        os.makedirs(os.path.join(run_dir, "eval"), exist_ok=True)
        df.to_csv(os.path.join(run_dir, "eval", "bias_sweep.csv"), index=False)
        with open(os.path.join(run_dir, "eval", "bias_sweep.json"), "w") as f:
            json.dump(out, f, indent=2)
        o1, o5 = out["top1"]["oracle"], out["top5"]["oracle"]
        print(f"\n{name}  (T={T['crop']},{T['disease']})  AUC@1={100*out['auc_top1']:.1f}  AUC@5={100*out['auc_top5']:.1f}")
        print(f"  b=0:     seen {100*out['top1']['b=0']['seen_top1']:.2f}  unseen {100*out['top1']['b=0']['unseen_top1']:.2f}  HM {100*out['top1']['b=0']['hm_top1']:.2f}")
        print(f"  oracle:  b={o1['bias']:.2f}  seen {100*o1['seen_top1']:.2f}  unseen {100*o1['unseen_top1']:.2f}  HM {100*o1['hm_top1']:.2f} (HM@5 {100*o5['hm_top5']:.2f})")
        for b, r in vl_points.items():
            print(f"  b={b}:    seen {100*r['seen_top1']:.2f}  unseen {100*r['unseen_top1']:.2f}  HM {100*r['hm_top1']:.2f} (HM@5 {100*r['hm_top5']:.2f})")


if __name__ == "__main__":
    main()
