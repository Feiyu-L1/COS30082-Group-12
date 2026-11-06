"""Seen/unseen calibration (calibrated stacking) for any checkpoint: Baseline 2 or the proposed method.

Training only ever scores seen compositions, so at test time models prefer them. Calibration adds
one constant `b` to the scores of the 10 unseen compositions before ranking. It changes no weights.
Sweeping `b` traces the trade-off between seen and unseen accuracy:

  - b = 0           : the raw model (the number reported elsewhere)
  - AUC             : area under the seen-vs-unseen accuracy curve; independent of any single b,
                      the standard generalised / compositional zero-shot metric
  - best HM on curve: the highest HM over all b. b is chosen on the test set here, so report it
                      only as an upper bound ("oracle"), never as the main result.

    python -m src.calibrate --ckpt runs/b2_convnextv2t_initial/best.pt runs/vl_convnextv2t_initial/best.pt

Per checkpoint, writes <run>/eval/calibration.csv (one row per b) and calibration.json (summary),
and caches the raw test scores in <run>/eval/test_scores.pt (delete it after retraining). A plot
comparing all given checkpoints goes to --plot.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import torch

from .data import label_space
from .metrics import harmonic_mean
from .utils import get_device, use_amp


def comp_scores(ckpt_path, device):
    """Test-set composition scores {split: (scores [N, K], target column [N])}; cached next to the ckpt."""
    cache = os.path.join(os.path.dirname(ckpt_path), "eval", "test_scores.pt")
    if os.path.exists(cache) and os.path.getmtime(cache) > os.path.getmtime(ckpt_path):
        return torch.load(cache)
    from .train import build_loaders

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    amp = use_amp(cfg.get("amp", "auto"), device)
    comps, crop_names, disease_names = label_space(cfg["data"]["root"])
    comp_ids = torch.tensor(comps.index.values)
    if ckpt.get("method") == "vl":
        from .vl_train import build_model, evaluate
        model = build_model(cfg, comps, pretrained=False)
        run = lambda loaders: evaluate(model, loaders, device, comp_ids, amp)
    else:
        from .engine import evaluate
        from .model import MultiTaskNet
        m = cfg["model"]
        model = MultiTaskNet(m["backbone"], len(crop_names), len(disease_names), pretrained=False,
                             drop_rate=m["drop_rate"], drop_path_rate=m["drop_path_rate"])
        cc = torch.tensor(comps["crop"].values, device=device)
        cd = torch.tensor(comps["disease"].values, device=device)
        run = lambda loaders: evaluate(model, loaders, device, cc, cd, comp_ids, amp)
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    dcfg = model.backbone.pretrained_cfg
    _, loaders, _ = build_loaders(cfg, dcfg["mean"], dcfg["std"])
    _, preds = run(loaders)
    out = {"unseen_mask": torch.tensor(comps["unseen"].values),
           **{s: (p["comp_logits"], torch.searchsorted(comp_ids, p["comp"])) for s, p in preds.items()}}
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    torch.save(out, cache)
    return out


def accuracy(scores, target, k):
    return (scores.topk(k, dim=1).indices == target[:, None]).any(1).float().mean().item()


def bias_grid(scores, unseen_mask, n=200):
    """Biases spanning 'never predict unseen' .. 'always predict unseen' (for Top-1).

    The gap between the best seen and the best unseen score of every test image is where its Top-1
    flips; quantiles of those gaps give an even sweep in terms of how many images flip.
    """
    gaps = torch.cat([s[:, ~unseen_mask].max(1).values - s[:, unseen_mask].max(1).values for s in scores])
    q = torch.quantile(gaps.float(), torch.linspace(0, 1, n))
    lo, hi = q[0].item() - 1e-3, q[-1].item() + 1e-3
    # Top-5 flips need a bit more room on both sides
    pad = 0.25 * (hi - lo)
    return np.unique(np.concatenate([[0.0], q.numpy(), np.linspace(lo - pad, hi + pad, 50)]))


def sweep(data, biases):
    seen_s, seen_t = data["seen"]
    unseen_s, unseen_t = data["unseen"]
    mask = data["unseen_mask"].float()
    rows = []
    for b in biases:
        bs, bu = seen_s + b * mask, unseen_s + b * mask
        r = {"bias": float(b)}
        for k in (1, 5):
            r[f"seen_top{k}"] = accuracy(bs, seen_t, k)
            r[f"unseen_top{k}"] = accuracy(bu, unseen_t, k)
            r[f"hm_top{k}"] = harmonic_mean(r[f"seen_top{k}"], r[f"unseen_top{k}"])
        rows.append(r)
    return pd.DataFrame(rows)


def auc(df, k):
    """Area under seen accuracy (y) vs unseen accuracy (x), with the curve's two ends included."""
    pts = df[[f"unseen_top{k}", f"seen_top{k}"]].to_numpy()
    pts = pts[np.lexsort((-pts[:, 1], pts[:, 0]))]
    # keep the upper envelope: for each unseen accuracy, the best seen accuracy
    x, y = [], []
    for u, s in pts:
        if x and u == x[-1]:
            continue
        x.append(u); y.append(s)
    return float(np.trapezoid(y, x))


def summarise(df):
    raw = df.loc[(df.bias - 0).abs().idxmin()]
    out = {}
    for k in (1, 5):
        best = df.loc[df[f"hm_top{k}"].idxmax()]
        out[f"top{k}"] = {
            "raw": {"seen": raw[f"seen_top{k}"], "unseen": raw[f"unseen_top{k}"], "hm": raw[f"hm_top{k}"]},
            "auc": auc(df, k),
            "oracle_best_hm": {"bias": best.bias, "seen": best[f"seen_top{k}"],
                               "unseen": best[f"unseen_top{k}"], "hm": best[f"hm_top{k}"]},
        }
    return out


def run_label(path):
    return os.path.basename(os.path.dirname(os.path.abspath(path)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", nargs="+", required=True)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--plot", default="../runs/calibration_curves.png")
    args = ap.parse_args()
    device = get_device(args.device)

    curves, table = {}, []
    for path in args.ckpt:
        data = comp_scores(path, device)
        df = sweep(data, bias_grid([data["seen"][0], data["unseen"][0]], data["unseen_mask"]))
        summ = summarise(df)
        out_dir = os.path.join(os.path.dirname(path), "eval")
        df.to_csv(os.path.join(out_dir, "calibration.csv"), index=False)
        with open(os.path.join(out_dir, "calibration.json"), "w") as f:
            json.dump({"checkpoint": path, **summ}, f, indent=2)
        label = run_label(path)
        curves[label] = df
        for k in (1, 5):
            s = summ[f"top{k}"]
            table.append({"run": label, "k": k, "seen (b=0)": s["raw"]["seen"], "unseen (b=0)": s["raw"]["unseen"],
                          "HM (b=0)": s["raw"]["hm"], "AUC": s["auc"],
                          "oracle HM": s["oracle_best_hm"]["hm"], "oracle seen": s["oracle_best_hm"]["seen"],
                          "oracle unseen": s["oracle_best_hm"]["unseen"]})
    table = pd.DataFrame(table)
    print(table.to_string(index=False, float_format=lambda v: f"{v * 100:.2f}"))
    print("AUC is area under seen-vs-unseen accuracy (x100); 'oracle' picks b on the test set (upper bound only).")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, k in zip(axes, (1, 5)):
        for label, df in curves.items():
            d = df.sort_values(f"unseen_top{k}")
            line, = ax.plot(d[f"unseen_top{k}"] * 100, d[f"seen_top{k}"] * 100,
                            label=f"{label} (AUC {auc(df, k) * 100:.1f})")
            r = df.loc[(df.bias - 0).abs().idxmin()]
            ax.scatter(r[f"unseen_top{k}"] * 100, r[f"seen_top{k}"] * 100, color=line.get_color(),
                       marker="o", zorder=3)
        ax.set(xlabel=f"unseen composition Top-{k} (%)", ylabel=f"seen composition Top-{k} (%)",
               title=f"Seen vs unseen trade-off, Top-{k} (dot = b = 0)")
        ax.grid(alpha=0.3); ax.legend(fontsize=8)
    plt.tight_layout()
    os.makedirs(os.path.dirname(args.plot) or ".", exist_ok=True)
    plt.savefig(args.plot, dpi=150)
    print(f"plot -> {args.plot}")


if __name__ == "__main__":
    main()
