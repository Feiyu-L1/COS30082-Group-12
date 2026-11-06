"""Robustness to field-image conditions: re-evaluate a checkpoint on corrupted copies of the test set.

    python -m src.robustness --ckpt runs/b2_convnextv2t_initial/best.pt runs/vl_v4a.1_unseen_bias/best.pt

The assignment asks how the model copes with real-world field images (lighting, background,
viewpoint, image quality). DPD-Small is already field imagery, so this stresses it further with
synthetic shifts applied to every test image (seen and unseen), at two severities each:

  lighting   dark, overexposed, low contrast
  quality    blur, noise, jpeg
  viewpoint  rotation + perspective warp
  background occlusion (a random patch, standing in for leaves / hands / clutter)

None of these is used in training (training only has crop, flip, rotation <= 15 deg, colour
jitter 0.2). The corruption of image i is fixed by (seed, i), so every model sees the same images.
No weights change and nothing is chosen on these results.

For the proposed method the unseen bias stored in the checkpoint (b, chosen on training data) is
applied, as in its normal evaluation; Baseline 2 has none. AUC@1 (independent of b) is reported too.

Per checkpoint writes <run>/eval/robustness.csv (cached; delete it to recompute). With several
checkpoints, a combined table goes to --out (csv) and a plot next to it (png).
"""
import argparse
import io
import os

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageEnhance, ImageFilter
from torch.utils.data import DataLoader
from torchvision.transforms import functional as TF

from .calibrate import accuracy, auc, bias_grid, run_label, sweep
from .data import DPDDataset, build_transforms, label_space, read_csv, resolve_image_dir
from .metrics import harmonic_mean
from .train import default_workers
from .utils import get_device, use_amp

# (kind, group, [mild, strong])
CORRUPTIONS = [
    ("dark", "lighting", [0.6, 0.35]),             # brightness factor
    ("overexposed", "lighting", [1.5, 2.0]),
    ("low_contrast", "lighting", [0.6, 0.35]),      # contrast factor
    ("blur", "quality", [1.5, 3.0]),                # Gaussian blur radius (px, on 256 px images)
    ("noise", "quality", [0.05, 0.12]),             # Gaussian noise std (fraction of 255)
    ("jpeg", "quality", [30, 10]),                  # JPEG quality
    ("viewpoint", "viewpoint", [(15, 0.15), (35, 0.35)]),   # (max rotation deg, perspective distortion)
    ("occlusion", "background", [0.10, 0.25]),      # occluded fraction of the image area
]
SEVERITY = ["mild", "strong"]


def corrupt(img, kind, p, rng):
    if kind == "dark" or kind == "overexposed":
        return ImageEnhance.Brightness(img).enhance(p)
    if kind == "low_contrast":
        return ImageEnhance.Contrast(img).enhance(p)
    if kind == "blur":
        return img.filter(ImageFilter.GaussianBlur(p))
    if kind == "noise":
        a = np.asarray(img).astype(np.float32) + rng.normal(0, p * 255, (img.height, img.width, 3))
        return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    if kind == "jpeg":
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=int(p))
        return Image.open(buf).convert("RGB")
    if kind == "viewpoint":
        deg, dist = p
        img = img.rotate(rng.uniform(-deg, deg), resample=Image.BILINEAR, fillcolor=(0, 0, 0))
        w, h = img.size
        start = [[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]]
        dx, dy = dist * w / 2, dist * h / 2
        end = [[int(x + rng.uniform(0, dx) * (1 if x == 0 else -1)), int(y + rng.uniform(0, dy) * (1 if y == 0 else -1))]
               for x, y in start]
        return TF.perspective(img, start, end, interpolation=TF.InterpolationMode.BILINEAR, fill=0)
    if kind == "occlusion":
        w, h = img.size
        side_w = int(w * np.sqrt(p) * rng.uniform(0.7, 1.3))
        side_h = min(h, int(w * h * p / max(side_w, 1)))
        x, y = rng.integers(0, w - side_w + 1), rng.integers(0, h - side_h + 1)
        a = np.asarray(img).copy()
        a[y:y + side_h, x:x + side_w] = rng.integers(0, 256, (side_h, side_w, 3))   # random clutter
        return Image.fromarray(a)
    raise ValueError(kind)


class CorruptedDataset(DPDDataset):
    def __init__(self, df, image_dir, transform, kind=None, param=None, seed=0):
        super().__init__(df, image_dir, transform)
        self.kind, self.param, self.seed = kind, param, seed

    def __getitem__(self, i):
        r = self.df.iloc[i]
        img = Image.open(os.path.join(self.image_dir, r.file)).convert("RGB")
        if self.kind:
            img = corrupt(img, self.kind, self.param, np.random.default_rng([self.seed, i]))
        return (self.transform(img),
                torch.tensor(r.crop), torch.tensor(r.disease), torch.tensor(r.comp))


def load(ckpt_path, device):
    """Model + a function loaders -> (metrics, preds), as in src.calibrate.comp_scores."""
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
    return ckpt, cfg, comps, comp_ids, model, run


def scores_metrics(preds, comps, comp_ids, b):
    """Composition metrics at bias b, plus AUC (all b) and HM at b = 0."""
    mask = torch.tensor(comps["unseen"].values)
    data = {"unseen_mask": mask,
            **{s: (p["comp_logits"].float(), torch.searchsorted(comp_ids, p["comp"])) for s, p in preds.items()}}
    out = {}
    for k in (1, 5):
        sa = accuracy(data["seen"][0] + b * mask.float(), data["seen"][1], k)
        ua = accuracy(data["unseen"][0] + b * mask.float(), data["unseen"][1], k)
        out.update({f"seen@{k}": sa * 100, f"unseen@{k}": ua * 100, f"HM@{k}": harmonic_mean(sa, ua) * 100})
    raw_s, raw_u = accuracy(*data["seen"], 1), accuracy(*data["unseen"], 1)
    out["HM@1 (b=0)"] = harmonic_mean(raw_s, raw_u) * 100
    df = sweep(data, bias_grid([data["seen"][0], data["unseen"][0]], mask))
    out["AUC@1"] = auc(df, 1) * 100
    return out


def evaluate_ckpt(ckpt_path, device, seed=0, workers=None):
    cache = os.path.join(os.path.dirname(ckpt_path), "eval", "robustness.csv")
    if os.path.exists(cache) and os.path.getmtime(cache) > os.path.getmtime(ckpt_path):
        return pd.read_csv(cache)
    ckpt, cfg, comps, comp_ids, model, run = load(ckpt_path, device)
    b = float(ckpt.get("unseen_bias", 0.0))
    d = cfg["data"]
    dcfg = model.backbone.pretrained_cfg
    tf = build_transforms(cfg, dcfg["mean"], dcfg["std"], train=False)
    image_dir = resolve_image_dir(cfg)
    nw = default_workers(d["num_workers"]) if workers is None else workers
    dfs = {("unseen" if "unseen" in n else "seen"): read_csv(d["root"], n) for n in d["val_csv"]}

    conds = [("clean", "clean", "-", None, None)] + [
        (kind, group, SEVERITY[i], kind, p) for kind, group, ps in CORRUPTIONS for i, p in enumerate(ps)]
    rows = []
    for name, group, sev, kind, p in conds:
        loaders = {s: DataLoader(CorruptedDataset(df, image_dir, tf, kind, p, seed),
                                 batch_size=d["batch_size"] * 2, shuffle=False, num_workers=nw)
                   for s, df in dfs.items()}
        _, preds = run(loaders)
        r = {"run": run_label(ckpt_path), "bias": b, "corruption": name, "group": group, "severity": sev,
             **scores_metrics(preds, comps, comp_ids, b)}
        print(f"{r['run']:24s} {name:13s} {sev:6s} seen@1 {r['seen@1']:5.1f} unseen@1 {r['unseen@1']:5.1f} "
              f"HM@1 {r['HM@1']:5.1f} AUC@1 {r['AUC@1']:5.1f}", flush=True)
        rows.append(r)
    out = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    out.to_csv(cache, index=False)
    return out


def plot(df, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    metrics = ["seen@1", "unseen@1", "HM@1", "AUC@1"]
    runs = list(dict.fromkeys(df["run"]))
    conds = [c for c in dict.fromkeys(df["corruption"]) if c != "clean"]
    fig, axes = plt.subplots(1, len(metrics), figsize=(5 * len(metrics), 4.2), sharey=False)
    x = np.arange(len(conds))
    for ax, m in zip(axes, metrics):
        for j, r in enumerate(runs):
            d = df[df.run == r]
            clean = d.loc[d.corruption == "clean", m].iloc[0]
            for sev, mk, ls in (("mild", "o", "-"), ("strong", "s", "--")):
                v = [d.loc[(d.corruption == c) & (d.severity == sev), m].iloc[0] for c in conds]
                ax.plot(x, v, marker=mk, ls=ls, color=f"C{j}", label=f"{r} ({sev})")
            ax.axhline(clean, color=f"C{j}", lw=0.8, alpha=0.6)
        ax.set_xticks(x, conds, rotation=40, ha="right", fontsize=8)
        ax.set_title(f"{m} (%) — thin line = clean")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", nargs="+", required=True)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--out", default="../runs/robustness.csv")
    args = ap.parse_args()
    device = get_device(args.device)
    df = pd.concat([evaluate_ckpt(c, device, args.seed, args.workers) for c in args.ckpt], ignore_index=True)
    if len(args.ckpt) > 1:
        df.to_csv(args.out, index=False)
        plot(df, os.path.splitext(args.out)[0] + ".png")
        print("table ->", args.out, "| plot ->", os.path.splitext(args.out)[0] + ".png")
    # drop vs clean, averaged over corruptions, per severity
    clean = df[df.corruption == "clean"].set_index("run")
    rel = df[df.corruption != "clean"].copy()
    for m in ("seen@1", "unseen@1", "HM@1", "AUC@1"):
        rel[m] = rel[m] - rel.run.map(clean[m])
    print("\nmean change vs clean (points):")
    print(rel.groupby(["run", "severity"])[["seen@1", "unseen@1", "HM@1", "AUC@1"]].mean().round(2).to_string())


if __name__ == "__main__":
    main()
