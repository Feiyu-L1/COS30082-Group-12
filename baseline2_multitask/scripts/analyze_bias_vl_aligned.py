"""VL-aligned unseen-bias calibration for Baseline 2 (raw scores, bias only — no temperature).

Mirrors the VL protocol (new_approach_vl/reference/src/vl_train.py, v3 recipe) exactly in
scoring: composition score = log p(crop) + log p(disease), a constant b added to the unseen
compositions' scores, b chosen on the pseudo validation split of a proxy model trained with
the pseudo-unseen compositions held out. No temperature calibration anywhere.

Documented deviations from the letter of the VL protocol (both due to only best/last
checkpoints being kept, not per-epoch ones):
  1. VL sweeps b every proxy epoch and pairs it with the main run epoch-by-epoch; we take b
     from the proxy's best epoch (5). Main-run best epoch is 3; b is stable across epochs 3-5.
  2. VL selects the reported main-run epoch by biased HM; ours was selected by unbiased HM.

    python scripts/analyze_bias_vl_aligned.py
"""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # noqa: E402
from src.data import label_space  # noqa: E402
from src.engine import predict  # noqa: E402
from src.model import MultiTaskNet  # noqa: E402
from src.train import build_loaders  # noqa: E402
from src.utils import get_device, use_amp  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROXY_CKPT = os.path.join(ROOT, "runs", "b2_r1_proxy", "best.pt")
FINAL_CKPT = os.path.join(ROOT, "runs", "b2_convnextv2t_r1", "best.pt")


def load_and_predict(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    cfg["data"]["batch_size"] = 16  # small eval batch: shares the GPU with the desktop
    amp = use_amp(cfg.get("amp", "auto"), device)
    comps, crop_names, disease_names = label_space(cfg["data"]["root"])
    comp_ids = torch.tensor(comps.index.values)
    cc = torch.tensor(comps["crop"].values, device=device)
    cd = torch.tensor(comps["disease"].values, device=device)
    m = cfg["model"]
    model = MultiTaskNet(m["backbone"], len(crop_names), len(disease_names), pretrained=False,
                         drop_rate=m["drop_rate"], drop_path_rate=m["drop_path_rate"])
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    dcfg = model.backbone.pretrained_cfg
    _, loaders, _ = build_loaders(cfg, dcfg["mean"], dcfg["std"])
    out = {"comps": comps, "epoch": ckpt.get("epoch")}
    for s, ld in loaders.items():
        p = predict(model, ld, device, cc, cd, amp)
        lc, ld_ = p["crop_logits"].float(), p["disease_logits"].float()
        # raw composition scores, exactly as the VL model produces its comp scores
        out[s] = (torch.log_softmax(lc, dim=1)[:, comps["crop"].values]
                  + torch.log_softmax(ld_, dim=1)[:, comps["disease"].values],
                  torch.searchsorted(comp_ids, p["comp"]))
    return out


def acc(scores, target, k):
    return (scores.topk(k, dim=1).indices == target[:, None]).any(1).float().mean().item()


def hm(a, b):
    return 2 * a * b / max(1e-9, a + b)


def scored(data, mask, b):
    r = {}
    for s in ("seen", "unseen"):
        sc, t = data[s]
        sc = sc + b * mask
        r[f"{s}_top1"], r[f"{s}_top5"] = acc(sc, t, 1), acc(sc, t, 5)
    r["hm_top1"], r["hm_top5"] = hm(r["seen_top1"], r["unseen_top1"]), hm(r["seen_top5"], r["unseen_top5"])
    return r


def bias_grid(data, mask):
    """Same grid idea as the VL calibrate.py: quantiles of the seen-vs-unseen score gaps."""
    gaps = torch.cat([s[:, ~mask.bool()].max(1).values - s[:, mask.bool()].max(1).values
                      for s, _ in data.values()])
    q = torch.quantile(gaps.float(), torch.linspace(0, 1, 200))
    lo, hi = q[0].item() - 1e-3, q[-1].item() + 1e-3
    pad = 0.25 * (hi - lo)
    return np.unique(np.concatenate([[0.0], q.numpy(), np.linspace(lo - pad, hi + pad, 50)]))


def main():
    device = get_device("auto")
    pseudo = json.load(open(os.path.join(ROOT, "data", "DPD_Small", "pseudo_unseen.json")))
    pseudo_comps = torch.tensor([c["comp"] for c in pseudo["pseudo_unseen"]], dtype=torch.long)

    print("proxy predictions (pseudo validation split) ...")
    px = load_and_predict(PROXY_CKPT, device)
    px_mask = torch.zeros(len(px["comps"]))
    px_mask[pseudo_comps] = 1.0

    df = [(float(b), scored(px, px_mask, b)) for b in bias_grid(px, px_mask)]
    b_star, r_star = max(df, key=lambda x: x[1]["hm_top1"])
    print(f"b* = {b_star:.2f} (proxy epoch {px['epoch']})  pseudo-val: "
          f"seen {100*r_star['seen_top1']:.2f}  unseen {100*r_star['unseen_top1']:.2f}  "
          f"HM@1 {100*r_star['hm_top1']:.2f}")

    print("final model predictions (real test set) ...")
    fx = load_and_predict(FINAL_CKPT, device)
    fx_mask = torch.tensor(fx["comps"]["unseen"].values, dtype=torch.float)

    out = {
        "protocol": "VL-aligned: raw log p(crop)+log p(disease) scores, constant b on unseen "
                    "compositions, b chosen on the pseudo validation split (training data only). "
                    "No temperature calibration.",
        "deviations": [
            "b from the proxy's best epoch (5) instead of per-epoch pairing (VL sweeps b every "
            "epoch; only best/last checkpoints are kept here); main-run best epoch is 3",
            "main-run checkpoint selected by unbiased HM@1, not by biased HM@1 as in the VL runs",
        ],
        "proxy": {"ckpt": PROXY_CKPT, "epoch": px["epoch"], "bias": b_star, "pseudo_val": r_star},
        "final": {"ckpt": FINAL_CKPT, "epoch": fx["epoch"],
                  "b=0": scored(fx, fx_mask, 0.0), "b=b*": scored(fx, fx_mask, b_star)},
    }
    path = os.path.join(ROOT, "results", "r1", "eval", "pseudo_bias_vl_aligned.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    for name, r in (("b=0", out["final"]["b=0"]), (f"b=b*({b_star:.2f})", out["final"]["b=b*"])):
        print(f"  {name:14s} seen@1 {100*r['seen_top1']:6.2f}  unseen@1 {100*r['unseen_top1']:6.2f}  "
              f"HM@1 {100*r['hm_top1']:6.2f}  HM@5 {100*r['hm_top5']:6.2f}")
    print(f"saved -> {path}")


if __name__ == "__main__":
    main()
