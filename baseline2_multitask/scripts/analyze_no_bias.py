"""No-bias evaluation of a Baseline 2 checkpoint (VL-comparable protocol, no calibration).

Scores compositions as log p(crop) + log p(disease) over the 333 candidates and reports
seen / unseen composition Top-1 / Top-5 and HM — with NO unseen bias, NO temperature
calibration and NO TTA, i.e. exactly the protocol the comparison uses for the "without
bias" rows. Output is pseudo_bias.json-style (same keys), with "bias": 0.

    python scripts/analyze_no_bias.py [--ckpt runs/b2_convnextv2t_r1/best.pt]
"""
import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # noqa: E402
from src.data import label_space  # noqa: E402
from src.engine import predict  # noqa: E402
from src.model import MultiTaskNet  # noqa: E402
from src.train import build_loaders  # noqa: E402
from src.utils import get_device, use_amp  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def acc(scores, target, k):
    return (scores.topk(k, dim=1).indices == target[:, None]).any(1).float().mean().item()


def hm(a, b):
    return 2 * a * b / max(1e-9, a + b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(ROOT, "runs", "b2_convnextv2t_r1", "best.pt"))
    args = ap.parse_args()
    device = get_device("auto")

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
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

    r = {}
    for split, ld in loaders.items():
        p = predict(model, ld, device, cc, cd, amp)
        lc, ld_ = p["crop_logits"].float(), p["disease_logits"].float()
        sc = (torch.log_softmax(lc, dim=1)[:, comps["crop"].values]
              + torch.log_softmax(ld_, dim=1)[:, comps["disease"].values])
        t = torch.searchsorted(comp_ids, p["comp"])
        r[f"{split}_top1"], r[f"{split}_top5"] = acc(sc, t, 1), acc(sc, t, 5)
    r["hm_top1"], r["hm_top5"] = hm(r["seen_top1"], r["unseen_top1"]), hm(r["seen_top5"], r["unseen_top5"])

    out = {
        "protocol": "no bias, no temperature, no TTA: raw log p(crop)+log p(disease) over the "
                    "333 candidate compositions (the comparison's 'without bias' protocol)",
        "checkpoint": args.ckpt, "epoch": ckpt.get("epoch"), "bias": 0.0,
        "seen_top1": r["seen_top1"], "seen_top5": r["seen_top5"],
        "unseen_top1": r["unseen_top1"], "unseen_top5": r["unseen_top5"],
        "hm_top1": r["hm_top1"], "hm_top5": r["hm_top5"],
    }
    run_dir = os.path.dirname(args.ckpt)
    for base in (os.path.join(ROOT, "results", os.path.basename(run_dir)), run_dir):
        eval_dir = os.path.join(base, "eval")
        if os.path.isdir(eval_dir):
            path = os.path.join(eval_dir, "no_bias_eval.json")
            with open(path, "w") as f:
                json.dump(out, f, indent=2)
            print(f"saved -> {path}")
    print(f"{os.path.basename(run_dir)}  epoch {ckpt.get('epoch')}  (b=0, raw scores)")
    print(f"  seen@1 {100*r['seen_top1']:.2f}  unseen@1 {100*r['unseen_top1']:.2f}  "
          f"HM@1 {100*r['hm_top1']:.2f}  HM@5 {100*r['hm_top5']:.2f}")


if __name__ == "__main__":
    main()
