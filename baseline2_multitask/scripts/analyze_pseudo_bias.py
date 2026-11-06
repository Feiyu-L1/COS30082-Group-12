"""Legitimate unseen-bias selection for Baseline 2, following new_approach_vl's pseudo-split protocol.

  1. proxy model  : B2-R1 trained on pseudo_train (10 compositions held out) — runs/b2_r1_proxy
  2. (T', b*)     : joint grid search on the PSEUDO validation split (training data only);
                    bias applies to the 10 pseudo-unseen compositions
  3. final model  : B2-R1 trained on the full train set; (T', b*) transferred to the real test set
                    (bias on the 10 real unseen compositions)

The test set is never used to choose b (or T'). Prints three operating points:
  A raw scores + b*            (closest to the VL protocol, no temperature anywhere)
  B test-tuned T (0.3, 3.5) + b*
  C proxy (T', b*) both transferred  (fully train-chosen pipeline)

    python scripts/analyze_pseudo_bias.py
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
T_GRID_C = (0.3, 0.5, 1.0, 1.5)
T_GRID_D = (1.0, 1.5, 2.0, 2.5, 3.0, 3.5)


def load_and_predict(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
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
    preds = {s: predict(model, ld, device, cc, cd, amp) for s, ld in loaders.items()}
    out = {"comp_ids": comp_ids, "comps": comps}
    for s, p in preds.items():
        lc, ld = p["crop_logits"].float(), p["disease_logits"].float()
        out[s] = (lc, ld, torch.searchsorted(comp_ids, p["comp"]))
    return out


def compose(lc, ld, comps, tc, td):
    return (torch.log_softmax(lc / tc, dim=1)[:, comps["crop"].values]
            + torch.log_softmax(ld / td, dim=1)[:, comps["disease"].values])


def acc(scores, target, k):
    return (scores.topk(k, dim=1).indices == target[:, None]).any(1).float().mean().item()


def hm(a, b_):
    return 2 * a * b_ / max(1e-9, a + b_)


def scored(data, mask, tc, td, b):
    res = {}
    for s in ("seen", "unseen"):
        lc, ld, t = data[s]
        sc = compose(lc, ld, data["comps"], tc, td) + b * mask
        res[f"{s}_1"], res[f"{s}_5"] = acc(sc, t, 1), acc(sc, t, 5)
    res["hm_1"], res["hm_5"] = hm(res["seen_1"], res["unseen_1"]), hm(res["seen_5"], res["unseen_5"])
    return res


def main():
    device = get_device("auto")
    pseudo = json.load(open(os.path.join(ROOT, "data", "DPD_Small", "pseudo_unseen.json")))
    pseudo_comps = torch.tensor([c["comp"] for c in pseudo["pseudo_unseen"]], dtype=torch.long)

    print("loading proxy predictions (pseudo validation split) ...")
    px = load_and_predict(PROXY_CKPT, device)
    n_comps = len(px["comps"])
    px_mask = torch.zeros(n_comps)
    px_mask[pseudo_comps] = 1.0  # pseudo-unseen mask, index = comp id (comps are 0..332 dense)

    # joint (T', b*) search on the pseudo split
    gaps = torch.cat([compose(*px[s][:2], px["comps"], 1.0, 1.0)[:, ~px_mask.bool()].max(1).values
                      - compose(*px[s][:2], px["comps"], 1.0, 1.0)[:, px_mask.bool()].max(1).values
                      for s in ("seen", "unseen")])
    q = torch.quantile(gaps, torch.linspace(0, 1, 80))
    b_grid = np.unique(np.concatenate([q.numpy(), np.linspace(0, q[-1].item() * 1.3, 60)]))
    best = None
    for tc in T_GRID_C:
        for td in T_GRID_D:
            for b in b_grid:
                r = scored(px, px_mask, tc, td, b)
                if best is None or r["hm_1"] > best[0]["hm_1"]:
                    best = (r, tc, td, float(b))
    r_star, tpc, tpd, b_star = best
    print(f"proxy (T', b*) = ({tpc}, {tpd}, {b_star:.2f})  "
          f"pseudo-val: seen {100*r_star['seen_1']:.2f}  unseen {100*r_star['unseen_1']:.2f}  "
          f"HM@1 {100*r_star['hm_1']:.2f}")

    print("loading final model predictions (real test set) ...")
    fx = load_and_predict(FINAL_CKPT, device)
    fx_mask = torch.tensor(fx["comps"]["unseen"].values, dtype=torch.float)

    rows = {}
    rows["A: raw + b*"] = scored(fx, fx_mask, 1.0, 1.0, b_star)
    rows["B: testTunedT(0.3,3.5) + b*"] = scored(fx, fx_mask, 0.3, 3.5, b_star)
    rows["C: proxy (T',b*) transferred"] = scored(fx, fx_mask, tpc, tpd, b_star)
    rows["ref: b=0, testTunedT"] = scored(fx, fx_mask, 0.3, 3.5, 0.0)

    out = {"proxy": {"T_crop": tpc, "T_disease": tpd, "bias": b_star, "pseudo_val": r_star}, "test": rows}
    with open(os.path.join(ROOT, "runs", "b2_convnextv2t_r1", "eval", "pseudo_bias.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n{'operating point':34s} {'seen@1':>7s} {'unseen@1':>9s} {'HM@1':>7s} {'HM@5':>7s}")
    for name, r in rows.items():
        print(f"{name:34s} {100*r['seen_1']:7.2f} {100*r['unseen_1']:9.2f} {100*r['hm_1']:7.2f} {100*r['hm_5']:7.2f}")


if __name__ == "__main__":
    main()
