"""Shared train / evaluation loops."""
import torch
from tqdm import tqdm

from .metrics import harmonic_mean, topk_correct
from .model import composition_logits


@torch.no_grad()
def predict(model, loader, device, comp_crop, comp_disease, amp=False, tta=False):
    """Run the model over a loader; returns logits (crop, disease, comp) and targets on CPU.

    tta=True averages the logits of the image and its horizontal flip.
    """
    model.eval()
    outs = {k: [] for k in ("crop_logits", "disease_logits", "comp_logits",
                            "crop", "disease", "comp")}
    for x, yc, yd, yp in tqdm(loader, desc="eval", leave=False):
        x = x.to(device, non_blocking=True)
        with torch.autocast(device.type, enabled=amp):
            lc, ld = model(x)
            if tta:
                lc2, ld2 = model(torch.flip(x, dims=[3]))
                lc, ld = (lc + lc2) / 2, (ld + ld2) / 2
        lc, ld = lc.float(), ld.float()
        outs["crop_logits"].append(lc.cpu())
        outs["disease_logits"].append(ld.cpu())
        outs["comp_logits"].append(composition_logits(lc, ld, comp_crop, comp_disease).cpu())
        outs["crop"].append(yc)
        outs["disease"].append(yd)
        outs["comp"].append(yp)
    return {k: torch.cat(v) for k, v in outs.items()}


def split_metrics(pred, comp_ids):
    """Top-1/Top-5 for crop, disease and composition on one split.

    comp_ids: comp id of each column of pred["comp_logits"].
    """
    n = len(pred["comp"])
    comp_target = torch.searchsorted(comp_ids, pred["comp"])  # comp id -> column index
    m = {}
    for name, logits, target in [("crop", pred["crop_logits"], pred["crop"]),
                                 ("disease", pred["disease_logits"], pred["disease"]),
                                 ("comp", pred["comp_logits"], comp_target)]:
        for k, c in topk_correct(logits, target).items():
            m[f"{name}_top{k}"] = c / n
    return m


def evaluate(model, loaders, device, comp_crop, comp_disease, comp_ids, amp=False, tta=False):
    """loaders: {"seen": DataLoader, "unseen": DataLoader}. Returns flat metric dict + raw preds."""
    metrics, preds = {}, {}
    for split, loader in loaders.items():
        p = predict(model, loader, device, comp_crop, comp_disease, amp, tta=tta)
        preds[split] = p
        for k, v in split_metrics(p, comp_ids).items():
            metrics[f"{split}/{k}"] = v
    if "seen" in loaders and "unseen" in loaders:
        for k in (1, 5):
            metrics[f"hm_top{k}"] = harmonic_mean(metrics[f"seen/comp_top{k}"],
                                                 metrics[f"unseen/comp_top{k}"])
    return metrics, preds
