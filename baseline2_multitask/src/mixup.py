"""Multi-task MixUp / CutMix.

One permutation and one mixing coefficient are shared by the crop and the
disease objectives. Mixing two images breaks the train-time co-occurrence
between crop appearance and disease label, which is exactly the shortcut that
hurts the disease head on unseen crop-disease combinations.
"""
import numpy as np
import torch


def rand_bbox(h, w, lam):
    cut_rat = np.sqrt(1.0 - lam)
    cut_h, cut_w = int(h * cut_rat), int(w * cut_rat)
    cy, cx = np.random.randint(h), np.random.randint(w)
    y1, y2 = np.clip(cy - cut_h // 2, 0, h), np.clip(cy + cut_h // 2, 0, h)
    x1, x2 = np.clip(cx - cut_w // 2, 0, w), np.clip(cx + cut_w // 2, 0, w)
    return y1, y2, x1, x2


def mixup_cutmix(x, yc, yd, alpha=0.2, cutmix_prob=0.5):
    """Returns (x, yc_a, yc_b, yd_a, yd_b, lam); lam weights the *a* labels."""
    lam = float(np.random.beta(alpha, alpha))
    perm = torch.randperm(x.size(0), device=x.device)
    if np.random.rand() < cutmix_prob:  # CutMix
        h, w = x.shape[-2:]
        y1, y2, x1, x2 = rand_bbox(h, w, lam)
        x[:, :, y1:y2, x1:x2] = x[perm, :, y1:y2, x1:x2]
        lam = 1.0 - ((y2 - y1) * (x2 - x1) / (h * w))  # actual pasted area
    else:  # MixUp
        x = lam * x + (1 - lam) * x[perm]
    return x, yc, yc[perm], yd, yd[perm], lam
