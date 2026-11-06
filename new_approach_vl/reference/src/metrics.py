import numpy as np
import torch


def topk_correct(logits, target, ks=(1, 5)):
    """Number of samples whose target is within the top-k predictions, per k."""
    maxk = min(max(ks), logits.size(1))
    pred = logits.topk(maxk, dim=1).indices
    hit = pred.eq(target.unsqueeze(1))
    return {k: hit[:, :min(k, maxk)].any(dim=1).sum().item() for k in ks}


def harmonic_mean(a, b):
    return 0.0 if a + b == 0 else 2 * a * b / (a + b)


def confusion_matrix(y_true, y_pred, labels):
    """Rows = true label, columns = predicted label, ordered by `labels`."""
    index = {l: i for i, l in enumerate(labels)}
    cm = np.zeros((len(labels), len(labels)), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        if p in index:
            cm[index[t], index[p]] += 1
        # predictions outside `labels` (e.g. an unseen comp predicted for a seen
        # image) are still errors; they show up as a row sum below the class count
    return cm
