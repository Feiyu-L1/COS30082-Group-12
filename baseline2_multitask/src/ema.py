"""Exponential moving average of model weights.

Unseen-set metrics swing a lot between epochs; the EMA weights average over the
last ~1/(1-decay) optimisation steps and are usually both more accurate and much
more stable, which also makes checkpoint selection less noisy.
"""
import copy

import torch


class ModelEma:
    def __init__(self, model, decay=0.999):
        self.module = copy.deepcopy(model).eval()
        self.decay = decay
        for p in self.module.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        for e, m in zip(self.module.parameters(), model.parameters()):
            e.mul_(self.decay).add_(m.detach(), alpha=1 - self.decay)
        for e, m in zip(self.module.buffers(), model.buffers()):
            e.copy_(m)
