import os
import random

import numpy as np
import torch


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device(name="auto"):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def use_amp(setting, device):
    if setting == "auto":
        return device.type == "cuda"
    return bool(setting)


def default_workers(requested):
    # Windows uses spawn-based workers with high startup cost; cap them there.
    if os.name == "nt":
        return min(requested, 4)
    return requested
