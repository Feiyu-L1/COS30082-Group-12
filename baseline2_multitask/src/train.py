"""Train Baseline 2 (multi-task crop + disease CNN).

    python -m src.train --config configs/baseline2_initial.yaml [key=value ...]
"""
import argparse
import json
import math
import os
import time

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from .config import load_config, save_config
from .data import DPDDataset, build_transforms, label_space, read_csv, resolve_image_dir
from .ema import ModelEma
from .engine import evaluate
from .mixup import mixup_cutmix
from .model import MultiTaskNet
from .utils import default_workers, get_device, seed_everything, use_amp


def param_groups(model, lr, backbone_lr_mult, weight_decay):
    """Backbone / heads groups, each split into decay and no-decay (norms, biases)."""
    groups = []
    for name, module, mult in [("backbone", model.backbone, backbone_lr_mult),
                               ("crop_head", model.crop_head, 1.0),
                               ("disease_head", model.disease_head, 1.0)]:
        decay, no_decay = [], []
        for p in module.parameters():
            (no_decay if p.ndim <= 1 else decay).append(p)
        groups.append({"params": decay, "weight_decay": weight_decay, "lr_mult": mult, "name": name})
        groups.append({"params": no_decay, "weight_decay": 0.0, "lr_mult": mult, "name": name})
    for g in groups:
        g["lr"] = lr * g["lr_mult"]
    return groups


def lr_at(step, cfg_t, steps_per_epoch):
    """Base (head) lr at a global step.

    Frozen stage: constant lr. Fine-tuning stage: linear warmup then cosine to min_lr.
    """
    frozen_steps = cfg_t["warmup_frozen_epochs"] * steps_per_epoch
    if step < frozen_steps:
        return cfg_t["lr"]
    s = step - frozen_steps
    total = (cfg_t["epochs"] - cfg_t["warmup_frozen_epochs"]) * steps_per_epoch
    warm = cfg_t["warmup_epochs"] * steps_per_epoch
    if s < warm:
        return cfg_t["lr"] * (s + 1) / warm
    progress = (s - warm) / max(1, total - warm)
    return cfg_t["min_lr"] + 0.5 * (cfg_t["lr"] - cfg_t["min_lr"]) * (1 + math.cos(math.pi * progress))


def build_loaders(cfg, mean, std):
    d = cfg["data"]
    image_dir = resolve_image_dir(cfg)
    workers = default_workers(d["num_workers"])
    kw = dict(num_workers=workers, persistent_workers=workers > 0, pin_memory=torch.cuda.is_available())
    train_ds = DPDDataset(read_csv(d["root"], d["train_csv"]), image_dir,
                          build_transforms(cfg, mean, std, train=True))
    train_loader = DataLoader(train_ds, batch_size=d["batch_size"], shuffle=True, drop_last=True, **kw)
    val_tf = build_transforms(cfg, mean, std, train=False)
    val_loaders = {}
    for name in d["val_csv"]:
        split = "unseen" if "unseen" in name else "seen"
        val_loaders[split] = DataLoader(DPDDataset(read_csv(d["root"], name), image_dir, val_tf),
                                        batch_size=d["batch_size"] * 2, shuffle=False, **kw)
    return train_loader, val_loaders, image_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("overrides", nargs="*", help="key=value config overrides")
    args = ap.parse_args()
    cfg = load_config(args.config, args.overrides)

    seed_everything(cfg["seed"])
    device = get_device(cfg.get("device", "auto"))
    amp = use_amp(cfg.get("amp", "auto"), device)
    run_dir = os.path.join(cfg["output_dir"], cfg["run_name"])
    os.makedirs(run_dir, exist_ok=True)
    save_config(cfg, os.path.join(run_dir, "config.yaml"))

    comps, crop_names, disease_names = label_space(cfg["data"]["root"])
    comp_ids = torch.tensor(comps.index.values)
    comp_crop = torch.tensor(comps["crop"].values, device=device)
    comp_disease = torch.tensor(comps["disease"].values, device=device)

    m = cfg["model"]
    model = MultiTaskNet(m["backbone"], len(crop_names), len(disease_names), m["pretrained"],
                         m["drop_rate"], m["drop_path_rate"]).to(device)
    dcfg = model.backbone.pretrained_cfg
    train_loader, val_loaders, image_dir = build_loaders(cfg, dcfg["mean"], dcfg["std"])
    print(f"device={device} amp={amp} images={image_dir} "
          f"train={len(train_loader.dataset)} " +
          " ".join(f"{k}={len(v.dataset)}" for k, v in val_loaders.items()))

    t = cfg["train"]
    l = cfg["loss"]
    criterion = nn.CrossEntropyLoss(label_smoothing=l["label_smoothing"])
    optimizer = torch.optim.AdamW(param_groups(model, t["lr"], t["backbone_lr_mult"], t["weight_decay"]))
    scaler = torch.amp.GradScaler("cuda", enabled=amp and device.type == "cuda")
    steps_per_epoch = len(train_loader)
    if t.get("max_steps_per_epoch"):
        steps_per_epoch = min(steps_per_epoch, t["max_steps_per_epoch"])

    history, best, step = [], -1.0, 0
    ema = ModelEma(model, decay=t["ema_decay"]) if t.get("ema_decay") else None
    mixup_alpha = t.get("mixup_alpha", 0.0)  # 0 disables MixUp/CutMix
    cutmix_prob = t.get("cutmix_prob", 0.5)
    for epoch in range(t["epochs"]):
        frozen = epoch < t["warmup_frozen_epochs"]
        model.set_backbone_trainable(not frozen)
        model.train()
        if frozen:
            model.backbone.eval()  # no stochastic depth while the backbone is a fixed feature extractor
        sums = {"loss": 0.0, "loss_crop": 0.0, "loss_disease": 0.0}
        t0 = time.time()
        pbar = tqdm(train_loader, total=steps_per_epoch, desc=f"epoch {epoch + 1}/{t['epochs']}"
                    + (" [frozen]" if frozen else ""))
        for i, (x, yc, yd, _) in enumerate(pbar):
            if i >= steps_per_epoch:
                break
            base_lr = lr_at(step, t, steps_per_epoch)
            for g in optimizer.param_groups:
                g["lr"] = base_lr * g["lr_mult"]
            x, yc, yd = x.to(device, non_blocking=True), yc.to(device), yd.to(device)
            if mixup_alpha:
                x, yc, yc2, yd, yd2, lam = mixup_cutmix(x, yc, yd, mixup_alpha, cutmix_prob)
            with torch.autocast(device.type, enabled=amp):
                lc, ld = model(x)
                if mixup_alpha:
                    loss_c = lam * criterion(lc.float(), yc) + (1 - lam) * criterion(lc.float(), yc2)
                    loss_d = lam * criterion(ld.float(), yd) + (1 - lam) * criterion(ld.float(), yd2)
                else:
                    loss_c = criterion(lc.float(), yc)
                    loss_d = criterion(ld.float(), yd)
                loss = l["lambda_crop"] * loss_c + l["lambda_disease"] * loss_d
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if t.get("grad_clip"):
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), t["grad_clip"])
            scaler.step(optimizer)
            scaler.update()
            if ema is not None:
                ema.update(model)
            step += 1
            sums["loss"] += loss.item()
            sums["loss_crop"] += loss_c.item()
            sums["loss_disease"] += loss_d.item()
            pbar.set_postfix(loss=f"{loss.item():.3f}", lr=f"{base_lr:.2e}")

        n = min(i + 1, steps_per_epoch)
        row = {"epoch": epoch + 1, "frozen": frozen, "lr": base_lr,
               **{f"train/{k}": v / n for k, v in sums.items()}}
        metrics, _ = evaluate(model, val_loaders, device, comp_crop, comp_disease, comp_ids, amp)
        row.update(metrics)
        # EMA shadow weights: evaluated alongside the raw model; the better of the
        # two (by select_metric) becomes the epoch's candidate for best.pt.
        sel_weights, sel_metrics, sel_tag = model, metrics, "raw"
        if ema is not None:
            ema_metrics, _ = evaluate(ema.module, val_loaders, device, comp_crop, comp_disease, comp_ids, amp)
            for k, v in ema_metrics.items():
                row[f"ema/{k}"] = v
            if ema_metrics.get(t["select_metric"], -1) > metrics.get(t["select_metric"], -1):
                sel_weights, sel_metrics, sel_tag = ema.module, ema_metrics, "ema"
        row["epoch_time_s"] = round(time.time() - t0, 1)
        history.append(row)
        pd.DataFrame(history).to_csv(os.path.join(run_dir, "history.csv"), index=False)

        score = sel_metrics.get(t["select_metric"], -1)
        print(f"epoch {epoch + 1}: loss={row['train/loss']:.3f} "
              f"seen comp@1={sel_metrics.get('seen/comp_top1', 0):.4f} "
              f"unseen comp@1={sel_metrics.get('unseen/comp_top1', 0):.4f} "
              f"HM@1={sel_metrics.get('hm_top1', 0):.4f} "
              + (f"[raw {metrics.get('hm_top1', 0):.4f} | ema {row.get('ema/hm_top1', 0):.4f}] " if ema else "")
              + f"({row['epoch_time_s']}s)")
        torch.save({"model": model.state_dict(), "config": cfg, "epoch": epoch + 1,
                    "metrics": metrics, "selection": "raw"}, os.path.join(run_dir, "last.pt"))
        if score > best:
            best = score
            ckpt = {"model": sel_weights.state_dict(), "config": cfg, "epoch": epoch + 1,
                    "metrics": sel_metrics, "selection": sel_tag}
            torch.save(ckpt, os.path.join(run_dir, "best.pt"))
            with open(os.path.join(run_dir, "best_metrics.json"), "w") as f:
                json.dump({"epoch": epoch + 1, "selection": sel_tag, **sel_metrics}, f, indent=2)

    print(f"done. best {t['select_metric']}={best:.4f} -> {run_dir}/best.pt")


if __name__ == "__main__":  # required for DataLoader workers on Windows/macOS (spawn)
    main()
