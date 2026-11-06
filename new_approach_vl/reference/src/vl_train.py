"""Train the proposed semantic composition model (src/vl_model.py).

    python -m src.vl_train --config configs/vl_initial.yaml [key=value ...]

Same data, augmentation, backbone, transfer-learning schedule, validation set (= test set) and
checkpoint selection (hm_top1) as Baseline 2; only the model head and loss differ.

Versions (configs/vl_versions.yaml):
  v1    configs/vl_initial.yaml  cross-entropy over the 323 seen compositions
  v1.1  configs/vl_v1.1.yaml     + logit adjustment (loss.logit_adjust_tau = 1)
  v1.2  configs/vl_v1.2.yaml     logit adjustment with tau = 0.5
  v2    configs/vl_v2.yaml       v1.1 + attribute-marginal loss (loss.attr_weight); rejected
  v3    configs/vl_v3_proxy.yaml then configs/vl_v3.yaml: v1 + unseen bias chosen on a
        pseudo-unseen split of the training set (see below)

Logit adjustment (Menon et al., ICLR 2021): during training only, add tau * log(prior) to each
seen composition's logit, where prior is its share of the training images. Frequent compositions
then have to win by a larger margin, so at test time (raw logits, no prior) the model is less
biased towards them: rare seen compositions and the 10 unseen ones (prior 0, never in the
training softmax) are ranked relatively higher. tau = 0 turns it off.

Attribute-marginal loss (v2): the model's crop and disease scores are log-sum-exp marginals of
the composition scores over ALL 333 compositions, unseen ones included. Adding
attr_weight * (CE(crop marginal, crop) + CE(disease marginal, disease)) rewards any composition
with the right crop, or the right disease, so an unseen composition such as tomato_early_blight
gets a positive gradient from tomato images and from early-blight images of other crops. Only
the names of the unseen compositions are used (they are part of the label space); no unseen
image is ever trained on. attr_weight = 0 turns it off.

Unseen bias (v3). At test time a constant b is added to the scores of the unseen compositions
(calibrated stacking). b is chosen WITHOUT the test set:
  1. proxy run (configs/vl_v3_proxy.yaml): train on ../inputs/pseudo_split/pseudo_train.csv, where 10
     seen compositions are held out as "pseudo-unseen" (scripts/make_pseudo_split.py). With
     eval.calibrate = true, every epoch sweeps b on the pseudo validation split and logs the b with
     the best HM (calib/bias_top1).
  2. main run (configs/vl_v3.yaml): the normal training, with eval.unseen_bias_from pointing at the
     proxy's history.csv; epoch e is evaluated with the proxy's b of epoch e. The raw (b = 0)
     metrics are logged too, as raw/... columns.
Seen / unseen compositions are defined by the training CSV, so in the proxy run the
pseudo-unseen compositions are excluded from the training softmax like the real unseen ones.
"""
import argparse
import json
import os
import time

import pandas as pd
import torch
import torch.nn as nn
from tqdm import tqdm

from .config import load_config, save_config
from .data import label_space, read_csv
from .engine import split_metrics
from .metrics import harmonic_mean
from .train import build_loaders, lr_at
from .utils import get_device, seed_everything, use_amp
from .vl_model import VLCompNet, group_logsumexp, load_text_embeddings


def build_model(cfg, comps, pretrained=None):
    v = cfg["vl"]
    m = cfg["model"]
    random_seed = cfg["seed"] if v.get("text_source") == "random" else None
    crop_emb, dis_emb, comp_emb = load_text_embeddings(
        v["text_emb"], v.get("crop_key", "crop"), v.get("disease_key", "dis_desc"),
        v.get("comp_key") if v["compose"] == "prompt" else None,
        center=v.get("center", True), random_seed=random_seed)
    return VLCompNet(m["backbone"], crop_emb, dis_emb,
                     torch.tensor(comps["crop"].values), torch.tensor(comps["disease"].values),
                     comp_emb=comp_emb, compose=v["compose"], composer_hidden=v.get("composer_hidden", 1024),
                     learn_residual=v.get("learn_residual", True),
                     pretrained=m["pretrained"] if pretrained is None else pretrained,
                     drop_rate=m["drop_rate"], drop_path_rate=m["drop_path_rate"],
                     init_scale=v.get("init_scale", 1 / 0.07))


def param_groups(model, lr, backbone_lr_mult, weight_decay):
    groups = []
    for name, params, mult in [("backbone", list(model.backbone.parameters()), backbone_lr_mult),
                               ("head", [p for mod in model.head_modules() for p in mod.parameters()], 1.0)]:
        decay = [p for p in params if p.ndim > 1]
        no_decay = [p for p in params if p.ndim <= 1]
        groups.append({"params": decay, "weight_decay": weight_decay, "lr_mult": mult, "name": name})
        groups.append({"params": no_decay, "weight_decay": 0.0, "lr_mult": mult, "name": name})
    # text residuals and temperature: no weight decay (residuals have their own L2 penalty)
    extra = [model.logit_scale] + ([model.crop_delta, model.disease_delta] if model.learn_residual else [])
    groups.append({"params": extra, "weight_decay": 0.0, "lr_mult": 1.0, "name": "text"})
    for g in groups:
        g["lr"] = lr * g["lr_mult"]
    return groups


@torch.no_grad()
def predict(model, loader, device, amp=False):
    model.eval()
    outs = {k: [] for k in ("crop_logits", "disease_logits", "comp_logits", "crop", "disease", "comp")}
    for x, yc, yd, yp in tqdm(loader, desc="eval", leave=False):
        with torch.autocast(device.type, enabled=amp):
            lc, ld, lp = model(x.to(device, non_blocking=True))
        outs["crop_logits"].append(lc.float().cpu())
        outs["disease_logits"].append(ld.float().cpu())
        outs["comp_logits"].append(lp.float().cpu())
        outs["crop"].append(yc)
        outs["disease"].append(yd)
        outs["comp"].append(yp)
    return {k: torch.cat(v) for k, v in outs.items()}


def apply_unseen_bias(p, b, unseen_mask, model):
    """Add b to the scores of the unseen compositions, then rebuild the crop / disease marginals
    from the biased scores, so crop, disease and composition predictions stay consistent."""
    comp = p["comp_logits"] + b * unseen_mask.float()
    cc, cd = model.comp_crop.cpu(), model.comp_disease.cpu()
    return dict(p, comp_logits=comp,
                crop_logits=group_logsumexp(comp, cc, model.num_crops),
                disease_logits=group_logsumexp(comp, cd, model.num_diseases))


def evaluate(model, loaders, device, comp_ids, amp=False, unseen_bias=0.0, unseen_mask=None):
    """Same metric names as src.engine.evaluate. unseen_bias is added to the composition scores
    of the compositions in unseen_mask (bool [K]); crop / disease marginals are recomputed from
    the biased scores."""
    metrics, preds = {}, {}
    for split, loader in loaders.items():
        p = predict(model, loader, device, amp)
        if unseen_bias:
            p = apply_unseen_bias(p, unseen_bias, unseen_mask, model)
        preds[split] = p
        for k, v in split_metrics(p, comp_ids).items():
            metrics[f"{split}/{k}"] = v
    if "seen" in loaders and "unseen" in loaders:
        for k in (1, 5):
            metrics[f"hm_top{k}"] = harmonic_mean(metrics[f"seen/comp_top{k}"], metrics[f"unseen/comp_top{k}"])
    return metrics, preds


def calibration_metrics(preds, comp_ids, unseen_mask):
    """Sweep the unseen bias b on these predictions; the b with the best HM@1 and its metrics."""
    from .calibrate import auc, bias_grid, sweep
    data = {"unseen_mask": unseen_mask,
            **{s: (p["comp_logits"], torch.searchsorted(comp_ids, p["comp"])) for s, p in preds.items()}}
    df = sweep(data, bias_grid([data["seen"][0], data["unseen"][0]], unseen_mask))
    best = df.loc[df["hm_top1"].idxmax()]
    return {"calib/bias_top1": float(best.bias), "calib/seen_top1": float(best.seen_top1),
            "calib/unseen_top1": float(best.unseen_top1), "calib/hm_top1": float(best.hm_top1),
            "calib/auc_top1": auc(df, 1), "calib/auc_top5": auc(df, 5)}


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

    comps, _, _ = label_space(cfg["data"]["root"])
    # seen = compositions of the training CSV (for the real train CSV this is the dataset's split;
    # for the pseudo split the held-out pseudo-unseen compositions become unseen as well)
    train_comps = set(read_csv(cfg["data"]["root"], cfg["data"]["train_csv"])["comp"])
    comps["unseen"] = ~comps.index.isin(train_comps)
    unseen_mask = torch.tensor(comps["unseen"].values)
    comp_ids = torch.tensor(comps.index.values)
    ecfg = cfg.get("eval", {}) or {}
    bias_by_epoch = None
    if ecfg.get("unseen_bias_from"):
        ph = pd.read_csv(ecfg["unseen_bias_from"])
        bias_by_epoch = dict(zip(ph["epoch"], ph["calib/bias_top1"]))
    # training only scores the seen compositions; column position of each seen comp id
    seen_cols = torch.tensor((~comps["unseen"]).values.nonzero()[0], device=device)
    comp_to_seen_col = torch.full((int(comp_ids.max()) + 1,), -1, dtype=torch.long)
    comp_to_seen_col[comp_ids[seen_cols.cpu()]] = torch.arange(len(seen_cols))
    comp_to_seen_col = comp_to_seen_col.to(device)

    # logit adjustment: log prior of each seen composition, in seen-column order
    tau = cfg["loss"].get("logit_adjust_tau", 0.0)
    attr_w = cfg["loss"].get("attr_weight", 0.0)
    train_counts = read_csv(cfg["data"]["root"], cfg["data"]["train_csv"])["comp"].value_counts()
    seen_counts = torch.tensor(train_counts.reindex(comp_ids[seen_cols.cpu()].numpy()).values, dtype=torch.float)
    log_prior = (seen_counts / seen_counts.sum()).log().to(device)

    model = build_model(cfg, comps).to(device)
    dcfg = model.backbone.pretrained_cfg
    train_loader, val_loaders, image_dir = build_loaders(cfg, dcfg["mean"], dcfg["std"])
    print(f"device={device} amp={amp} images={image_dir} compose={cfg['vl']['compose']} "
          f"text={cfg['vl'].get('text_source', 'clip')}:{cfg['vl'].get('disease_key', 'dis_desc')} "
          f"logit_adjust_tau={tau} attr_weight={attr_w} unseen={int(unseen_mask.sum())} "
          f"bias={'from ' + ecfg['unseen_bias_from'] if bias_by_epoch else ('sweep' if ecfg.get('calibrate') else 0)} train={len(train_loader.dataset)} " + " ".join(f"{k}={len(v.dataset)}" for k, v in val_loaders.items()))

    t = cfg["train"]
    v = cfg["vl"]
    criterion = nn.CrossEntropyLoss(label_smoothing=cfg["loss"]["label_smoothing"])
    optimizer = torch.optim.AdamW(param_groups(model, t["lr"], t["backbone_lr_mult"], t["weight_decay"]))
    scaler = torch.amp.GradScaler("cuda", enabled=amp and device.type == "cuda")
    steps_per_epoch = len(train_loader)
    if t.get("max_steps_per_epoch"):
        steps_per_epoch = min(steps_per_epoch, t["max_steps_per_epoch"])

    history, best, step = [], -1.0, 0
    for epoch in range(t["epochs"]):
        frozen = epoch < t["warmup_frozen_epochs"]
        model.set_backbone_trainable(not frozen)
        model.train()
        if frozen:
            model.backbone.eval()
        sums = {"loss": 0.0, "loss_ce": 0.0, "loss_attr": 0.0, "loss_residual": 0.0}
        t0 = time.time()
        pbar = tqdm(train_loader, total=steps_per_epoch,
                    desc=f"epoch {epoch + 1}/{t['epochs']}" + (" [frozen]" if frozen else ""))
        for i, (x, yc, yd, yp) in enumerate(pbar):
            if i >= steps_per_epoch:
                break
            base_lr = lr_at(step, t, steps_per_epoch)
            for g in optimizer.param_groups:
                g["lr"] = base_lr * g["lr_mult"]
            x, target = x.to(device, non_blocking=True), comp_to_seen_col[yp.to(device)]
            with torch.autocast(device.type, enabled=amp):
                crop_logits, disease_logits, comp_logits = model(x)
                seen_logits = comp_logits.float()[:, seen_cols]
                if tau:
                    seen_logits = seen_logits + tau * log_prior
                loss_ce = criterion(seen_logits, target)
                loss_attr = torch.zeros((), device=device)
                if attr_w:
                    loss_attr = (criterion(crop_logits.float(), yc.to(device))
                                 + criterion(disease_logits.float(), yd.to(device)))
                loss_res = model.residual_penalty()
                loss = loss_ce + attr_w * loss_attr + v.get("residual_weight", 0.0) * loss_res
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if t.get("grad_clip"):
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), t["grad_clip"])
            scaler.step(optimizer)
            scaler.update()
            step += 1
            sums["loss"] += loss.item()
            sums["loss_ce"] += loss_ce.item()
            sums["loss_attr"] += loss_attr.item()
            sums["loss_residual"] += loss_res.item()
            pbar.set_postfix(loss=f"{loss.item():.3f}", lr=f"{base_lr:.2e}",
                             scale=f"{model.logit_scale.exp().item():.1f}")

        n = min(i + 1, steps_per_epoch)
        row = {"epoch": epoch + 1, "frozen": frozen, "lr": base_lr,
               "logit_scale": model.logit_scale.exp().item(),
               **{f"train/{k}": s / n for k, s in sums.items()}}
        metrics, preds = evaluate(model, val_loaders, device, comp_ids, amp)
        if ecfg.get("calibrate"):
            metrics.update(calibration_metrics(preds, comp_ids, unseen_mask))
        if bias_by_epoch:
            b = float(bias_by_epoch[epoch + 1])
            biased = {}
            for split, p in preds.items():
                for k, val in split_metrics(apply_unseen_bias(p, b, unseen_mask, model), comp_ids).items():
                    biased[f"{split}/{k}"] = val
            for k in (1, 5):
                biased[f"hm_top{k}"] = harmonic_mean(biased[f"seen/comp_top{k}"], biased[f"unseen/comp_top{k}"])
            metrics = {"unseen_bias": b, **biased, **{f"raw/{k}": val for k, val in metrics.items()}}
        row.update(metrics)
        row["epoch_time_s"] = round(time.time() - t0, 1)
        history.append(row)
        pd.DataFrame(history).to_csv(os.path.join(run_dir, "history.csv"), index=False)

        score = row.get(t["select_metric"], -1)
        print(f"epoch {epoch + 1}: loss={row['train/loss']:.3f} "
              f"seen comp@1={row.get('seen/comp_top1', 0):.4f} "
              f"unseen comp@1={row.get('unseen/comp_top1', 0):.4f} "
              f"unseen disease@1={row.get('unseen/disease_top1', 0):.4f} "
              f"HM@1={row.get('hm_top1', 0):.4f} ({row['epoch_time_s']}s)")
        ckpt = {"model": model.state_dict(), "config": cfg, "epoch": epoch + 1, "metrics": metrics,
                "method": "vl", "unseen_bias": metrics.get("unseen_bias", 0.0)}
        torch.save(ckpt, os.path.join(run_dir, "last.pt"))
        if score > best:
            best = score
            torch.save(ckpt, os.path.join(run_dir, "best.pt"))
            with open(os.path.join(run_dir, "best_metrics.json"), "w") as f:
                json.dump({"epoch": epoch + 1, **metrics}, f, indent=2)

    print(f"done. best {t['select_metric']}={best:.4f} -> {run_dir}/best.pt")


if __name__ == "__main__":
    main()
