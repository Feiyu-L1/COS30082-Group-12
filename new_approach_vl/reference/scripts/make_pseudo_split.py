"""Pseudo-unseen split of the TRAINING set, used to choose the unseen bias without the test set (v3).

    python scripts/make_pseudo_split.py [--n_comps 10] [--seen_frac 0.2] [--seed 42]

Picks `n_comps` seen compositions to play the role of unseen ones, mimicking the real unseen set:
not "healthy", at least `min_imgs` training images, and both the crop and the disease still occur
in other seen compositions after removal (like the real unseen ones, whose crop and disease are
both seen in training, never together). Then writes to ../inputs/pseudo_split/:

  pseudo_train.csv        training images minus the pseudo-unseen comps and the seen hold-out
  pseudo_val_seen.csv     `seen_frac` of the images of every remaining comp with >= 5 images
  pseudo_val_unseen.csv   all images of the pseudo-unseen comps
  pseudo_unseen.json      the chosen compositions

Nothing from the test set is read.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data import read_csv  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="../data/DPD_Small")
    ap.add_argument("--train_csv", default="DPD_Small_train.csv")
    ap.add_argument("--out", default="../inputs/pseudo_split")
    ap.add_argument("--n_comps", type=int, default=10)
    ap.add_argument("--min_imgs", type=int, default=20)
    ap.add_argument("--max_imgs", type=int, default=300)
    ap.add_argument("--seen_frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    tr = read_csv(a.root, a.train_csv)
    comps = tr.groupby("comp").agg(crop=("crop", "first"), disease=("disease", "first"),
                                   name=("comp_name", "first"), dname=("disease_name", "first"),
                                   n=("file", "size"))
    remaining = set(comps.index)
    cand = comps[(comps.dname != "healthy") & comps.n.between(a.min_imgs, a.max_imgs)].index.values
    chosen = []
    for c in rng.permutation(cand):
        if len(chosen) == a.n_comps:
            break
        rest = comps.loc[sorted(remaining - {c})]
        r = comps.loc[c]
        # crop and disease must both stay seen, the disease on some other crop
        if (rest.crop == r.crop).any() and (rest.disease == r.disease).any():
            chosen.append(int(c))
            remaining.discard(c)
    if len(chosen) < a.n_comps:
        raise SystemExit(f"only {len(chosen)} eligible compositions")

    unseen_df = tr[tr.comp.isin(chosen)]
    rest_df = tr[~tr.comp.isin(chosen)]
    val_idx = []
    for _, g in rest_df.groupby("comp"):
        if len(g) >= 5:
            k = max(1, int(round(len(g) * a.seen_frac)))
            val_idx += list(rng.choice(g.index.values, k, replace=False))
    val_seen = rest_df.loc[sorted(val_idx)]
    train = rest_df.drop(index=val_seen.index)

    os.makedirs(a.out, exist_ok=True)
    for name, df in [("pseudo_train.csv", train), ("pseudo_val_seen.csv", val_seen),
                     ("pseudo_val_unseen.csv", unseen_df)]:
        df.to_csv(os.path.join(a.out, name), header=False, index=False)
    info = [{"comp": c, "name": comps.loc[c, "name"], "train_imgs": int(comps.loc[c, "n"])} for c in chosen]
    with open(os.path.join(a.out, "pseudo_unseen.json"), "w") as f:
        json.dump({"seed": a.seed, "seen_frac": a.seen_frac, "pseudo_unseen": info}, f, indent=2)
    print(f"pseudo-unseen comps: {[i['name'] for i in info]}")
    print(f"train {len(train)} | val seen {len(val_seen)} | val unseen {len(unseen_df)} -> {a.out}")


if __name__ == "__main__":
    main()
