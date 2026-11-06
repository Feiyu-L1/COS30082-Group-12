"""v4a.2: disease vectors averaged over several visual descriptions (description ensemble).

    python scripts/build_multi_desc_embeddings.py

Reads the existing text-vector file (../inputs/text_emb/ViT-B-16_openai.npz) and the extra descriptions
(../inputs/vl_descriptions_extra.json, two per disease), and writes a NEW file
../inputs/text_emb/ViT-B-16_openai_multi.npz that holds every array of the old file unchanged plus

    dis_multi  [175, D]  mean over {original desc, extra desc 1, extra desc 2} x the 3 desc templates

So the crop vectors are bit-identical to v4a.1's, and only the disease vectors change (one change per
version). Also checks that re-encoding the original descriptions reproduces the stored `dis_desc`,
and prints nearest diseases with the old and the new vectors.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.build_text_embeddings import DIS_DESC_TEMPLATES, encode_templates, neighbours  # noqa: E402
from src.data import label_space  # noqa: E402

CHECK = ["early_blight", "late_blight", "brown_spot", "septoria_leaf_spot", "target_spot", "bacterial_spot",
         "black_rot", "anthracnose", "bacterial_blight", "rust"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ViT-B-16")
    ap.add_argument("--pretrained", default="openai")
    ap.add_argument("--root", default="../data/DPD_Small")
    ap.add_argument("--desc", default="../inputs/vl_descriptions.json")
    ap.add_argument("--extra", default="../inputs/vl_descriptions_extra.json")
    ap.add_argument("--base", default="../inputs/text_emb/ViT-B-16_openai.npz")
    ap.add_argument("--out", default="../inputs/text_emb/ViT-B-16_openai_multi.npz")
    args = ap.parse_args()

    import open_clip
    model, _, _ = open_clip.create_model_and_transforms(args.model, pretrained=args.pretrained, device="cpu")
    model.eval()
    tok = open_clip.get_tokenizer(args.model)

    _, _, disease_names = label_space(args.root)
    with open(args.desc) as f:
        d = json.load(f)["diseases"]
    with open(args.extra) as f:
        extra = json.load(f)["diseases"]
    missing = [n for n in disease_names if n not in extra or len(extra[n]) != 2]
    if missing:
        raise SystemExit(f"need exactly 2 extra descriptions for: {missing}")

    names = [d[n]["name"] for n in disease_names]
    sets = [[d[n]["desc"] for n in disease_names]] + [[extra[n][i] for n in disease_names] for i in range(2)]
    per_desc = [encode_templates(model, tok, [[t.format(name=nm, desc=ds) for nm, ds in zip(names, descs)]
                                              for t in DIS_DESC_TEMPLATES], "cpu")
                for descs in sets]
    multi = torch.nn.functional.normalize(torch.stack(per_desc).mean(0), dim=-1)

    base = dict(np.load(args.base))
    old = torch.tensor(base["dis_desc"])
    cos = (old * per_desc[0]).sum(1)
    print(f"re-encoded original descriptions vs stored dis_desc: min cosine {cos.min():.6f}")
    shift = (old * multi).sum(1)
    print(f"dis_multi vs dis_desc: mean cosine {shift.mean():.3f} (min {shift.min():.3f})")

    def spread(e):  # mean cosine to the nearest other disease (centred, as the model uses them)
        c = torch.nn.functional.normalize(e - e.mean(0), dim=-1)
        s = c @ c.T
        s.fill_diagonal_(-1)
        return s.max(1).values.mean().item()
    print(f"mean nearest-neighbour cosine (centred): dis_desc {spread(old):.3f} -> dis_multi {spread(multi):.3f}")

    base["dis_multi"] = multi.numpy().astype(np.float32)
    np.savez(args.out, **base)
    print("saved", args.out)
    keys = list(disease_names.values)
    print("nearest diseases, dis_desc:")
    neighbours(old, keys, CHECK)
    print("nearest diseases, dis_multi:")
    neighbours(multi, keys, CHECK)


if __name__ == "__main__":
    main()
