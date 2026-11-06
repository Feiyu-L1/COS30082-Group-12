"""Encode crop / disease names and visual descriptions with a frozen CLIP text encoder.

Run once (needs `open_clip_torch`; downloads the CLIP weights the first time):

    python scripts/build_text_embeddings.py
    python scripts/build_text_embeddings.py --model ViT-B-16 --pretrained laion2b_s34b_b88k

Writes ../inputs/text_emb/<model>_<pretrained>.npz with L2-normalised float32 arrays:
    crop       [55, D]   crop names
    dis_name   [175, D]  disease names only
    dis_desc   [175, D]  disease name + visual description
    comp_name  [333, D]  whole prompt "a photo of a {crop} leaf with {disease}" (ablation)
    comp_desc  [333, D]  whole prompt with the description (ablation)
Training only reads this file, so it does not need open_clip.
Also prints the nearest neighbours of a few diseases as a sanity check.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data import label_space  # noqa: E402

CROP_TEMPLATES = ["a photo of a {} leaf.", "a photo of a {} plant.", "a close-up photo of {} foliage."]
DIS_NAME_TEMPLATES = ["a photo of a leaf with {}.", "a close-up photo of a plant with {}.",
                      "a plant leaf showing {} symptoms."]
DIS_DESC_TEMPLATES = ["a photo of a leaf with {name}: {desc}.", "a plant leaf showing {desc}.",
                      "{name}: {desc}."]
COMP_NAME_TEMPLATE = "a photo of a {crop} leaf with {dis}."
COMP_DESC_TEMPLATE = "a photo of a {crop} leaf with {dis}: {desc}."
CHECK = ["early_blight", "late_blight", "rust", "powdery_mildew", "aphis_spp", "black_rot"]


@torch.no_grad()
def encode(model, tokenizer, texts, device):
    out = []
    for i in range(0, len(texts), 256):
        tok = tokenizer(texts[i:i + 256]).to(device)
        out.append(torch.nn.functional.normalize(model.encode_text(tok).float(), dim=-1).cpu())
    return torch.cat(out)


def encode_templates(model, tokenizer, texts_per_template, device):
    """texts_per_template: one list of texts per template. Average over templates, renormalise."""
    embs = torch.stack([encode(model, tokenizer, texts, device) for texts in texts_per_template])
    return torch.nn.functional.normalize(embs.mean(0), dim=-1)


def neighbours(emb, names, keys, k=5):
    sim = emb @ emb.T
    for key in keys:
        i = names.index(key)
        order = sim[i].argsort(descending=True)[1:k + 1]
        print(f"  {key:16s} -> " + ", ".join(f"{names[j]} ({sim[i, j]:.2f})" for j in order))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ViT-B-16")
    ap.add_argument("--pretrained", default="openai")
    ap.add_argument("--root", default="../data/DPD_Small")
    ap.add_argument("--desc", default="../inputs/vl_descriptions.json")
    ap.add_argument("--out_dir", default="../inputs/text_emb")
    args = ap.parse_args()

    import open_clip
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _, _ = open_clip.create_model_and_transforms(args.model, pretrained=args.pretrained, device=device)
    model.eval()
    tokenizer = open_clip.get_tokenizer(args.model)

    comps, crop_names, disease_names = label_space(args.root)
    with open(args.desc) as f:
        d = json.load(f)
    missing = [n for n in disease_names if n not in d["diseases"]] + [n for n in crop_names if n not in d["crops"]]
    if missing:
        raise SystemExit(f"missing descriptions for: {missing}")

    crop_txt = [d["crops"][n] for n in crop_names]
    dis = [d["diseases"][n] for n in disease_names]
    crop = encode_templates(model, tokenizer, [[t.format(c) for c in crop_txt] for t in CROP_TEMPLATES], device)
    dis_name = encode_templates(model, tokenizer,
                                [[t.format(x["name"]) for x in dis] for t in DIS_NAME_TEMPLATES], device)
    dis_desc = encode_templates(model, tokenizer,
                                [[t.format(name=x["name"], desc=x["desc"]) for x in dis] for t in DIS_DESC_TEMPLATES],
                                device)

    comp_items = [{"crop": d["crops"][r.crop_name], "dis": d["diseases"][r.disease_name]["name"],
                   "desc": d["diseases"][r.disease_name]["desc"]} for r in comps.itertuples()]
    comp_name = encode(model, tokenizer, [COMP_NAME_TEMPLATE.format(**c) for c in comp_items], device)
    comp_desc = encode(model, tokenizer, [COMP_DESC_TEMPLATE.format(**c) for c in comp_items], device)

    os.makedirs(args.out_dir, exist_ok=True)
    path = os.path.join(args.out_dir, f"{args.model}_{args.pretrained}.npz")
    np.savez(path, crop=crop.numpy(), dis_name=dis_name.numpy(), dis_desc=dis_desc.numpy(),
             comp_name=comp_name.numpy(), comp_desc=comp_desc.numpy(), comp_ids=comps.index.values,
             model=args.model, pretrained=args.pretrained)
    print(f"saved {path}  dim={crop.shape[1]}")

    names = list(disease_names.values)
    print("nearest diseases, names only:")
    neighbours(dis_name, names, CHECK)
    print("nearest diseases, name + visual description:")
    neighbours(dis_desc, names, CHECK)


if __name__ == "__main__":
    main()
