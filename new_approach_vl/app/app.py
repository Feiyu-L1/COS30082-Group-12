"""Plant disease identification UI (Gradio).

Upload a leaf image -> predicted crop-disease composition (Top-5), crop and disease
predictions, and the training images it matches (nearest neighbours in the model's
feature space + examples of the predicted class).

    python -m app.app                      # every checkpoint under runs/ is selectable
    python -m app.app --ckpt path/to/other.pt --default runs/b2_convnextv2t_initial/best.pt

Both kinds of checkpoint load: Baseline 2 (MultiTaskNet) and the proposed method (VLCompNet,
`method: vl`). For the proposed method the unseen bias b stored in the checkpoint (v3, v4a.1, v4a.2;
chosen on training data) is added to the unseen compositions' scores, exactly as in its evaluation,
and the crop / disease predictions are recomputed from the biased composition scores.
"""
import argparse
import glob
import json
import os

import gradio as gr
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data import DPDDataset, build_transforms, label_space, read_csv, resolve_image_dir
from src.model import MultiTaskNet, composition_logits
from src.utils import get_device
from src.vl_model import group_logsumexp
from src.vl_train import build_model as build_vl_model

N_NEIGHBOURS = 8
N_CLASS_EXAMPLES = 8


def pretty(name):
    return name.replace("_", " ")


class Identifier:
    def __init__(self, ckpt_path, device="auto"):
        self.device = get_device(device)
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        cfg = self.cfg = ckpt["config"]
        self.epoch = ckpt.get("epoch")
        self.metrics = ckpt.get("metrics", {})
        root = cfg["data"]["root"]
        self.comps, self.crop_names, self.disease_names = label_space(root)
        self.comp_crop = torch.tensor(self.comps["crop"].values, device=self.device)
        self.comp_disease = torch.tensor(self.comps["disease"].values, device=self.device)

        m = cfg["model"]
        self.is_vl = ckpt.get("method") == "vl"
        self.unseen_bias = float(ckpt.get("unseen_bias", 0.0)) if self.is_vl else 0.0
        self.unseen_mask = torch.tensor(self.comps["unseen"].values, device=self.device)
        if self.is_vl:
            self.model = build_vl_model(cfg, self.comps, pretrained=False)
        else:
            self.model = MultiTaskNet(m["backbone"], len(self.crop_names), len(self.disease_names),
                                      pretrained=False)
        self.model.load_state_dict(ckpt["model"])
        self.model.to(self.device).eval()
        dcfg = self.model.backbone.pretrained_cfg
        self.tf = build_transforms(cfg, dcfg["mean"], dcfg["std"], train=False)

        self.image_dir = resolve_image_dir(cfg)
        self.train_df = read_csv(root, cfg["data"]["train_csv"])
        self.train_feats = self._train_embeddings(ckpt_path)

    def _forward(self, x):
        """(composition, crop, disease logits, feature) for either kind of model."""
        if self.is_vl:
            _, _, comp, f = self.model(x, return_features=True)     # f: image vector in the text space
            comp = comp + self.unseen_bias * self.unseen_mask.float()
            crop = group_logsumexp(comp, self.comp_crop, len(self.crop_names))
            dis = group_logsumexp(comp, self.comp_disease, len(self.disease_names))
            return comp, crop, dis, f
        crop, dis, f = self.model(x, return_features=True)
        return composition_logits(crop, dis, self.comp_crop, self.comp_disease), crop, dis, f

    def _train_embeddings(self, ckpt_path):
        """L2-normalised backbone features of all training images, cached next to the checkpoint."""
        cache = os.path.splitext(ckpt_path)[0] + "_train_feats.npy"
        if os.path.exists(cache) and os.path.getmtime(cache) >= os.path.getmtime(ckpt_path):
            return torch.from_numpy(np.load(cache))
        loader = DataLoader(DPDDataset(self.train_df, self.image_dir, self.tf), batch_size=64,
                            num_workers=0 if os.name == "nt" else 4)
        feats = []
        with torch.no_grad():
            for x, *_ in tqdm(loader, desc="indexing training images"):
                f = self._forward(x.to(self.device))[3]
                feats.append(torch.nn.functional.normalize(f, dim=1).cpu())
        feats = torch.cat(feats)
        np.save(cache, feats.numpy())
        return feats

    def _load(self, file):
        return Image.open(os.path.join(self.image_dir, file)).convert("RGB")

    @torch.no_grad()
    def __call__(self, img):
        x = self.tf(img.convert("RGB")).unsqueeze(0).to(self.device)
        lp, lc, ld, f = self._forward(x)
        comp_p = lp.softmax(1)[0].cpu()
        crop_p = lc.softmax(1)[0].cpu()
        dis_p = ld.softmax(1)[0].cpu()

        comp_ids = self.comps.index.values
        top = comp_p.topk(5)
        comp_label = {}
        for p, i in zip(top.values.tolist(), top.indices.tolist()):
            row = self.comps.loc[comp_ids[i]]
            tag = "  [unseen combination]" if row.unseen else ""
            comp_label[f"{pretty(row.crop_name)} — {pretty(row.disease_name)}{tag}"] = p
        crop_label = {pretty(self.crop_names[i]): p
                      for p, i in zip(*[t.tolist() for t in crop_p.topk(3)])}
        dis_label = {pretty(self.disease_names[i]): p
                     for p, i in zip(*[t.tolist() for t in dis_p.topk(3)])}

        best = self.comps.loc[comp_ids[top.indices[0].item()]]
        summary = self._summary(best, top.values[0].item())

        # nearest training images in feature space
        q = torch.nn.functional.normalize(f, dim=1).cpu()[0]
        sims = self.train_feats @ q
        nn_idx = sims.topk(N_NEIGHBOURS).indices.tolist()
        neighbours = [(self._load(self.train_df.file[i]),
                       f"{pretty(self.train_df.comp_name[i])} · similarity {sims[i]:.2f}")
                      for i in nn_idx]

        examples = self._class_examples(best)
        return summary, comp_label, crop_label, dis_label, neighbours, examples

    def _summary(self, row, p):
        lines = [f"### {pretty(row.crop_name).title()} — {pretty(row.disease_name)}",
                 f"Confidence: **{p * 100:.1f}%**"]
        if row.unseen:
            lines.append("This crop–disease combination never appears in the training set. "
                         "The model composed it from the crop and the disease learned separately, "
                         "so the examples below show the same crop and the same disease on other crops.")
        if p < 0.3:
            lines.append("⚠️ Low confidence — check the alternatives in the Top-5 list.")
        return "\n\n".join(lines)

    def _class_examples(self, row):
        df = self.train_df
        if not row.unseen:
            sel = df[df.comp == row.name].head(N_CLASS_EXAMPLES)
            return [(self._load(r.file), pretty(r.comp_name)) for r in sel.itertuples()]
        half = N_CLASS_EXAMPLES // 2
        same_crop = df[df.crop == row.crop].drop_duplicates("comp").head(half)
        same_dis = df[df.disease == row.disease].drop_duplicates("comp").head(half)
        return ([(self._load(r.file), f"same crop: {pretty(r.comp_name)}") for r in same_crop.itertuples()] +
                [(self._load(r.file), f"same disease: {pretty(r.comp_name)}") for r in same_dis.itertuples()])


def find_checkpoints(runs_dir, extra=()):
    """{display label: path} for every *.pt under runs_dir plus any extra paths."""
    paths = sorted(glob.glob(os.path.join(runs_dir, "**", "*.pt"), recursive=True))
    paths += [p for p in extra if p not in paths]
    out = {}
    for p in paths:
        label = os.path.relpath(p, runs_dir) if p.startswith(runs_dir) else p
        bm = os.path.join(os.path.dirname(p), "best_metrics.json")
        if os.path.basename(p) == "best.pt" and os.path.exists(bm):
            with open(bm) as f:
                hm = json.load(f).get("hm_top1")
            if hm is not None:
                label += f"  (HM@1 {hm * 100:.1f}%)"
        out[label] = p
    return out


class ModelRegistry:
    """Loads checkpoints on first use and keeps them in memory for instant switching."""

    def __init__(self, runs_dir, extra=(), device="auto"):
        self.runs_dir, self.extra, self.device = runs_dir, list(extra), device
        self.choices = find_checkpoints(runs_dir, self.extra)
        self.loaded = {}

    def refresh(self):
        self.choices = find_checkpoints(self.runs_dir, self.extra)
        return list(self.choices)

    def get(self, label):
        path = self.choices[label]
        if path not in self.loaded:
            self.loaded[path] = Identifier(path, self.device)
        return self.loaded[path]


def model_info(ident, path):
    m = ident.metrics
    kind = ("proposed method (vision-language composition)" if ident.is_vl
            else "multi-task CNN (Baseline 2)")
    if ident.is_vl and ident.unseen_bias:
        kind += f" · unseen bias b = {ident.unseen_bias:.2f} (chosen on training data)"
    lines = [f"**Model:** {kind}",
             f"**Backbone:** `{ident.cfg['model']['backbone']}`",
             f"**Run:** `{ident.cfg['run_name']}` · epoch {ident.epoch} · device `{ident.device}`",
             f"**File:** `{path}`"]
    if "hm_top1" in m:
        lines.append(f"**Test:** seen comp@1 {m['seen/comp_top1'] * 100:.1f}% · "
                     f"unseen comp@1 {m['unseen/comp_top1'] * 100:.1f}% · HM@1 {m['hm_top1'] * 100:.1f}%")
    return "  \n".join(lines)


def example_images(cfg, n_seen=4, n_unseen=4, seed=0):
    """A few test images (seen and unseen compositions) for one-click demo."""
    root, image_dir = cfg["data"]["root"], resolve_image_dir(cfg)
    out = []
    for name, n in [("DPD_Small_test_seen.csv", n_seen), ("DPD_Small_test_unseen.csv", n_unseen)]:
        df = read_csv(root, name).drop_duplicates("comp").sample(n, random_state=seed)
        out += [os.path.join(image_dir, f) for f in df.file]
    return out


PLACEHOLDER = "Prediction will appear here."


def build_ui(registry, default_label):
    default = registry.get(default_label)

    def identify(img, label, progress=gr.Progress(track_tqdm=True)):
        if img is None:
            gr.Warning("Upload an image or pick an example first.")
            return PLACEHOLDER, None, None, None, None, None
        return registry.get(label)(img)

    def switch_model(label, img, progress=gr.Progress(track_tqdm=True)):
        ident = registry.get(label)  # first load of a checkpoint indexes the training images
        info = model_info(ident, registry.choices[label])
        if img is None:
            return info, PLACEHOLDER, None, None, None, None, None
        return info, *ident(img)

    def refresh(label):
        choices = registry.refresh()
        return gr.update(choices=choices, value=label if label in choices else choices[0])

    with gr.Blocks(title="Plant Disease Identification") as demo:
        gr.Markdown(
            "# 🌿 Plant Disease Identification\n"
            "Upload a photo of a plant leaf. The model predicts the **crop** and the **disease**, "
            "combines them into a crop–disease class, and shows the training images it matches.")
        with gr.Group():
            with gr.Row(equal_height=True):
                model_dd = gr.Dropdown(list(registry.choices), value=default_label, label="Model",
                                       info="Checkpoints found under runs/. A model loads on first "
                                            "selection, then switching is instant.", scale=5)
                refresh_btn = gr.Button("🔄 Refresh list", scale=1, size="sm")
            info = gr.Markdown(model_info(default, registry.choices[default_label]), padding=True)
        with gr.Row():
            with gr.Column(scale=1):
                inp = gr.Image(type="pil", label="Plant image", height=320)
                with gr.Row():
                    clear = gr.ClearButton(value="Clear")
                    btn = gr.Button("Identify", variant="primary")
                gr.Examples(example_images(default.cfg), inputs=inp, label="Try an example (test set)",
                            examples_per_page=8)
            with gr.Column(scale=1):
                summary = gr.Markdown("Prediction will appear here.")
                comp = gr.Label(label="Top-5 crop–disease classes", num_top_classes=5)
                with gr.Row():
                    crop = gr.Label(label="Crop (Top-3)", num_top_classes=3)
                    dis = gr.Label(label="Disease (Top-3)", num_top_classes=3)
        gr.Markdown("## Matching training images")
        neighbours = gr.Gallery(label="Most similar training images (feature similarity)",
                                columns=4, height="auto", object_fit="cover")
        examples = gr.Gallery(label="Training examples of the predicted class",
                              columns=4, height="auto", object_fit="cover")

        outputs = [summary, comp, crop, dis, neighbours, examples]
        btn.click(identify, inputs=[inp, model_dd], outputs=outputs)
        inp.upload(identify, inputs=[inp, model_dd], outputs=outputs)
        model_dd.change(switch_model, inputs=[model_dd, inp], outputs=[info, *outputs])
        refresh_btn.click(refresh, inputs=model_dd, outputs=model_dd)
        clear.add([inp, comp, crop, dis, neighbours, examples])
        clear.click(lambda: PLACEHOLDER, outputs=summary)
    return demo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", default="runs", help="scanned recursively for *.pt checkpoints")
    ap.add_argument("--ckpt", action="append", default=[], help="extra checkpoint(s) outside runs-dir")
    ap.add_argument("--default", default="runs/vl_v4a.2_unseen_bias/best.pt",
                    help="checkpoint selected at startup (the proposed method's final version; "
                         "falls back to the first checkpoint found)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", 0)) or None,
                    help="default: $PORT, else first free port from 7860")
    a = ap.parse_args()
    registry = ModelRegistry(a.runs_dir, a.ckpt, a.device)
    if not registry.choices:
        raise SystemExit(f"no checkpoints found under {a.runs_dir}/ (or via --ckpt)")
    by_path = {os.path.normpath(p): l for l, p in registry.choices.items()}
    default_label = by_path.get(os.path.normpath(a.default), next(iter(registry.choices)))
    demo = build_ui(registry, default_label)
    demo.launch(server_port=a.port, allowed_paths=[registry.get(default_label).image_dir])


if __name__ == "__main__":
    main()
