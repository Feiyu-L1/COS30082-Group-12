"""Plant disease identification UI (Gradio) for the proposed vision-language composition model.

Upload a leaf image -> predicted crop-disease composition (Top-5), crop and disease predictions,
and the training images it matches (nearest neighbours in the model's feature space + examples of
the predicted class).

    python app/app.py                                   # runs/vl_v4a.2_unseen_bias/best.pt
    python app/app.py --ckpt path/a.pt --ckpt path/b.pt # several checkpoints, switchable in the UI

The checkpoint is the one trained in vl.ipynb (or downloaded from the GitHub release vl-v4a.2).
The unseen bias b stored in it (chosen on training data) is added to the unseen compositions'
scores, exactly as in the notebook's evaluation, and the crop / disease predictions are recomputed
from the biased composition scores. This file is self-contained: the model definition below
matches the one in vl.ipynb.
"""
import argparse
import json
import os

import gradio as gr
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T
from tqdm import tqdm

COLUMNS = ["file", "crop", "disease", "comp", "crop_name", "disease_name", "comp_name"]
CSVS = ["DPD_Small_train.csv", "DPD_Small_test_seen.csv", "DPD_Small_test_unseen.csv"]


def read_csv(root, name):
    return pd.read_csv(os.path.join(root, name), header=None, names=COLUMNS)


def label_space(root):
    """Composition table indexed by comp id (crop, disease, names, unseen flag), crop and disease names."""
    dfs = {n: read_csv(root, n) for n in CSVS}
    allrows = pd.concat(dfs.values())
    comps = (allrows.drop_duplicates("comp").set_index("comp").sort_index()
             [["crop", "disease", "crop_name", "disease_name", "comp_name"]])
    comps["unseen"] = ~comps.index.isin(set(dfs["DPD_Small_train.csv"].comp))
    crop_names = allrows.drop_duplicates("crop").set_index("crop").sort_index().crop_name
    disease_names = allrows.drop_duplicates("disease").set_index("disease").sort_index().disease_name
    return comps, crop_names, disease_names


def image_dir_of(cfg):
    d = cfg["data"]
    for key in ("cache_dir", "image_dir"):          # resized cache, if present
        if d.get(key) and os.path.isdir(d[key]):
            return d[key]
    return os.path.join(d["root"], "DPD_Small_dataset")


def get_device(name="auto"):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


class ImageDataset(Dataset):
    def __init__(self, files, image_dir, transform):
        self.files, self.image_dir, self.transform = list(files), image_dir, transform

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        return self.transform(Image.open(os.path.join(self.image_dir, self.files[i])).convert("RGB"))


def group_logsumexp(logits, group, n_groups):
    m = logits.max(dim=1, keepdim=True).values
    s = torch.zeros(logits.size(0), n_groups, device=logits.device, dtype=logits.dtype)
    s.index_add_(1, group, (logits - m).exp())
    return torch.where(s > 0, s.clamp_min(1e-30).log() + m, torch.full_like(s, -1e4))


class VLCompNet(nn.Module):
    """Same model as in vl.ipynb; buffer shapes are taken from the checkpoint."""

    def __init__(self, backbone, state):
        super().__init__()
        self.backbone = timm.create_model(backbone, pretrained=False, num_classes=0)
        w = state["proj.1.weight"]
        self.proj = nn.Sequential(nn.Dropout(0.0), nn.Linear(w.shape[1], w.shape[0]))
        for k in ("crop_emb", "disease_emb", "comp_crop", "comp_disease"):
            self.register_buffer(k, torch.zeros_like(state[k]))
        self.crop_delta = nn.Parameter(torch.zeros_like(state["crop_delta"]))
        self.disease_delta = nn.Parameter(torch.zeros_like(state["disease_delta"]))
        self.logit_scale = nn.Parameter(torch.zeros(()))
        self.load_state_dict(state)

    def forward(self, x):
        """(composition scores [B, 333], image vector [B, D])."""
        z = F.normalize(self.proj(self.backbone(x)), dim=-1)
        c = F.normalize(self.crop_emb + self.crop_delta, dim=-1)
        d = F.normalize(self.disease_emb + self.disease_delta, dim=-1)
        t = F.normalize(c[self.comp_crop] + d[self.comp_disease], dim=-1)
        return self.logit_scale.exp().clamp(max=100) * z @ t.T, z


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
        self.unseen_bias = float(ckpt.get("unseen_bias", 0.0))
        self.unseen_mask = torch.tensor(self.comps["unseen"].values, device=self.device)
        self.model = VLCompNet(cfg["model"]["backbone"], ckpt["model"]).to(self.device).eval()
        dcfg = self.model.backbone.pretrained_cfg
        size = cfg["data"]["img_size"]
        self.tf = T.Compose([T.Resize(int(round(size / 0.875))), T.CenterCrop(size), T.ToTensor(),
                             T.Normalize(dcfg["mean"], dcfg["std"])])
        self.image_dir = image_dir_of(cfg)
        self.train_df = read_csv(root, "DPD_Small_train.csv")
        self.train_feats = self._train_embeddings(ckpt_path)

    def _forward(self, x):
        """(composition, crop, disease scores, image vector), with the unseen bias applied."""
        comp, f = self.model(x)
        comp = comp + self.unseen_bias * self.unseen_mask.float()
        crop = group_logsumexp(comp, self.comp_crop, len(self.crop_names))
        dis = group_logsumexp(comp, self.comp_disease, len(self.disease_names))
        return comp, crop, dis, f

    def _train_embeddings(self, ckpt_path):
        """L2-normalised image vectors of all training images, cached next to the checkpoint."""
        cache = os.path.splitext(ckpt_path)[0] + "_train_feats.npy"
        if os.path.exists(cache) and os.path.getmtime(cache) >= os.path.getmtime(ckpt_path):
            return torch.from_numpy(np.load(cache))
        loader = DataLoader(ImageDataset(self.train_df.file, self.image_dir, self.tf), batch_size=64)
        feats = []
        with torch.no_grad():
            for x in tqdm(loader, desc="indexing training images"):
                feats.append(F.normalize(self._forward(x.to(self.device))[3], dim=1).cpu())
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


def checkpoint_choices(paths):
    """{display label: path}; the label shows the run folder and its HM@1 if known."""
    out = {}
    for p in paths:
        label = os.path.join(os.path.basename(os.path.dirname(p)), os.path.basename(p))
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

    def __init__(self, paths, device="auto"):
        self.device = device
        self.choices = checkpoint_choices(paths)
        self.loaded = {}

    def get(self, label):
        path = self.choices[label]
        if path not in self.loaded:
            self.loaded[path] = Identifier(path, self.device)
        return self.loaded[path]


def model_info(ident, path):
    m = ident.metrics
    kind = "vision-language composition model"
    if ident.unseen_bias:
        kind += f" · unseen bias b = {ident.unseen_bias:.2f} (chosen on training data)"
    lines = [f"**Model:** {kind}",
             f"**Backbone:** `{ident.cfg['model']['backbone']}`",
             f"**Epoch:** {ident.epoch} · device `{ident.device}`",
             f"**File:** `{path}`"]
    if "hm_top1" in m:
        lines.append(f"**Test:** seen comp@1 {m['seen/comp_top1'] * 100:.1f}% · "
                     f"unseen comp@1 {m['unseen/comp_top1'] * 100:.1f}% · HM@1 {m['hm_top1'] * 100:.1f}%")
    return "  \n".join(lines)


def example_images(cfg, n_seen=4, n_unseen=4, seed=0):
    """A few test images (seen and unseen compositions) for one-click demo."""
    root, image_dir = cfg["data"]["root"], image_dir_of(cfg)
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

    with gr.Blocks(title="Plant Disease Identification") as demo:
        gr.Markdown(
            "# 🌿 Plant Disease Identification\n"
            "Upload a photo of a plant leaf. The model predicts the **crop** and the **disease**, "
            "combines them into a crop–disease class, and shows the training images it matches.")
        with gr.Group():
            model_dd = gr.Dropdown(list(registry.choices), value=default_label, label="Model",
                                   info="Checkpoints given with --ckpt. A model loads on first selection, "
                                        "then switching is instant.")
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
        clear.add([inp, comp, crop, dis, neighbours, examples])
        clear.click(lambda: PLACEHOLDER, outputs=summary)
    return demo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", action="append", default=None,
                    help="checkpoint(s) to offer; default: runs/vl_v4a.2_unseen_bias/best.pt")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", 0)) or None,
                    help="default: $PORT, else first free port from 7860")
    a = ap.parse_args()
    paths = a.ckpt or ["runs/vl_v4a.2_unseen_bias/best.pt"]
    missing = [p for p in paths if not os.path.exists(p)]
    if missing:
        raise SystemExit(f"checkpoint not found: {missing} (train it in vl.ipynb or download it from "
                         "the GitHub release vl-v4a.2)")
    registry = ModelRegistry(paths, a.device)
    default_label = next(iter(registry.choices))
    demo = build_ui(registry, default_label)
    demo.launch(server_port=a.port, allowed_paths=[registry.get(default_label).image_dir])


if __name__ == "__main__":
    main()
