"""Plant disease identification UI (Gradio).

Upload a leaf image. The proposed vision-language composition model predicts the crop-disease
composition (Top-5), the crop and the disease, and shows the training images it matches.
A second tab runs the same image through all four models of the report side by side:
the proposed approach, Baseline 1, Baseline 2 and the alternative approach (not selected).

    python -m app.app                                    # proposed model only
    python -m app.app --b1-crop c.pth --b1-disease d.pth --b2 b2.pt --alt alt.pt

Every model scores the same 333 candidate compositions (323 seen + 10 unseen) with no
calibration bias, as in the report. A model whose checkpoint is not given is shown as
"not loaded" in the comparison tab; the rest of the page still works.

Checkpoint formats:
- proposed: best.pt from vl.ipynb, or the GitHub release vl-v4a.2-final (vl_v4a.2_best.pt)
- Baseline 1: the two state dicts crop_model.pth and disease_model.pth from Baseline 1's notebook
  (torchvision convnext_tiny with a Dropout + Linear head)
- Baseline 2: best.pt of the multi-task network (shared timm backbone, crop and disease heads);
  scored with horizontal-flip test-time augmentation, as in its final evaluation
- alternative approach: best.pt from member_c_visual_composition/train.py
"""
import argparse
import html
import os
import urllib.parse

import gradio as gr
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models as tv_models
from torchvision import transforms as T
from torchvision.transforms import InterpolationMode
from tqdm import tqdm

COLUMNS = ["file", "crop", "disease", "comp", "crop_name", "disease_name", "comp_name"]
SPLITS = {"train": "DPD_Small_train.csv", "test_seen": "DPD_Small_test_seen.csv",
          "test_unseen": "DPD_Small_test_unseen.csv"}
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
N_NEIGHBOURS = 8
N_CLASS_EXAMPLES = 8
N_COMPARE_EXAMPLES = 4


def pretty(name):
    return str(name).replace("_", " ")


def get_device(name="auto"):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


# --------------------------------------------------------------------------- data

class LabelSpace:
    """The 333 candidate compositions (index order = composition id), names, and test labels."""

    def __init__(self, root, image_dir):
        self.root, self.image_dir = root, image_dir
        dfs = {k: pd.read_csv(os.path.join(root, v), header=None, names=COLUMNS) for k, v in SPLITS.items()}
        self.train = dfs["train"]
        allrows = pd.concat(dfs.values())
        self.comps = (allrows.drop_duplicates("comp").set_index("comp").sort_index()
                      [["crop", "disease", "crop_name", "disease_name", "comp_name"]])
        self.comps["unseen"] = ~self.comps.index.isin(set(self.train.comp))
        self.crop_names = allrows.drop_duplicates("crop").set_index("crop").sort_index().crop_name
        self.disease_names = allrows.drop_duplicates("disease").set_index("disease").sort_index().disease_name
        # candidate i <-> (crop id, disease id)
        self.comp_crop = torch.tensor(self.comps.crop.values)
        self.comp_disease = torch.tensor(self.comps.disease.values)
        # file name -> (composition id, split) for test images, to show the true label of examples
        self.truth = {}
        for split in ("test_seen", "test_unseen"):
            for r in dfs[split].itertuples():
                self.truth[os.path.basename(r.file)] = (r.comp, split)

    def names(self, i):
        """(crop, disease, unseen?) of candidate i, for display."""
        row = self.comps.iloc[i]
        return pretty(row.crop_name).capitalize(), pretty(row.disease_name).capitalize(), bool(row.unseen)

    def comp_label(self, i):
        crop, dis, unseen = self.names(i)
        return f"{crop} — {dis}" + (" (unseen combination)" if unseen else "")

    def class_examples(self, i, n):
        """(file, caption, comp id) of training images of candidate i; for an unseen composition, the same
        crop with other diseases and the same disease on other crops."""
        row, df = self.comps.iloc[i], self.train
        if not row.unseen:
            sel = df[df.comp == self.comps.index[i]].head(n)
            return [(r.file, pretty(r.comp_name), r.comp) for r in sel.itertuples()]
        half = n // 2
        same_crop = df[df.crop == row.crop].drop_duplicates("comp").head(half)
        same_dis = df[df.disease == row.disease].drop_duplicates("comp").head(n - half)
        return ([(r.file, f"same crop · {pretty(r.comp_name)}", r.comp) for r in same_crop.itertuples()] +
                [(r.file, f"same disease · {pretty(r.comp_name)}", r.comp) for r in same_dis.itertuples()])

    def examples(self, split, n=5, seed=0):
        """n test images of different compositions from one split, for one-click demo."""
        df = pd.read_csv(os.path.join(self.root, SPLITS[split]), header=None, names=COLUMNS)
        df = df.drop_duplicates("comp").sample(min(n, df.comp.nunique()), random_state=seed)
        return [os.path.join(self.image_dir, f) for f in df.file]


class ImageDataset(Dataset):
    def __init__(self, files, image_dir, transform):
        self.files, self.image_dir, self.transform = list(files), image_dir, transform

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        return self.transform(Image.open(os.path.join(self.image_dir, self.files[i])).convert("RGB"))


def head_scores(crop_logits, disease_logits, labels):
    """log P(crop) + log P(disease) for every candidate composition: [B, 333]."""
    lc = F.log_softmax(crop_logits.float(), dim=1)
    ld = F.log_softmax(disease_logits.float(), dim=1)
    return lc[:, labels.comp_crop.to(lc.device)] + ld[:, labels.comp_disease.to(ld.device)]


def eval_transform(size, mean, std, interpolation=InterpolationMode.BILINEAR):
    return T.Compose([T.Resize(int(round(size / 0.875)), interpolation=interpolation), T.CenterCrop(size),
                      T.ToTensor(), T.Normalize(mean, std)])


# --------------------------------------------------------------------------- models

def group_logsumexp(logits, group, n_groups):
    m = logits.max(dim=1, keepdim=True).values
    s = torch.zeros(logits.size(0), n_groups, device=logits.device, dtype=logits.dtype)
    s.index_add_(1, group, (logits - m).exp())
    return torch.where(s > 0, s.clamp_min(1e-30).log() + m, torch.full_like(s, -1e4))


class VLCompNet(nn.Module):
    """Proposed approach: image vector vs text vectors of crop + disease (same as vl.ipynb)."""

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


class Proposed:
    name = "Proposed approach (Vision-language)"
    short = "composition model (ConvNeXt V2-T image encoder + text vectors of crop and disease)"

    def __init__(self, path, labels, device):
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        self.path, self.labels, self.device = path, labels, device
        self.epoch, self.metrics = ckpt.get("epoch"), ckpt.get("metrics", {})
        self.backbone_name = ckpt["config"]["model"]["backbone"]
        self.model = VLCompNet(self.backbone_name, ckpt["model"]).to(device).eval()
        cfg = self.model.backbone.pretrained_cfg
        self.tf = eval_transform(ckpt["config"]["data"]["img_size"], cfg["mean"], cfg["std"])
        self.comp_crop = labels.comp_crop.to(device)
        self.comp_disease = labels.comp_disease.to(device)
        self.train_feats = self._train_embeddings()

    @torch.no_grad()
    def _forward(self, x):
        """Composition, crop and disease scores and the image vector (no calibration bias)."""
        comp, z = self.model(x)
        crop = group_logsumexp(comp, self.comp_crop, len(self.labels.crop_names))
        dis = group_logsumexp(comp, self.comp_disease, len(self.labels.disease_names))
        return comp, crop, dis, z

    def _train_embeddings(self):
        """Image vectors of all 8000 training images, cached next to the checkpoint."""
        cache = os.path.splitext(self.path)[0] + "_train_feats.npy"
        if os.path.exists(cache) and os.path.getmtime(cache) >= os.path.getmtime(self.path):
            return torch.from_numpy(np.load(cache))
        loader = DataLoader(ImageDataset(self.labels.train.file, self.labels.image_dir, self.tf), batch_size=64)
        feats = [self._forward(x.to(self.device))[3].cpu() for x in tqdm(loader, desc="indexing training images")]
        feats = torch.cat(feats)
        np.save(cache, feats.numpy())
        return feats

    def scores(self, img):
        return self._forward(self.tf(img).unsqueeze(0).to(self.device))[0][0].cpu()

    def full(self, img):
        comp, crop, dis, z = self._forward(self.tf(img).unsqueeze(0).to(self.device))
        sims = self.train_feats @ z[0].cpu()
        return comp[0].cpu(), crop[0].cpu(), dis[0].cpu(), sims


class Baseline1:
    name = "Baseline 1"
    short = "two independent CNNs (ConvNeXt V2-T), one for crop and one for disease"

    def __init__(self, crop_path, disease_path, labels, device):
        self.labels, self.device, self.path = labels, device, f"{crop_path} + {disease_path}"
        self.epoch, self.metrics = None, {}
        self.crop_net = self._build(crop_path)
        self.disease_net = self._build(disease_path)
        self.tf = T.Compose([T.Resize((224, 224)), T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])

    def _build(self, path):
        state = torch.load(path, map_location="cpu", weights_only=False)
        state = state.get("model", state) if isinstance(state, dict) and "model" in state else state
        if "head.fc.weight" in state:  # current version: timm ConvNeXt V2-Tiny
            m = timm.create_model("convnextv2_tiny.fcmae_ft_in1k", pretrained=False,
                                  num_classes=state["head.fc.weight"].shape[0])
            m.load_state_dict(state)
            return m.to(self.device).eval()
        n = state["classifier.2.1.weight"].shape[0]  # earlier version: torchvision ConvNeXt-Tiny
        m = tv_models.convnext_tiny(weights=None)
        m.classifier[2] = nn.Sequential(nn.Dropout(0.0), nn.Linear(m.classifier[2].in_features, n))
        m.load_state_dict(state)
        return m.to(self.device).eval()

    @torch.no_grad()
    def scores(self, img):
        x = self.tf(img).unsqueeze(0).to(self.device)
        return head_scores(self.crop_net(x), self.disease_net(x), self.labels)[0].cpu()


class MultiTaskNet(nn.Module):
    """Baseline 2: shared timm backbone with a crop head and a disease head."""

    def __init__(self, backbone, num_crops, num_diseases):
        super().__init__()
        self.backbone = timm.create_model(backbone, pretrained=False, num_classes=0)
        dim = self.backbone.num_features
        self.crop_head = nn.Sequential(nn.Dropout(0.0), nn.Linear(dim, num_crops))
        self.disease_head = nn.Sequential(nn.Dropout(0.0), nn.Linear(dim, num_diseases))

    def forward(self, x):
        f = self.backbone(x)
        return self.crop_head(f), self.disease_head(f)


class Baseline2:
    name = "Baseline 2"
    short = "multi-task network (shared ConvNeXt V2-T, crop head + disease head)"

    def __init__(self, path, labels, device, tta=False):
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        self.path, self.labels, self.device, self.tta = path, labels, device, tta
        self.epoch, self.metrics = ckpt.get("epoch"), ckpt.get("metrics", {})
        state = ckpt.get("ema") or ckpt["model"]
        self.model = MultiTaskNet(ckpt["config"]["model"]["backbone"], state["crop_head.1.weight"].shape[0],
                                  state["disease_head.1.weight"].shape[0])
        self.model.load_state_dict(state)
        self.model.to(device).eval()
        cfg = self.model.backbone.pretrained_cfg
        self.tf = eval_transform(ckpt["config"]["data"]["img_size"], cfg["mean"], cfg["std"])

    @torch.no_grad()
    def scores(self, img):
        x = self.tf(img).unsqueeze(0).to(self.device)
        crop, dis = self.model(x)
        if self.tta:  # average the logits of the image and its mirror image
            crop_f, dis_f = self.model(torch.flip(x, dims=[3]))
            crop, dis = (crop + crop_f) / 2, (dis + dis_f) / 2
        return head_scores(crop, dis, self.labels)[0].cpu()


class AltNet(nn.Module):
    """Alternative approach: shared ConvNeXt V2-T, crop and disease projections and classifiers."""

    def __init__(self, config, num_crops, num_diseases):
        super().__init__()
        self.backbone = timm.create_model(config["backbone"]["model_name"], pretrained=False, num_classes=0)
        dim, feat = config["training"]["projection_dim"], self.backbone.num_features

        def projection():
            return nn.Sequential(nn.Linear(feat, dim), nn.GELU(), nn.Linear(dim, dim))
        self.crop_projection, self.disease_projection = projection(), projection()
        self.classifier_input = config["training"].get("classifier_input", "projection")
        cls_dim = feat if self.classifier_input == "backbone" else dim
        self.crop_classifier = nn.Linear(cls_dim, num_crops)
        self.disease_classifier = nn.Linear(cls_dim, num_diseases)

    def forward(self, x):
        f = self.backbone(x)
        if self.classifier_input == "backbone":
            return self.crop_classifier(f), self.disease_classifier(f)
        return self.crop_classifier(self.crop_projection(f)), self.disease_classifier(self.disease_projection(f))


class Alternative:
    name = "Alternative approach (not selected)"
    short = "shared ConvNeXt V2-T with separate crop and disease classifiers"

    def __init__(self, path, labels, device):
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        self.path, self.labels, self.device = path, labels, device
        self.epoch, self.metrics = ckpt.get("epoch"), ckpt.get("metrics", {})
        config, vocab = ckpt["config"], ckpt["vocabulary"]
        self.model = AltNet(config, len(vocab["crop"]), len(vocab["disease"]))
        self.model.load_state_dict(ckpt["model"], strict=False)
        self.model.to(device).eval()
        # the checkpoint has its own class order; map it onto the dataset's crop / disease ids
        crop_index = {v["original_id"]: v["index"] for v in vocab["crop"]}
        dis_index = {v["original_id"]: v["index"] for v in vocab["disease"]}
        self.crop_idx = torch.tensor([crop_index[int(c)] for c in labels.comps.crop])
        self.dis_idx = torch.tensor([dis_index[int(d)] for d in labels.comps.disease])
        pre = ckpt["pretrained_config"]
        interp = InterpolationMode.BILINEAR if "augment" in config else InterpolationMode.BICUBIC
        self.tf = eval_transform(config["training"]["image_size"], pre["mean"], pre["std"], interp)

    @torch.no_grad()
    def scores(self, img):
        crop, dis = self.model(self.tf(img).unsqueeze(0).to(self.device))
        lc, ld = F.log_softmax(crop.float(), 1)[0].cpu(), F.log_softmax(dis.float(), 1)[0].cpu()
        return lc[self.crop_idx] + ld[self.dis_idx]


# --------------------------------------------------------------------------- app logic

def truth_of(labels, path):
    """True candidate index and split if the image is a test-set image, else None."""
    hit = labels.truth.get(os.path.basename(path or ""))
    if hit is None:
        return None
    comp, split = hit
    return int(labels.comps.index.get_loc(comp)), split


def esc(text):
    return html.escape(str(text))


def file_url(path):
    return "/gradio_api/file=" + urllib.parse.quote(os.path.abspath(path))


def bar(p, kind="accent"):
    return (f'<div class="pd-bar"><div class="pd-bar-fill pd-{kind}" style="width:{max(p * 100, 1):.1f}%"></div>'
            f'</div><span class="pd-pct">{p * 100:.1f}%</span>')


def badge(text, kind):
    return f'<span class="pd-badge pd-badge-{kind}">{esc(text)}</span>'


def pred_name(lb, i, truth=None, sep=" · "):
    """Crop and disease of candidate i; with a known true label, each is green if right and red if wrong."""
    c, d, _ = lb.names(i)
    if truth is None:
        return f'<span class="pd-pred">{esc(c)}{sep}{esc(d)}</span>'
    pr, tr = lb.comps.iloc[i], lb.comps.iloc[truth[0]]
    tag = lambda text, ok: f'<span class="pd-{"right" if ok else "wrong"}">{esc(text)}</span>'
    return f'<span class="pd-pred">{tag(c, pr.crop == tr.crop)}{sep}{tag(d, pr.disease == tr.disease)}</span>'


def tag_of(lb, i):
    """Small 'seen' / 'unseen' tag of candidate i."""
    return badge("unseen", "unseen-sm") if lb.names(i)[2] else badge("seen", "seen-sm")


def verdict(truth_idx, top_idx):
    if truth_idx == top_idx[0]:
        return badge("✓ Correct", "ok")
    if truth_idx in top_idx:
        return badge(f"In Top-5 (rank {top_idx.index(truth_idx) + 1})", "warn")
    return badge("✗ Wrong", "bad")


def image_grid(items, image_dir, small=False):
    """Thumbnails (file, caption, comp id) with full captions underneath (not cut off)."""
    cells = "".join(
        f'<figure data-comp="{int(k)}"><img src="{file_url(os.path.join(image_dir, f))}" loading="lazy" '
        f'alt="{esc(c)}"><figcaption>{esc(c)}</figcaption></figure>' for f, c, k in items)
    return f'<div class="pd-grid{" pd-grid-small" if small else ""}">{cells}</div>'


def truth_line(labels, truth, extra=""):
    """'True label' row; the label is a link that scrolls to its training images and highlights them."""
    t, split = truth
    tc, td, _ = labels.names(t)
    return (f'<div class="pd-truth"><span class="pd-label">True label</span> '
            f'<a class="pd-jump" data-comp="{int(labels.comps.index[t])}" '
            f'title="Show the training images of this class">{esc(tc)} · {esc(td)}</a> '
            f'<span class="pd-muted">({"unseen" if split == "test_unseen" else "seen"} test set)</span> '
            f'{extra}</div>')


def model_footer(m):
    met = m.metrics or {}
    text = esc(m.short)
    if "seen/comp_top1" in met and "unseen/comp_top1" in met:
        s, u = met["seen/comp_top1"], met["unseen/comp_top1"]
        hm = 2 * s * u / (s + u) if s + u else 0.0
        text += (f" · test accuracy: seen {s * 100:.1f}%, unseen {u * 100:.1f}%, "
                 f"harmonic mean {hm * 100:.1f}%")
    return f'<div class="pd-muted">{text}</div>'


EMPTY_RESULT = ('<div class="pd-empty">Upload a leaf photo or click an example on the left '
                'to see the prediction.</div>')
EMPTY_COMPARE = '<div class="pd-empty">Run a prediction to compare the models on the same image.</div>'
EMPTY_IMAGES = '<div class="pd-empty pd-empty-small">Matching training images will appear here.</div>'


class App:
    def __init__(self, labels, proposed, others):
        self.labels, self.proposed = labels, proposed
        self.models = [proposed] + [m for m in others if m is not None]
        self.missing = [n for n, m in zip(("Baseline 1", "Baseline 2", "Alternative approach (not selected)"),
                                          others) if m is None]

    def _ranked(self, logits, names, k):
        p = logits.softmax(0)
        top = p.topk(k)
        return [(names(i), v) for v, i in zip(top.values.tolist(), top.indices.tolist())]

    def identify(self, path):
        """(result card, nearest training images, examples of the predicted class) as HTML."""
        lb = self.labels
        img = Image.open(path).convert("RGB")
        truth = truth_of(lb, path)
        comp, crop, dis, sims = self.proposed.full(img)
        p = comp.softmax(0)
        top = p.topk(5)
        top_idx, top_p = top.indices.tolist(), top.values.tolist()
        best = top_idx[0]
        crop_name, dis_name, unseen = lb.names(best)

        head = (f'<div class="pd-label">Prediction</div>'
                f'<div class="pd-title">{pred_name(lb, best, truth, " <span class=pd-sep>·</span> ")}</div>'
                f'<div class="pd-row">'
                + (badge("Unseen combination", "unseen") if unseen else badge("Seen in training", "seen"))
                + f'<span class="pd-conf">Confidence <b>{top_p[0] * 100:.1f}%</b></span></div>')

        notes = ""
        if truth is not None:
            notes += truth_line(lb, truth, verdict(truth[0], top_idx))
        if unseen:
            notes += ('<div class="pd-note">This crop–disease pair never appears in the training images. '
                      'The model composed it from the crop and the disease it learned separately.</div>')
        if top_p[0] < 0.3:
            notes += '<div class="pd-note pd-note-warn">Low confidence: check the other candidates below.</div>'

        rows = ""
        for r, (i, v) in enumerate(zip(top_idx, top_p), 1):
            c, d, u = lb.names(i)
            hl = " pd-hl" if truth is not None and i == truth[0] else ""
            rows += (f'<tr class="{hl.strip()}"><td class="pd-rank">{r}</td>'
                     f'<td>{pred_name(lb, i, truth)} {tag_of(lb, i)}</td>'
                     f'<td class="pd-bar-cell">{bar(v)}</td></tr>')
        top5 = (f'<div class="pd-section">Top-5 crop–disease classes</div>'
                f'<table class="pd-table">{rows}</table>')

        def mini(title, ranked):
            items = "".join(f'<tr><td>{esc(n)}</td><td class="pd-bar-cell">{bar(v, "soft")}</td></tr>'
                            for n, v in ranked)
            return f'<div><div class="pd-section">{title}</div><table class="pd-table">{items}</table></div>'
        heads = ('<div class="pd-two">'
                 + mini("Crop (Top-3)", self._ranked(crop, lambda i: pretty(lb.crop_names.iloc[i]).capitalize(), 3))
                 + mini("Disease (Top-3)",
                        self._ranked(dis, lambda i: pretty(lb.disease_names.iloc[i]).capitalize(), 3))
                 + '</div>')

        card = f'<div class="pd-card">{head}{notes}{top5}{heads}{model_footer(self.proposed)}</div>'

        nn_idx = sims.topk(N_NEIGHBOURS).indices.tolist()
        neighbours = image_grid([(lb.train.file[i], f"{pretty(lb.train.comp_name[i])} (similarity {sims[i]:.2f})",
                                  lb.train.comp[i]) for i in nn_idx], lb.image_dir)
        what = ("training images of the same crop and of the same disease (this pair has none)" if unseen
                else f"training images of {crop_name.lower()} · {dis_name.lower()}")
        same = truth is not None and truth[0] == best
        examples = (f'<div{" data-pd-truth" if same else ""}><div class="pd-muted pd-sub">Predicted class: '
                    f'{esc(what)}</div>' + image_grid(lb.class_examples(best, N_CLASS_EXAMPLES), lb.image_dir)
                    + '</div>')
        truth_block = ""
        if truth is not None and not same:  # wrong prediction: also show what the true class looks like
            tc, td, tu = lb.names(truth[0])
            what = ("training images of the same crop and of the same disease (this pair has none)" if tu
                    else f"training images of {tc.lower()} · {td.lower()}")
            truth_block = (f'<div data-pd-truth><div class="pd-section">Training examples of the true label</div>'
                           f'<div class="pd-muted pd-sub">True label: {esc(what)}</div>'
                           + image_grid(lb.class_examples(truth[0], N_CLASS_EXAMPLES), lb.image_dir)
                           .replace('class="pd-grid"', 'class="pd-grid pd-grid-wide"', 1) + '</div>')
        return card, neighbours, examples, truth_block

    def compare(self, path):
        lb = self.labels
        img = Image.open(path).convert("RGB")
        truth = truth_of(lb, path)
        rows, cards = "", ""
        for m in self.models:
            p = m.scores(img).softmax(0)
            top = p.topk(5)
            idx, val = top.indices.tolist(), top.values.tolist()
            c, d, u = lb.names(idx[0])
            res = verdict(truth[0], idx) if truth is not None else ""
            rows += (f'<tr><td><b>{esc(m.name)}</b></td>'
                     f'<td>{pred_name(lb, idx[0], truth)} {tag_of(lb, idx[0])}</td>'
                     f'<td class="pd-bar-cell">{bar(val[0])}</td><td>{res}</td></tr>')
            top5 = "".join(
                f'<tr class="{"pd-hl" if truth is not None and i == truth[0] else ""}">'
                f'<td>{k}. {pred_name(lb, i, truth)} {tag_of(lb, i)}</td><td class="pd-bar-cell">{bar(v, "soft")}</td></tr>'
                for k, (i, v) in enumerate(zip(idx, val), 1))
            cards += (f'<div class="pd-card pd-mcard"><div class="pd-mname">{esc(m.name)}</div>'
                      f'<div class="pd-muted pd-sub">Top-5 predictions</div>'
                      f'<table class="pd-table">{top5}</table>'
                      f'<div class="pd-muted pd-sub">Training images of its Top-1 class</div>'
                      + image_grid(lb.class_examples(idx[0], N_COMPARE_EXAMPLES), lb.image_dir, small=True)
                      + '</div>')
        head = ""
        if truth is not None:
            head = truth_line(lb, truth)
        missing = ""
        if self.missing:
            missing = (f'<div class="pd-muted pd-sub">Not loaded yet (checkpoint not given): '
                       f'{esc(", ".join(self.missing))}.</div>')
        table = ('<table class="pd-table pd-cmp"><tr><th>Model</th><th>Top-1 prediction</th><th>Confidence</th>'
                 + ('<th>Result</th>' if truth is not None else '<th></th>') + f'</tr>{rows}</table>')
        return (f'<div class="pd-card">{head}{table}'
                f'<div class="pd-muted pd-sub">All models rank the same 333 crop–disease classes '
                f'with no calibration bias.</div>{missing}</div><div class="pd-mgrid">{cards}</div>')


CSS = """
.gradio-container {max-width: 1400px !important; margin: auto;}
#pd-header h1 {font-size: 1.9rem; margin-bottom: .2rem;}
#pd-header p {font-size: 1rem; color: var(--body-text-color-subdued); margin-top: 0;}
.pd-card {background: var(--block-background-fill); border: 1px solid var(--border-color-primary);
  border-radius: 12px; padding: 18px 20px; margin-bottom: 14px; font-size: 15px; line-height: 1.5;}
.pd-empty {padding: 48px 20px; text-align: center; color: var(--body-text-color-subdued);
  border: 1px dashed var(--border-color-primary); border-radius: 12px; font-size: 15px;}
.pd-empty-small {padding: 20px;}
.pd-label {font-size: 12px; text-transform: uppercase; letter-spacing: .06em;
  color: var(--body-text-color-subdued); font-weight: 600;}
.pd-title {font-size: 30px; font-weight: 700; line-height: 1.2; margin: 4px 0 10px;}
.pd-sep {color: var(--body-text-color-subdued); font-weight: 400;}
.pd-row {display: flex; align-items: center; gap: 14px; flex-wrap: wrap; margin-bottom: 12px;}
.pd-conf {font-size: 16px;} .pd-conf b {font-size: 20px;}
.pd-badge {display: inline-block; padding: 3px 10px; border-radius: 999px; font-size: 13px; font-weight: 600;
  white-space: nowrap;}
.pd-badge-seen {background: rgba(100,116,139,.15); color: var(--body-text-color);}
.pd-badge-unseen {background: rgba(217,119,6,.18); color: #b45309;}
.pd-badge-unseen-sm {background: rgba(217,119,6,.18); color: #b45309; font-size: 11px; padding: 1px 7px;}
.pd-badge-seen-sm {background: rgba(100,116,139,.15); color: var(--body-text-color); font-size: 11px; padding: 1px 7px;}
.pd-badge-ok {background: rgba(22,163,74,.16); color: #15803d;}
.pd-badge-warn {background: rgba(217,119,6,.18); color: #b45309;}
.pd-badge-bad {background: rgba(220,38,38,.14); color: #b91c1c;}
.dark .pd-badge-unseen, .dark .pd-badge-unseen-sm, .dark .pd-badge-warn {color: #fbbf24;}
.dark .pd-badge-ok {color: #4ade80;} .dark .pd-badge-bad {color: #f87171;}
.pd-truth {padding: 10px 12px; border-radius: 8px; background: var(--background-fill-secondary);
  margin-bottom: 10px; display: flex; gap: 8px; align-items: center; flex-wrap: wrap;}
.pd-note {padding: 9px 12px; border-left: 3px solid #d97706; background: rgba(217,119,6,.08);
  border-radius: 4px; margin-bottom: 10px; font-size: 14px;}
.pd-note-warn {border-left-color: #dc2626; background: rgba(220,38,38,.07);}
.pd-section {font-weight: 700; font-size: 15px; margin: 16px 0 6px;}
.pd-table {width: 100%; border-collapse: collapse; font-size: 15px; border: none !important; margin: 0;}
.pd-table td, .pd-table th {border-left: none !important; border-right: none !important;
  border-top: none !important; background: transparent;}
.pd-table tr {border: none !important;}
.pd-table td, .pd-table th {padding: 7px 8px; border-bottom: 1px solid var(--border-color-primary);
  text-align: left; vertical-align: middle;}
.pd-table th {font-size: 12px; text-transform: uppercase; letter-spacing: .05em;
  color: var(--body-text-color-subdued);}
.pd-table tr:last-child td {border-bottom: none;}
.pd-table tr.pd-hl td {background: rgba(22,163,74,.10);}
.pd-right {color: #15803d; font-weight: 600;} .pd-wrong {color: #b91c1c; font-weight: 600;}
.dark .pd-right {color: #4ade80;} .dark .pd-wrong {color: #f87171;}
.pd-cmp td:first-child {min-width: 160px;}
.pd-rank {width: 28px; color: var(--body-text-color-subdued); font-weight: 600;}
.pd-bar-cell {width: 42%; white-space: nowrap;}
.pd-bar {display: inline-block; width: calc(100% - 64px); height: 10px; border-radius: 5px;
  background: var(--background-fill-secondary); vertical-align: middle; overflow: hidden;}
.pd-bar-fill {height: 100%; border-radius: 5px;}
.pd-accent {background: #16a34a;} .pd-soft {background: #60a5fa;}
.pd-pct {display: inline-block; width: 58px; text-align: right; font-variant-numeric: tabular-nums;
  font-weight: 600;}
.pd-two {display: grid; grid-template-columns: 1fr 1fr; gap: 18px;}
.pd-muted {color: var(--body-text-color-subdued); font-size: 13px;}
.pd-card > .pd-muted:last-child {margin-top: 14px;}
.pd-sub {margin: 8px 0;}
.pd-grid {display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px;}
.pd-grid-small {grid-template-columns: repeat(4, 1fr); gap: 8px;}
.pd-grid-wide {grid-template-columns: repeat(8, 1fr);}
.pd-grid figure {margin: 0;}
.pd-grid img {width: 100%; aspect-ratio: 1; object-fit: cover; border-radius: 8px; display: block;}
.pd-grid figcaption {font-size: 13px; margin-top: 4px; line-height: 1.3;}
.pd-grid-small figcaption {font-size: 12px;}
.pd-mgrid {display: grid; grid-template-columns: 1fr; gap: 14px;}
.pd-pred {white-space: nowrap;}
.pd-mname {font-weight: 700; font-size: 16px; margin-bottom: 6px;}
.pd-mcard .pd-bar-cell {width: 40%;}
.pd-cmp .pd-bar-cell {width: 28%;}
.pd-jump {cursor: pointer; font-weight: 700; color: inherit !important; text-decoration: underline dotted;
  text-underline-offset: 4px;}
.pd-jump:hover {color: #16a34a !important; text-decoration-style: solid;}
.pd-jump::after {content: " ↓"; font-weight: 400; color: var(--body-text-color-subdued);}
.pd-grid figure img {outline: 0 solid transparent; transition: outline-color .3s;}
.pd-grid figure.pd-glow img {outline: 4px solid #f59e0b; outline-offset: 3px; animation: pd-pulse 1s ease-in-out 3;}
.pd-grid figure.pd-glow figcaption {font-weight: 700; color: #b45309;}
.dark .pd-grid figure.pd-glow figcaption {color: #fbbf24;}
@keyframes pd-pulse {50% {outline-color: rgba(245, 158, 11, .25);}}
@media (max-width: 700px) {.pd-two {grid-template-columns: 1fr;} .pd-grid {grid-template-columns: repeat(2, 1fr);}
  .pd-title {font-size: 24px;}}
"""


# Clicking the true label scrolls to the training images of that class and highlights them.
HEAD = """<script>
document.addEventListener('click', (e) => {
  const link = e.target.closest('.pd-jump');
  if (!link) return;
  e.preventDefault();
  document.querySelectorAll('.pd-glow').forEach((f) => f.classList.remove('pd-glow'));
  const sel = `figure[data-comp="${link.dataset.comp}"], [data-pd-truth] figure`;
  const figs = [...document.querySelectorAll(sel)].filter((f) => f.offsetParent !== null);
  if (!figs.length) return;
  figs.forEach((f) => f.classList.add('pd-glow'));
  const block = [...document.querySelectorAll('[data-pd-truth]')].find((b) => b.offsetParent !== null);
  (block || figs[0]).scrollIntoView({behavior: 'smooth', block: 'center'});
});
</script>"""


def build_ui(app):
    lb = app.labels
    with gr.Blocks(title="Plant Disease Identification") as demo:
        gr.Markdown("# 🌿 Plant Disease Identification\n"
                    "Upload a photo of a plant leaf. The model names the **crop** and the **disease**, "
                    "including crop–disease pairs it never saw in training, and shows the training "
                    "images that match.", elem_id="pd-header")
        with gr.Row(equal_height=False):
            with gr.Column(scale=4, min_width=320) as left:
                inp = gr.Image(type="filepath", label="Leaf photo", height=340, sources=["upload", "clipboard"])
                with gr.Row():
                    clear = gr.Button("Clear", variant="secondary")
                    btn = gr.Button("Identify", variant="primary")
            with gr.Column(scale=6, min_width=420):
                with gr.Tabs():
                    with gr.Tab("Result · Proposed approach (Vision-language)"):
                        result = gr.HTML(EMPTY_RESULT)
                    with gr.Tab("Compare models"):
                        compare = gr.HTML(EMPTY_COMPARE)
        gr.Markdown("### Matching training images")
        with gr.Row(equal_height=False):
            with gr.Column():
                gr.Markdown("**Most similar training images** (similarity in the model's feature space)")
                neighbours = gr.HTML(EMPTY_IMAGES)
            with gr.Column():
                gr.Markdown("**Training examples of the predicted class**")
                examples = gr.HTML(EMPTY_IMAGES)
        truth_imgs = gr.HTML("")

        outputs = [result, neighbours, examples, truth_imgs, compare]

        def run(path):
            if path is None:
                gr.Warning("Upload an image or pick an example first.")
                return EMPTY_RESULT, EMPTY_IMAGES, EMPTY_IMAGES, "", EMPTY_COMPARE
            return (*app.identify(path), app.compare(path))

        btn.click(run, inputs=inp, outputs=outputs)
        inp.upload(run, inputs=inp, outputs=outputs)
        clear.click(lambda: (None, EMPTY_RESULT, EMPTY_IMAGES, EMPTY_IMAGES, "", EMPTY_COMPARE),
                    outputs=[inp] + outputs)
        with left:  # clicking an example runs the models straight away
            for split, title in (("test_seen", "Examples · seen crop–disease pairs"),
                                 ("test_unseen", "Examples · unseen pairs (never in training)")):
                gr.Examples(lb.examples(split), inputs=inp, outputs=outputs, fn=run, run_on_click=True,
                            cache_examples=False, label=title, examples_per_page=5)
    return demo


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vl", default="runs/vl_v4a.2_bestseen/best.pt", help="proposed model checkpoint")
    ap.add_argument("--b1-crop", default="checkpoints/b1/crop_model.pth", help="Baseline 1 crop network")
    ap.add_argument("--b1-disease", default="checkpoints/b1/disease_model.pth", help="Baseline 1 disease network")
    ap.add_argument("--b2", default="checkpoints/b2/best.pt", help="Baseline 2 checkpoint")
    ap.add_argument("--b2-tta", action="store_true", help="average Baseline 2 logits over a flipped copy")
    ap.add_argument("--alt", default="checkpoints/alt/best.pt", help="alternative approach checkpoint")
    ap.add_argument("--data-root", default="data/DPD_Small", help="folder with the three csv files")
    ap.add_argument("--image-dir", default=None,
                    help="image folder; default data/cache_256 if present, else <data-root>/DPD_Small_dataset")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", 0)) or None,
                    help="default: $PORT, else the first free port from 7860")
    a = ap.parse_args()

    image_dir = a.image_dir or ("data/cache_256" if os.path.isdir("data/cache_256")
                                else os.path.join(a.data_root, "DPD_Small_dataset"))
    if not os.path.exists(a.vl):
        raise SystemExit(f"proposed model checkpoint not found: {a.vl} (train it in vl.ipynb or download "
                         "vl_v4a.2_best.pt from the GitHub release vl-v4a.2-final)")
    device = get_device(a.device)
    labels = LabelSpace(a.data_root, image_dir)
    proposed = Proposed(a.vl, labels, device)

    def optional(build, *paths):
        if not all(os.path.exists(p) for p in paths):
            print(f"not loaded (file missing): {', '.join(paths)}")
            return None
        return build()

    others = [optional(lambda: Baseline1(a.b1_crop, a.b1_disease, labels, device), a.b1_crop, a.b1_disease),
              optional(lambda: Baseline2(a.b2, labels, device, tta=a.b2_tta), a.b2),
              optional(lambda: Alternative(a.alt, labels, device), a.alt)]
    demo = build_ui(App(labels, proposed, others))
    demo.launch(server_port=a.port, allowed_paths=[os.path.abspath(image_dir)], css=CSS, head=HEAD,
                theme=gr.themes.Soft(primary_hue="green", font=["-apple-system", "Segoe UI", "Helvetica Neue", "Arial", "sans-serif"]))


if __name__ == "__main__":
    main()
