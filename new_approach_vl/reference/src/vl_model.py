"""Proposed method: semantic (vision-language) composition embedding.

Image side: the same ConvNeXt V2-Tiny backbone as the baselines, plus a linear projection
into the text-embedding space.
Class side: every crop-disease composition gets a vector built from frozen CLIP text
embeddings of the crop name and the disease's visual description. A small composer network
combines the two, so an unseen composition gets a vector without any image of it.
Score: cosine similarity between the image vector and each composition vector, times a
learnable scale.
"""
import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F


def load_text_embeddings(path, crop_key="crop", disease_key="dis_desc", comp_key=None,
                         center=True, random_seed=None):
    """Return (crop [C,D], disease [Dn,D], comp [K,D] or None) as float tensors.

    center: subtract the mean vector before normalising. CLIP text vectors all point in a
    similar direction (cosine 0.8-0.99), so centring spreads them out.
    random_seed: replace every vector by a random one (control experiment).
    """
    z = np.load(path)
    arrs = [z[crop_key], z[disease_key], z[comp_key] if comp_key else None]
    out = []
    for a in arrs:
        if a is None:
            out.append(None)
            continue
        t = torch.tensor(a, dtype=torch.float32)
        if random_seed is not None:
            g = torch.Generator().manual_seed(random_seed + len(out))
            t = torch.randn(t.shape, generator=g)
        elif center:
            t = t - t.mean(0, keepdim=True)
        out.append(F.normalize(t, dim=-1))
    return tuple(out)


class Composer(nn.Module):
    """t(c, d) = normalise(c + d + MLP([c; d])). The MLP's last layer starts at zero, so the
    composer starts as a plain sum and learns crop-disease interactions on top."""

    def __init__(self, dim, hidden, mode="mlp"):
        super().__init__()
        self.mode = mode
        if mode == "mlp":
            self.mlp = nn.Sequential(nn.Linear(2 * dim, hidden), nn.GELU(), nn.Linear(hidden, dim))
            nn.init.zeros_(self.mlp[-1].weight)
            nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, c, d):
        t = c + d
        if self.mode == "mlp":
            t = t + self.mlp(torch.cat([c, d], dim=-1))
        return F.normalize(t, dim=-1)


class VLCompNet(nn.Module):
    """compose: "mlp" | "sum" (crop + disease vectors) | "prompt" (one encoded sentence per comp)."""

    def __init__(self, backbone, crop_emb, disease_emb, comp_crop, comp_disease, comp_emb=None,
                 compose="mlp", composer_hidden=1024, learn_residual=True, pretrained=True,
                 drop_rate=0.0, drop_path_rate=0.0, init_scale=1 / 0.07):
        super().__init__()
        self.backbone = timm.create_model(backbone, pretrained=pretrained, num_classes=0,
                                          drop_path_rate=drop_path_rate)
        dim = crop_emb.shape[1]
        self.proj = nn.Sequential(nn.Dropout(drop_rate), nn.Linear(self.backbone.num_features, dim))
        self.register_buffer("crop_emb", crop_emb.clone())
        self.register_buffer("disease_emb", disease_emb.clone())
        self.register_buffer("comp_crop", comp_crop.clone())
        self.register_buffer("comp_disease", comp_disease.clone())
        self.compose = compose
        if compose == "prompt":
            if comp_emb is None:
                raise ValueError("compose='prompt' needs comp_emb")
            self.register_buffer("comp_emb", comp_emb.clone())
            # one shared linear map (starts as identity), so seen and unseen prompts move together
            self.text_map = nn.Linear(dim, dim)
            nn.init.eye_(self.text_map.weight)
            nn.init.zeros_(self.text_map.bias)
        else:
            self.composer = Composer(dim, composer_hidden, compose)
        # small learnable corrections of each crop / disease vector (start at 0)
        self.learn_residual = learn_residual and compose != "prompt"
        if self.learn_residual:
            self.crop_delta = nn.Parameter(torch.zeros_like(crop_emb))
            self.disease_delta = nn.Parameter(torch.zeros_like(disease_emb))
        self.logit_scale = nn.Parameter(torch.tensor(float(np.log(init_scale))))
        self.num_crops = crop_emb.shape[0]
        self.num_diseases = disease_emb.shape[0]

    def class_vectors(self):
        """[num_comps, D] normalised composition vectors (all 333, seen and unseen)."""
        if self.compose == "prompt":
            return F.normalize(self.text_map(self.comp_emb), dim=-1)
        c, d = self.crop_emb, self.disease_emb
        if self.learn_residual:
            c = F.normalize(c + self.crop_delta, dim=-1)
            d = F.normalize(d + self.disease_delta, dim=-1)
        return self.composer(c[self.comp_crop], d[self.comp_disease])

    def residual_penalty(self):
        if not self.learn_residual:
            return torch.zeros((), device=self.logit_scale.device)
        return self.crop_delta.pow(2).sum(-1).mean() + self.disease_delta.pow(2).sum(-1).mean()

    def head_modules(self):
        return [m for m in (getattr(self, "proj", None), getattr(self, "composer", None),
                            getattr(self, "text_map", None)) if m is not None]

    def forward(self, x, return_features=False):
        """Returns (crop_logits, disease_logits, comp_logits[, image vector]).

        Crop / disease logits are marginals of the composition scores (log-sum-exp over the
        compositions of each crop / disease), so the same Top-k metrics as the baselines apply.
        """
        f = self.backbone(x)
        z = F.normalize(self.proj(f), dim=-1)
        t = self.class_vectors()
        comp_logits = self.logit_scale.exp().clamp(max=100) * z @ t.T
        crop_logits = group_logsumexp(comp_logits, self.comp_crop, self.num_crops)
        disease_logits = group_logsumexp(comp_logits, self.comp_disease, self.num_diseases)
        out = (crop_logits, disease_logits, comp_logits)
        return (*out, z) if return_features else out

    def set_backbone_trainable(self, trainable):
        for p in self.backbone.parameters():
            p.requires_grad = trainable


def group_logsumexp(logits, group, n_groups):
    """logits [B, K], group [K] -> [B, n_groups]; empty groups get a very low score."""
    m = logits.max(dim=1, keepdim=True).values
    e = (logits - m).exp()
    s = torch.zeros(logits.size(0), n_groups, device=logits.device, dtype=e.dtype)
    s.index_add_(1, group, e)
    return torch.where(s > 0, s.clamp_min(1e-30).log() + m, torch.full_like(s, -1e4))
