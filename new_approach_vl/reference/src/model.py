import timm
import torch
import torch.nn as nn


class MultiTaskNet(nn.Module):
    """Shared timm backbone with two linear heads: crop and disease."""

    def __init__(self, backbone, num_crops, num_diseases, pretrained=True,
                 drop_rate=0.0, drop_path_rate=0.0):
        super().__init__()
        self.backbone = timm.create_model(backbone, pretrained=pretrained, num_classes=0,
                                          drop_path_rate=drop_path_rate)
        dim = self.backbone.num_features
        self.crop_head = nn.Sequential(nn.Dropout(drop_rate), nn.Linear(dim, num_crops))
        self.disease_head = nn.Sequential(nn.Dropout(drop_rate), nn.Linear(dim, num_diseases))

    def forward(self, x, return_features=False):
        f = self.backbone(x)
        out = (self.crop_head(f), self.disease_head(f))
        return (*out, f) if return_features else out

    def set_backbone_trainable(self, trainable):
        for p in self.backbone.parameters():
            p.requires_grad = trainable


def composition_logits(crop_logits, disease_logits, comp_crop, comp_disease):
    """Score each known crop-disease composition as log P(crop) + log P(disease).

    comp_crop / comp_disease: LongTensors mapping comp id -> crop id / disease id.
    """
    lc = torch.log_softmax(crop_logits, dim=1)
    ld = torch.log_softmax(disease_logits, dim=1)
    return lc[:, comp_crop] + ld[:, comp_disease]
