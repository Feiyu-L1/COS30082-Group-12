"""ConvNeXt V2 dual-branch model and compositional scoring."""
import timm
import torch
from torch import nn
from torch.nn import functional as F


class PlantModel(nn.Module):
    def __init__(self, config, num_crops, num_diseases, pretrained=True):
        super().__init__()
        self.backbone = timm.create_model(
            config['backbone']['model_name'], pretrained=pretrained, num_classes=0,
            drop_path_rate=config['backbone'].get('drop_path_rate', 0.0))
        if config['training'].get('grad_checkpointing', False):
            self.backbone.set_grad_checkpointing(True)
        dim = config['training']['projection_dim']
        def projection():
            return nn.Sequential(nn.Linear(self.backbone.num_features, dim),
                                 nn.GELU(), nn.Linear(dim, dim))
        self.crop_projection = projection()
        self.disease_projection = projection()
        self.classifier_input = config['training'].get('classifier_input', 'projection')
        if self.classifier_input not in ('projection', 'backbone'):
            raise ValueError('classifier_input must be projection or backbone')
        classifier_dim = self.backbone.num_features if self.classifier_input == 'backbone' else dim
        self.crop_classifier = nn.Linear(classifier_dim, num_crops)
        self.disease_classifier = nn.Linear(classifier_dim, num_diseases)
        self.crop_dropout = nn.Dropout(config['backbone'].get('drop_rate', 0.0))
        self.disease_dropout = nn.Dropout(config['backbone'].get('drop_rate', 0.0))

    def forward(self, images):
        features = self.backbone(images)
        crop = self.crop_projection(features)
        disease = self.disease_projection(features)
        crop_input = features if self.classifier_input == 'backbone' else crop
        disease_input = features if self.classifier_input == 'backbone' else disease
        return {'crop_logits': self.crop_classifier(self.crop_dropout(crop_input)),
                'disease_logits': self.disease_classifier(self.disease_dropout(disease_input)),
                'crop_embedding': crop, 'disease_embedding': disease}


def supervised_contrastive(embeddings, labels, temperature=0.1):
    """All matching labels are positives; self comparisons are excluded.

    Use float32 even during AMP. Two augmented views guarantee a positive
    for every anchor, including when each label occurs once in a minibatch.
    """
    if temperature <= 0:
        raise ValueError('temperature must be positive')
    z = F.normalize(embeddings.float(), dim=1)
    logits = z @ z.T / temperature
    identity = torch.eye(len(labels), device=labels.device, dtype=torch.bool)
    positives = labels[:, None].eq(labels[None, :]) & ~identity
    counts = positives.sum(1)
    valid = counts > 0
    if not valid.any():
        return embeddings.sum() * 0
    log_denominator = torch.logsumexp(logits.masked_fill(identity, -torch.inf), dim=1)
    log_probs = logits - log_denominator[:, None]
    positive_sum = log_probs.masked_fill(~positives, 0).sum(1)
    return -(positive_sum[valid] / counts[valid]).mean()


def training_loss(output, crops, diseases, contrastive_weight, temperature,
                  label_smoothing=0.0, lambda_crop=1.0, lambda_disease=1.0,
                  disease_sample_weights=None):
    crop_loss = F.cross_entropy(output['crop_logits'].float(), crops, label_smoothing=label_smoothing)
    disease_loss = F.cross_entropy(output['disease_logits'].float(), diseases,
                                   label_smoothing=label_smoothing,
                                   reduction='mean' if disease_sample_weights is None else 'none')
    if disease_sample_weights is not None:
        disease_loss = (disease_loss * disease_sample_weights).mean()
    classification = lambda_crop * crop_loss + lambda_disease * disease_loss
    contrastive = (supervised_contrastive(output['crop_embedding'], crops, temperature)
                   + supervised_contrastive(output['disease_embedding'], diseases, temperature)) / 2
    total = classification + contrastive_weight * contrastive
    return total, {'classification': float(classification.detach()),
                   'contrastive': float(contrastive.detach()), 'total': float(total.detach())}


def composition_scores(output, candidate_indices):
    crops = F.log_softmax(output['crop_logits'].float(), dim=1)
    diseases = F.log_softmax(output['disease_logits'].float(), dim=1)
    return crops[:, candidate_indices[:, 0]] + diseases[:, candidate_indices[:, 1]]
