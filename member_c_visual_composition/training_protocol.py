"""B-aligned optimizer, freeze schedule, step learning rate and validation."""
import math

import torch

from plant_data import candidate_tensor
from plant_model import composition_scores


def head_lr_at(step, settings, steps_per_epoch):
    frozen = settings['warmup_frozen_epochs'] * steps_per_epoch
    if step < frozen:
        return settings['head_lr']
    current = step - frozen
    total = (settings['epochs'] - settings['warmup_frozen_epochs']) * steps_per_epoch
    warmup = settings['warmup_epochs'] * steps_per_epoch
    if current < warmup:
        return settings['head_lr'] * (current + 1) / warmup
    progress = (current - warmup) / max(1, total - warmup)
    return settings['min_lr'] + 0.5 * (settings['head_lr'] - settings['min_lr']) * (1 + math.cos(math.pi * progress))


def optimizer_groups(model, settings):
    buckets = {}
    for name, parameter in model.named_parameters():
        backbone = name.startswith('backbone.')
        decay = parameter.ndim > 1
        key = (backbone, decay)
        buckets.setdefault(key, []).append(parameter)
    return [{'params': parameters,
             'lr_mult': settings['backbone_lr_mult'] if backbone else 1.,
             'lr': settings['head_lr'] * (settings['backbone_lr_mult'] if backbone else 1.),
             'weight_decay': settings['weight_decay'] if decay else 0.}
            for (backbone, decay), parameters in buckets.items()]


def set_training_stage(model, epoch, settings):
    frozen = epoch < settings['warmup_frozen_epochs']
    model.train()
    model.backbone.requires_grad_(not frozen)
    if frozen:
        model.backbone.eval()
    return frozen


@torch.inference_mode()
def validate(model, loaders, vocabulary, device, amp=False, amp_dtype=torch.bfloat16):
    model.eval()
    candidates = candidate_tensor(vocabulary, device)
    ids = torch.tensor([c['composition_id'] for c in vocabulary['candidates']], device=device)
    metrics = {}
    for split, loader in loaders.items():
        n = 0
        correct = {f'{target}_top{k}': 0 for target in ['crop', 'disease', 'comp'] for k in [1, 5]}
        for batch in loader:
            images = batch['image'].to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp):
                output = model(images)
            comp = composition_scores(output, candidates)
            for target, logits, truth in [
                ('crop', output['crop_logits'].float(), batch['crop'].to(device)),
                ('disease', output['disease_logits'].float(), batch['disease'].to(device)),
                ('comp', comp, batch['composition_id'].to(device))]:
                ranked = logits.topk(min(5, logits.shape[1]), dim=1).indices
                if target == 'comp':
                    ranked = ids[ranked]
                for k in [1, 5]:
                    correct[f'{target}_top{k}'] += int((ranked[:, :k] == truth[:, None]).any(1).sum())
            n += len(batch['filename'])
        if n == 0:
            raise ValueError('Empty validation split')
        metrics.update({f'{split}/{key}': value/n for key, value in correct.items()})
    if 'seen' in loaders and 'unseen' in loaders:
        for k in [1, 5]:
            s, u = metrics[f'seen/comp_top{k}'], metrics[f'unseen/comp_top{k}']
            metrics[f'hm_top{k}'] = 2*s*u/(s+u) if s+u else 0.
    return metrics
