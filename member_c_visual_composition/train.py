"""Train on the official 8,000 images; --smoke uses training images only."""
import argparse
import copy
import json
import os
import random
import subprocess
import sys
import time
from collections import Counter, defaultdict
from math import sqrt
from pathlib import Path

# Keep model downloads in this workspace, outside the deliverable folder.
_cache = Path(__file__).resolve().parents[2] / 'work' / 'model_cache'
os.environ.setdefault('HF_HOME', str(_cache / 'huggingface'))
os.environ.setdefault('TORCH_HOME', str(_cache / 'torch'))

import numpy as np
import torch
from torch.utils.data import DataLoader

from plant_data import (PlantDataset, candidate_tensor, load_official_metadata,
                        make_transforms, seed_worker)
from plant_model import PlantModel, composition_scores, training_loss
from training_protocol import head_lr_at, optimizer_groups, set_training_stage, validate
from disease_sampler import CrossCropDiseaseBatchSampler

HERE = Path(__file__).resolve().parent


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def cross_crop_disease_weights(rows, vocabulary, device):
    """Partially balance crops within each disease while preserving its total weight."""
    groups = defaultdict(Counter)
    for row in rows:
        groups[row['disease_id']][row['crop_id']] += 1
    crop_indices = {row['original_id']: row['index'] for row in vocabulary['crop']}
    disease_indices = {row['original_id']: row['index'] for row in vocabulary['disease']}
    weights = torch.ones((len(crop_indices), len(disease_indices)))
    audit = []
    for disease, counts in sorted(groups.items()):
        total = sum(counts.values())
        normalization = total / sum(sqrt(count) for count in counts.values())
        proposed = {crop: normalization / sqrt(count) for crop, count in counts.items()}
        # Shrink towards uniform weights to enforce the cap without shifting disease totals.
        scale = 1 / max(1., max(proposed.values()) - 1.)
        for crop, value in sorted(proposed.items()):
            weight = min(2., 1. + scale * (value - 1.))
            weights[crop_indices[crop], disease_indices[disease]] = weight
            audit.append({'crop_id': crop, 'disease_id': disease,
                          'training_images': counts[crop], 'weight': weight})
    return weights.to(device), audit


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, default=HERE / 'model_config.json')
    parser.add_argument('--data-root', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--batch-size', type=int)
    parser.add_argument('--workers', type=int)
    parser.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    parser.add_argument('--contrastive-weight', type=float)
    parser.add_argument('--smoke', action='store_true', help='1 batch per epoch through frozen and unfrozen stages; train images only')
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding='utf-8'))
    config = copy.deepcopy(config)
    if args.data_root:
        config['data']['root'] = str(args.data_root.resolve())
    settings = config['training']
    for flag in ['epochs', 'batch_size', 'contrastive_weight']:
        if getattr(args, flag) is not None:
            settings[flag] = getattr(args, flag)
    if settings['epochs'] < 1 or settings['batch_size'] < 1 or settings['contrastive_weight'] < 0:
        parser.error('epochs/batch-size must be positive; contrastive-weight must be nonnegative')
    if args.smoke:
        settings['epochs'] = settings['warmup_frozen_epochs'] + 1
    if not 0 <= settings['warmup_frozen_epochs'] < settings['epochs']:
        parser.error('epochs must exceed warmup_frozen_epochs')
    workers = args.workers if args.workers is not None else (0 if args.smoke else settings['num_workers'])
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable. Diagnose environment or explicitly select --device cpu.')
    device = torch.device(args.device)
    seed = settings['seed']
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    run = args.output or HERE / 'runs' / (('smoke_' if args.smoke else 'train_') + time.strftime('%Y%m%d_%H%M%S'))
    if run.exists() and any(run.iterdir()):
        raise FileExistsError(f'Refusing to overwrite existing run: {run}')
    run.mkdir(parents=True, exist_ok=True)
    write_json(run / 'config.json', config)
    environment = {'python': sys.version, 'torch': torch.__version__,
                   'cuda_runtime': torch.version.cuda, 'device': str(device),
                   'gpu': torch.cuda.get_device_name(0) if device.type == 'cuda' else None,
                   'smoke_only': args.smoke, 'seed': seed,
                   'determinism': 'Seeded; bitwise GPU reproducibility is not guaranteed.'}
    write_json(run / 'environment.json', environment)
    lock = subprocess.run([sys.executable, '-m', 'pip', 'freeze'], capture_output=True, text=True, check=True)
    (run / 'requirements-lock.txt').write_text(lock.stdout, encoding='utf-8')
    splits, vocab, provenance = load_official_metadata(config)
    write_json(run / 'vocabulary.json', vocab)
    write_json(run / 'data_provenance.json', provenance)
    print(f'Building {config["backbone"]["model_name"]}, pretrained=True', flush=True)
    model = PlantModel(config, len(vocab['crop']), len(vocab['disease']), pretrained=True).to(device)
    write_json(run / 'pretrained_config.json', model.backbone.pretrained_cfg)
    rows = splits['train']
    disease_weights = None
    if settings.get('cross_crop_disease_weighting', False):
        disease_weights, weight_audit = cross_crop_disease_weights(rows, vocab, device)
        write_json(run / 'disease_sample_weights.json', weight_audit)
    if args.smoke:
        selected = random.Random(seed).sample(rows, min(len(rows), settings['batch_size']))
    else:
        selected = rows
    transform = make_transforms(config, model.backbone.pretrained_cfg, train=True)
    image_root = Path(config['data'].get('image_root') or Path(config['data']['root']) / config['data']['image_subdirectory'])
    dataset = PlantDataset(selected, image_root,
                           vocab, transform, two_views=True, cache_config=config['data'])
    loader_options = dict(num_workers=workers, persistent_workers=workers > 0,
                          pin_memory=device.type == 'cuda', worker_init_fn=seed_worker,
                          generator=torch.Generator().manual_seed(seed))
    sampler = None
    sampler_name = settings.get('batch_sampler', 'random')
    if sampler_name == 'cross_crop_disease':
        sampler = CrossCropDiseaseBatchSampler(selected, settings['batch_size'], seed, settings['drop_last'])
        loader = DataLoader(dataset, batch_sampler=sampler, **loader_options)
    elif sampler_name == 'random':
        loader = DataLoader(dataset, batch_size=settings['batch_size'], shuffle=True,
                            drop_last=settings['drop_last'], **loader_options)
    else:
        raise ValueError(f'Unknown batch_sampler: {sampler_name}')
    if not len(loader):
        raise ValueError('Training loader has no full batches')
    eval_transform = make_transforms(config, model.backbone.pretrained_cfg, train=False)
    val_loaders = {}
    for split in (['smoke_train'] if args.smoke else ['seen', 'unseen']):
        evaluation_rows = selected[:2] if args.smoke else splits[split]
        ds = PlantDataset(evaluation_rows, dataset.image_root, vocab, eval_transform,
                          cache_config=config['data'])
        val_loaders[split] = DataLoader(ds, batch_size=settings['eval_batch_size'],
                                        num_workers=workers, persistent_workers=workers > 0,
                                        pin_memory=device.type == 'cuda')
    seen_only_selection = not args.smoke and settings['select_metric'] == 'seen/comp_top1'
    selection_loaders = {'seen': val_loaders['seen']} if seen_only_selection else val_loaders
    optimizer = torch.optim.AdamW(optimizer_groups(model, settings))
    amp = settings['amp'] and device.type == 'cuda'
    use_bf16 = amp and settings['amp_dtype'] == 'bfloat16'
    if use_bf16 and not torch.cuda.is_bf16_supported():
        raise RuntimeError('Configured BF16 requires GPU support. Set amp_dtype=float16 or amp=false.')
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler('cuda', enabled=amp and not use_bf16, init_scale=1024.)
    environment['amp_enabled'] = amp
    environment['amp_dtype'] = str(amp_dtype) if amp else None
    write_json(run / 'environment.json', environment)
    start = time.monotonic()
    before = model.crop_classifier.weight.detach().clone()
    first_backbone_param = next(model.backbone.parameters())
    backbone_before = first_backbone_param.detach().clone()
    steps = 0
    history = []
    best_score = -1.
    frozen_checks = []
    sampler_history = []
    for epoch in range(settings['epochs']):
        if sampler is not None:
            sampler.set_epoch(epoch)
            audit = sampler.audit()
            audit['epoch'] = epoch + 1
            if len(selected) % settings['batch_size'] == 0 and not audit['complete_coverage']:
                raise RuntimeError('Sampler did not use every source image exactly once')
            sampler_history.append(audit)
            write_json(run / 'sampler_history.json', sampler_history)
            print(f'epoch={epoch+1} sampler={sampler_name} images={audit["images_used"]} '
                  f'cross_crop_positive_fraction={audit["cross_crop_positive_fraction"]:.4f}', flush=True)
        frozen = set_training_stage(model, epoch, settings)
        epoch_backbone = first_backbone_param.detach().clone()
        totals, count = {'classification': 0., 'contrastive': 0., 'total': 0.}, 0
        for batch_index, batch in enumerate(loader):
            base_lr = head_lr_at(steps, settings, len(loader))
            for group in optimizer.param_groups:
                group['lr'] = base_lr * group['lr_mult']
            images = torch.cat([batch['image'], batch['view2']], dim=0).to(device, non_blocking=True)
            crops = batch['crop'].repeat(2).to(device)
            diseases = batch['disease'].repeat(2).to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp):
                output = model(images)
            # Compute CE and SupCon in fp32, outside the autocast region.
            loss, values = training_loss(output, crops, diseases,
                                         settings['contrastive_weight'], settings['temperature'],
                                         settings['label_smoothing'], settings['lambda_crop'],
                                         settings['lambda_disease'],
                                         disease_sample_weights=(None if disease_weights is None
                                                                 else disease_weights[crops, diseases]))
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite loss')
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), settings['grad_clip'], error_if_nonfinite=True)
            scaler.step(optimizer)
            scaler.update()
            steps += 1
            size = len(batch['filename'])
            for key, value in values.items():
                totals[key] += size * value
            count += size
            if batch_index % 25 == 0 or args.smoke:
                print(f'epoch={epoch+1} batch={batch_index+1}/{len(loader)} loss={values["total"]:.4f} '
                      f'ce={values["classification"]:.4f} supcon={values["contrastive"]:.4f} '
                      f'grad_norm={float(grad_norm):.3f}', flush=True)
        backbone_changed = not torch.equal(epoch_backbone, first_backbone_param.detach())
        if frozen and backbone_changed:
            raise RuntimeError('Frozen backbone was modified')
        frozen_checks.append({'epoch': epoch+1, 'frozen': frozen, 'backbone_changed': backbone_changed})
        metrics = validate(model, selection_loaders, vocab, device, amp=amp, amp_dtype=amp_dtype)
        epoch_result = {'epoch': epoch+1, 'images': count, 'frozen': frozen,
                        **{key: value/count for key, value in totals.items()},
                        'head_lr': base_lr, 'backbone_lr': base_lr * settings['backbone_lr_mult'],
                        **metrics}
        history.append(epoch_result)
        write_json(run / 'history.json', history)
        checkpoint = {'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                      'schedule': 'B frozen + per-step linear warmup/cosine', 'scaler': scaler.state_dict(),
                      'config': config, 'vocabulary': vocab, 'epoch': epoch+1,
                      'steps': steps, 'smoke_only': args.smoke,
                      'pretrained_config': model.backbone.pretrained_cfg,
                      'data_provenance': provenance, 'metrics': metrics}
        temporary = run / 'checkpoint.tmp'
        torch.save(checkpoint, temporary)
        temporary.replace(run / 'last.pt')
        if not args.smoke:
            score = metrics[settings['select_metric']]
            if score > best_score:
                best_score = score
                temporary = run / 'best.tmp'
                torch.save(checkpoint, temporary)
                temporary.replace(run / 'best.pt')
                write_json(run / 'best_metrics.json', {'epoch': epoch+1, **metrics})
        print(json.dumps(epoch_result), flush=True)
    checks = {'finite_losses': True, 'optimization_steps': steps,
              'head_weights_changed': not torch.equal(before, model.crop_classifier.weight.detach()),
              'backbone_weights_changed': not torch.equal(backbone_before, first_backbone_param.detach()),
              'stage_checks': frozen_checks, 'source_batch_size': settings['batch_size'],
              'views_per_image': 2, 'optimizer_steps_per_epoch': len(loader)}
    if not checks['head_weights_changed'] or not checks['backbone_weights_changed']:
        raise RuntimeError('Optimizer did not update both backbone and classifier')
    if args.smoke:
        # Test serialization with training images, without inspecting test images.
        model.eval()
        probe = PlantDataset(selected[:2], dataset.image_root, vocab, eval_transform,
                             cache_config=config['data'])
        images = torch.stack([probe[i]['image'] for i in range(len(probe))]).to(device)
        candidates = candidate_tensor(vocab, device)
        with torch.no_grad():
            expected_scores = composition_scores(model(images), candidates).cpu()
        del output, loss, images, model, optimizer, checkpoint
        if device.type == 'cuda':
            torch.cuda.empty_cache()
        saved = torch.load(run / 'last.pt', map_location='cpu', weights_only=True)
        restored = PlantModel(config, len(vocab['crop']), len(vocab['disease']), pretrained=False)
        restored.load_state_dict(saved['model'], strict=True)
        restored = restored.to(device).eval()
        images = torch.stack([probe[i]['image'] for i in range(len(probe))]).to(device)
        with torch.no_grad():
            restored_scores = composition_scores(restored(images), candidates).cpu()
        torch.testing.assert_close(restored_scores, expected_scores, rtol=1e-5, atol=1e-5)
        assert torch.isfinite(restored_scores).all()
        checks.update({'reload_predictions_match': True, 'prediction_shape': list(restored_scores.shape),
                       'test_images_used_for_smoke': False,
                       'candidate_policy': 'Fixed catalogue from official CSV class identities; same union for both splits.'})
    if seen_only_selection:
        # Evaluate unseen only after checkpoint selection is complete.
        saved = torch.load(run / 'best.pt', map_location='cpu', weights_only=True)
        model.load_state_dict(saved['model'], strict=True)
        selected_epoch = saved['epoch']
        del saved
        metrics = validate(model, val_loaders, vocab, device, amp=amp, amp_dtype=amp_dtype)
        write_json(run / 'best_metrics.json', {'epoch': selected_epoch, **metrics})
        print(json.dumps({'selected_epoch': selected_epoch, **metrics}), flush=True)
    checks['elapsed_seconds'] = round(time.monotonic() - start, 2)
    if device.type == 'cuda':
        checks['peak_allocated_gpu_mib'] = round(torch.cuda.max_memory_allocated() / 1024**2, 1)
    write_json(run / 'checks.json', checks)
    print(f'Run saved: {run}', flush=True)
    print(json.dumps(checks), flush=True)


if __name__ == '__main__':
    main()
