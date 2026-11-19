"""Shared-catalogue composition evaluation and portable JSONL predictions."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
import numpy as np
from PIL import Image
from torch.utils.data import DataLoader

from plant_data import PlantDataset, candidate_tensor, load_official_metadata, make_transforms, resolve_cached_image
from plant_model import PlantModel, composition_scores
from calibration import calibrate_tensor, validate_calibration_artifact


def load_model(checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    checkpoint['_checkpoint_sha256'] = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
    config, vocab = checkpoint['config'], checkpoint['vocabulary']
    model = PlantModel(config, len(vocab['crop']), len(vocab['disease']), pretrained=False)
    model.load_state_dict(checkpoint['model'], strict=True)
    return model.to(device).eval(), checkpoint


def predict_images(model, checkpoint, paths, device, calibration=None):
    transform = make_transforms(checkpoint['config'], checkpoint['pretrained_config'], train=False)
    candidate_ids = [c['composition_id'] for c in checkpoint['vocabulary']['candidates']]
    candidates = candidate_tensor(checkpoint['vocabulary'], device)
    for path in paths:
        data = checkpoint['config']['data']
        # Arbitrary uploads must not collide with a cached dataset filename.
        cache = data.get('cache_dir')
        if cache:
            cache = Path(cache) / 'predictions' / hashlib.sha256(Path(path).read_bytes()).hexdigest()
        cached = resolve_cached_image(Path(path), cache,
                                       data.get('cache_short_side', 256), data.get('cache_jpeg_quality', 95))
        with Image.open(cached) as image:
            tensor = transform(image.convert('RGB')).unsqueeze(0).to(device)
        with torch.inference_mode():
            output = inference_forward(model, tensor, checkpoint['config'])
            raw_scores = composition_scores(output, candidates)
            scores = calibrate_tensor(raw_scores, candidate_ids, calibration) if calibration else raw_scores
            scores = scores[0].cpu()
        top = (scores.argsort(descending=True, stable=True)[:min(5, len(candidate_ids))] if calibration
               else scores.topk(min(5, len(candidate_ids))).indices).tolist()
        yield {'image': Path(path).name, 'candidate_ids': candidate_ids,
               'scores': scores.tolist(), 'top5_ids': [candidate_ids[i] for i in top],
               'raw_scores': raw_scores[0].cpu().tolist(),
               'crop_log_probs': torch.log_softmax(output['crop_logits'].float(), dim=1)[0].cpu().tolist(),
               'disease_log_probs': torch.log_softmax(output['disease_logits'].float(), dim=1)[0].cpu().tolist(),
               'calibration': {'enabled': calibration is not None, 'gamma': calibration['gamma'] if calibration else 0.},
               'score_type': 'sum_of_crop_and_disease_log_softmax',
               'smoke_only': checkpoint['smoke_only']}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--data-root', type=Path)
    parser.add_argument('--image', type=Path, nargs='+', help='Predict images without using their labels')
    parser.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    parser.add_argument('--batch-size', type=int)
    parser.add_argument('--calibration-config', type=Path, help='Training-only proxy calibration artifact')
    parser.add_argument('--export-head-logprobs', action='store_true', help='Export portable per-image raw crop/disease log-probabilities in NPZ')
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    device = torch.device(args.device)
    model, checkpoint = load_model(args.checkpoint, device)
    calibration = (validate_calibration_artifact(json.loads(args.calibration_config.read_text(encoding='utf-8')), checkpoint)
                   if args.calibration_config else None)
    if not args.image and checkpoint['smoke_only']:
        raise ValueError('Smoke checkpoint cannot be reported as official evaluation. Train a full model first.')
    args.output.mkdir(parents=True)
    exported = []
    if args.image:
        with (args.output / 'predictions.jsonl').open('w', encoding='utf-8') as stream:
            for row in predict_images(model, checkpoint, args.image, device, calibration):
                stream.write(json.dumps(row, ensure_ascii=False) + '\n')
                if args.export_head_logprobs:
                    exported.append(dict(row, split='unlabeled', true_composition_id=-1))
                print(f'{row["image"]}: top5 composition IDs={row["top5_ids"]}', flush=True)
        if args.export_head_logprobs:
            save_head_logprobs(args.output / 'head_log_probs.npz', exported, checkpoint, calibration)
        return
    config = checkpoint['config']
    if args.data_root:
        config['data']['root'] = str(args.data_root)
    splits, current_vocab, provenance = load_official_metadata(config)
    if current_vocab != checkpoint['vocabulary']:
        raise ValueError('Metadata differs from the checkpoint class catalogue')
    if provenance != checkpoint['data_provenance']:
        raise ValueError('Metadata hashes differ from training run')
    vocab = checkpoint['vocabulary']
    ids = [c['composition_id'] for c in vocab['candidates']]
    columns = {cid: i for i, cid in enumerate(ids)}
    candidate_ids = torch.tensor(ids, device=device)
    candidates = candidate_tensor(vocab, device)
    transform = make_transforms(config, checkpoint['pretrained_config'], train=False)
    metrics = {'checkpoint_epoch': checkpoint['epoch'], 'smoke_only': False,
               'candidate_ids': ids, 'candidate_policy': 'union_of_official_category_catalogues',
               'data_provenance': provenance, 'metric_unit': 'fraction',
               'calibration': calibration or {'enabled': False},
               'warning': 'If these test results guide model selection, they are validation results, not independent test results.'}
    for split in ['seen', 'unseen']:
        image_root = Path(config['data'].get('image_root') or Path(config['data']['root']) / config['data']['image_subdirectory'])
        dataset = PlantDataset(splits[split], image_root,
                               vocab, transform, cache_config=config['data'])
        loader = DataLoader(dataset, batch_size=args.batch_size or config['training'].get('eval_batch_size', 8), num_workers=0)
        count = top1 = top5 = raw_top1 = raw_top5 = 0
        confusion = torch.zeros((len(ids), len(ids)), dtype=torch.int64)
        with (args.output / f'{split}_predictions.jsonl').open('w', encoding='utf-8') as stream:
            for batch in loader:
                with torch.inference_mode():
                    output = inference_forward(model, batch['image'].to(device), config)
                    raw_scores = composition_scores(output, candidates)
                    scores = calibrate_tensor(raw_scores, ids, calibration) if calibration else raw_scores
                if args.export_head_logprobs:
                    crops = torch.log_softmax(output['crop_logits'].float(), dim=1).cpu().tolist()
                    diseases = torch.log_softmax(output['disease_logits'].float(), dim=1).cpu().tolist()
                    exported.extend({'image': filename, 'split': split, 'true_composition_id': truth,
                                     'crop_log_probs': crop, 'disease_log_probs': disease}
                                    for filename, truth, crop, disease in zip(batch['filename'], batch['composition_id'].tolist(), crops, diseases))
                ranked_columns = (scores.argsort(dim=1, descending=True, stable=True)[:, :min(5, len(ids))]
                                  if calibration else scores.topk(min(5, len(ids)), dim=1).indices)
                ranked = candidate_ids[ranked_columns]
                raw_ranked = candidate_ids[raw_scores.topk(min(5, len(ids)), dim=1).indices]
                targets = batch['composition_id'].to(device)
                raw_top1 += int((raw_ranked[:, 0] == targets).sum())
                raw_top5 += int((raw_ranked == targets[:, None]).any(1).sum())
                top1 += int((ranked[:, 0] == targets).sum())
                top5 += int((ranked == targets[:, None]).any(1).sum())
                count += len(targets)
                for filename, truth, prediction, values in zip(batch['filename'], targets.tolist(),
                                                              ranked[:, 0].tolist(), scores.cpu().tolist()):
                    confusion[columns[truth], columns[prediction]] += 1
                    stream.write(json.dumps({'image': filename, 'candidate_ids': ids,
                                             'scores': values, 'true_composition_id': truth}) + '\n')
        metrics[split] = {'images': count, 'top1': top1/count, 'top5': top5/count}
        metrics.setdefault('raw', {})[split] = {'images': count, 'top1': raw_top1/count, 'top5': raw_top5/count}
        if split == 'seen':
            # Include unseen prediction columns to retain seen-to-unseen mistakes.
            seen_rows = sorted({columns[r['composition_id']] for r in splits['seen']})
            matrix = {'row_true_ids': [ids[i] for i in seen_rows], 'column_predicted_ids': ids,
                      'counts': confusion[seen_rows].tolist()}
            (args.output / 'seen_confusion.json').write_text(json.dumps(matrix), encoding='utf-8')
        print(f'{split}: {metrics[split]}', flush=True)
    seen, unseen = metrics['seen']['top1'], metrics['unseen']['top1']
    metrics['harmonic_mean_top1'] = 2*seen*unseen/(seen+unseen) if seen+unseen else 0.
    raw_seen, raw_unseen = metrics['raw']['seen']['top1'], metrics['raw']['unseen']['top1']
    metrics['raw']['harmonic_mean_top1'] = 2*raw_seen*raw_unseen/(raw_seen+raw_unseen) if raw_seen+raw_unseen else 0.
    (args.output / 'metrics.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
    if args.export_head_logprobs:
        save_head_logprobs(args.output / 'head_log_probs.npz', exported, checkpoint, calibration)
    print(f'H={metrics["harmonic_mean_top1"]:.4f}', flush=True)


def inference_forward(model, images, config):
    settings = config['training']
    amp = settings.get('amp', False) and images.device.type == 'cuda'
    dtype = torch.bfloat16 if settings.get('amp_dtype') == 'bfloat16' else torch.float16
    with torch.autocast(device_type=images.device.type, dtype=dtype, enabled=amp):
        return model(images)


def save_head_logprobs(path, rows, checkpoint, calibration=None):
    vocab = checkpoint['vocabulary']
    crops = np.asarray([r['crop_log_probs'] for r in rows], dtype=np.float32)
    diseases = np.asarray([r['disease_log_probs'] for r in rows], dtype=np.float32)
    if crops.shape != (len(rows), len(vocab['crop'])) or diseases.shape != (len(rows), len(vocab['disease'])):
        raise ValueError('Head export has inconsistent shapes')
    if not np.isfinite(crops).all() or not np.isfinite(diseases).all():
        raise ValueError('Nonfinite head export')
    np.savez_compressed(path, image=np.asarray([r['image'] for r in rows], dtype=str),
                        split=np.asarray([r['split'] for r in rows], dtype=str),
                        true_composition_id=np.asarray([r['true_composition_id'] for r in rows], dtype=np.int64),
                        crop_log_probs=crops, disease_log_probs=diseases,
                        crop_ids=np.asarray([r['original_id'] for r in vocab['crop']], dtype=np.int64),
                        disease_ids=np.asarray([r['original_id'] for r in vocab['disease']], dtype=np.int64),
                        composition_ids=np.asarray([r['composition_id'] for r in vocab['candidates']], dtype=np.int64),
                        composition_crop_ids=np.asarray([r['crop_id'] for r in vocab['candidates']], dtype=np.int64),
                        composition_disease_ids=np.asarray([r['disease_id'] for r in vocab['candidates']], dtype=np.int64),
                        bias=np.float64(calibration['gamma'] if calibration else 0.),
                        bias_target_ids=np.asarray([r['composition_id'] for r in vocab['candidates']
                                                    if calibration and r['composition_id'] not in calibration['seen_composition_ids']], dtype=np.int64),
                        checkpoint_sha256=np.asarray(checkpoint.get('_checkpoint_sha256', ''), dtype=str),
                        score_definition=np.asarray('raw logP(crop)+logP(disease); add bias to bias_target_ids for ranking', dtype=str))


if __name__ == '__main__':
    main()
