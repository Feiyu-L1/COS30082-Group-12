"""Read the teacher's headerless CSVs without changing their split or IDs."""
import csv
import hashlib
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T
from torchvision.transforms import InterpolationMode

FIELDS = ['image', 'crop_id', 'disease_id', 'composition_id', 'crop', 'disease', 'composition']


def read_csv(path):
    result = []
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        for line, values in enumerate(csv.reader(stream), 1):
            if len(values) != 7:
                raise ValueError(f'{path}:{line}: expected seven columns')
            row = dict(zip(FIELDS, values))
            for field in FIELDS[1:4]:
                row[field] = int(row[field])
            result.append(row)
    if len({r['image'] for r in result}) != len(result):
        raise ValueError(f'{path}: duplicate filenames')
    return result


def load_official_metadata(config):
    data = config['data']
    base = Path(data['root'])
    paths = {'train': base / data['train_csv'], 'seen': base / data['seen_evaluation_csv'],
             'unseen': base / data['unseen_evaluation_csv']}
    splits = {name: read_csv(path) for name, path in paths.items()}
    proxy_source = None
    if data.get('split_protocol') == 'training_only_proxy':
        proxy_source = Path(data['official_train_source'])
        original_rows = read_csv(proxy_source)
        lookup = {r['image']: r for r in original_rows}
        combined = [r for group in splits.values() for r in group]
        if len(combined) != len(original_rows) or {r['image'] for r in combined} != set(lookup):
            raise ValueError('Proxy inputs must partition the complete official training metadata')
        if any(lookup.get(r['image']) != r for r in combined):
            raise ValueError('Proxy rows must exactly match the official training CSV')
    names = [set(r['image'] for r in splits[k]) for k in splits]
    for i, first in enumerate(names):
        for second in names[i+1:]:
            if first & second:
                raise ValueError('Official splits overlap by filename')
    vocab = {}
    # Primitive class heads use training labels only. Evaluation label identities
    # only establish the fixed category catalogue, never optimization targets.
    for prefix in ['crop', 'disease']:
        mapping = {}
        for r in splits['train']:
            original = r[prefix + '_id']
            if original in mapping and mapping[original] != r[prefix]:
                raise ValueError('Inconsistent primitive label')
            mapping[original] = r[prefix]
        vocab[prefix] = [{'index': index, 'original_id': original, 'name': mapping[original]}
                         for index, original in enumerate(sorted(mapping))]
    compositions = {}
    for rows in splits.values():
        for r in rows:
            cid = r['composition_id']
            entry = {key: r[key] for key in ['composition_id', 'crop_id', 'disease_id', 'composition']}
            if cid in compositions and compositions[cid] != entry:
                raise ValueError('Inconsistent composition label')
            compositions[cid] = entry
            for prefix in ['crop', 'disease']:
                known = {item['original_id']: item['name'] for item in vocab[prefix]}
                if known.get(r[prefix + '_id']) != r[prefix]:
                    raise ValueError('Evaluation primitive label absent/inconsistent in training')
    catalogue_path = Path(data['candidate_catalogue_file']) if data.get('candidate_catalogue_file') else None
    if catalogue_path is not None:
        catalogue = json.loads(catalogue_path.read_text(encoding='utf-8'))['candidates']
        supplied = {r['composition_id']: r for r in catalogue}
        if len(supplied) != len(catalogue) or not set(compositions) <= set(supplied):
            raise ValueError('Static catalogue must cover all metadata compositions exactly once')
        for cid, entry in compositions.items():
            if supplied[cid] != entry:
                raise ValueError('Static catalogue composition conflicts with training metadata')
        for entry in catalogue:
            if entry['crop_id'] not in {v['original_id'] for v in vocab['crop']} or entry['disease_id'] not in {v['original_id'] for v in vocab['disease']}:
                raise ValueError('Static catalogue primitive not available in training labels')
        compositions = supplied
    vocab['candidates'] = [compositions[cid] for cid in sorted(compositions)]
    train_ids = {r['composition_id'] for r in splits['train']}
    if not {r['composition_id'] for r in splits['seen']} <= train_ids:
        raise ValueError('Seen test contains a nontraining composition')
    if {r['composition_id'] for r in splits['unseen']} & train_ids:
        raise ValueError('Unseen test contains a training composition')
    provenance = {name: {'filename': paths[name].name,
                         'sha256': hashlib.sha256(paths[name].read_bytes()).hexdigest(),
                         'images': len(rows)} for name, rows in splits.items()}
    if proxy_source is not None:
        provenance['proxy_guard'] = {'official_train_sha256': hashlib.sha256(proxy_source.read_bytes()).hexdigest(),
                                     'official_train_rows': len(original_rows),
                                     'all_rows_from_official_train': True,
                                     'official_test_metadata_read': False}
    if catalogue_path is not None:
        provenance['static_candidate_catalogue'] = {
            'sha256': hashlib.sha256(catalogue_path.read_bytes()).hexdigest(),
            'compositions': len(vocab['candidates']), 'sample_labels_included': False}
    return splits, vocab, provenance


def make_transforms(config, pretrained_cfg, train):
    size = config['training']['image_size']
    normalization = T.Normalize(pretrained_cfg['mean'], pretrained_cfg['std'])
    if 'augment' in config:
        # Match B's torchvision defaults, including bilinear resize/crop.
        if not train:
            return T.Compose([T.Resize(round(size / 0.875)), T.CenterCrop(size),
                              T.ToTensor(), normalization])
        a = config['augment']
        transforms = [T.RandomResizedCrop(size, scale=tuple(a['rrc_scale']))]
        if a.get('hflip'):
            transforms.append(T.RandomHorizontalFlip(a['hflip']))
        if a.get('vflip'):
            transforms.append(T.RandomVerticalFlip(a['vflip']))
        if a.get('rotation'):
            transforms.append(T.RandomRotation(a['rotation']))
        if a.get('color_jitter'):
            cj = a['color_jitter']
            transforms.append(T.ColorJitter(cj, cj, cj))
        return T.Compose(transforms + [T.ToTensor(), normalization])
    if train:
        return T.Compose([T.RandomResizedCrop(size, scale=(0.7, 1.0), interpolation=InterpolationMode.BICUBIC),
                          T.RandomHorizontalFlip(), T.ColorJitter(0.1, 0.1, 0.1, 0.02),
                          T.ToTensor(), normalization])
    # Explicit shared 224 policy, rather than silently adopting this checkpoint's
    # different default evaluation resolution. Record the policy with every run.
    return T.Compose([T.Resize(round(size / 0.875), interpolation=InterpolationMode.BICUBIC),
                      T.CenterCrop(size), T.ToTensor(), normalization])


def resolve_cached_image(source, cache_dir, short_side=256, quality=95):
    """Lazily reproduce B's prepare_cache.py: RGB, downscale-only, JPEG-95."""
    if cache_dir is None:
        return source
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / source.name
    if not target.is_file():
        with Image.open(source) as image:
            image = image.convert('RGB')
            w, h = image.size
            scale = short_side / min(w, h)
            if scale < 1:
                image = image.resize((round(w * scale), round(h * scale)), Image.Resampling.BICUBIC)
            temporary = cache / f'{source.name}.{os.getpid()}.tmp'
            image.save(temporary, format='JPEG', quality=quality)
        temporary.replace(target)
    return target


class PlantDataset(Dataset):
    def __init__(self, rows, image_root, vocabulary, transform, two_views=False, cache_config=None):
        self.rows, self.image_root = rows, Path(image_root)
        self.vocab, self.transform, self.two_views = vocabulary, transform, two_views
        self.cache_config = cache_config or {}
        self.crop = {v['original_id']: v['index'] for v in vocabulary['crop']}
        self.disease = {v['original_id']: v['index'] for v in vocabulary['disease']}

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        path = (self.image_root / row['image']).resolve()
        if not path.is_relative_to(self.image_root.resolve()):
            raise ValueError('Image path outside data directory')
        path = resolve_cached_image(path, self.cache_config.get('cache_dir'),
                                    self.cache_config.get('cache_short_side', 256),
                                    self.cache_config.get('cache_jpeg_quality', 95))
        with Image.open(path) as image:
            image = image.convert('RGB')
            first = self.transform(image)
            second = self.transform(image) if self.two_views else first
        return {'image': first, 'view2': second, 'crop': self.crop[row['crop_id']],
                'disease': self.disease[row['disease_id']],
                'composition_id': row['composition_id'], 'filename': row['image']}


def seed_worker(worker_id):
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def candidate_tensor(vocabulary, device):
    crop = {v['original_id']: v['index'] for v in vocabulary['crop']}
    disease = {v['original_id']: v['index'] for v in vocabulary['disease']}
    return torch.tensor([[crop[v['crop_id']], disease[v['disease_id']]]
                         for v in vocabulary['candidates']], device=device)
