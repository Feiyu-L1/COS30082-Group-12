"""Pair disease labels across crops without oversampling or dropping full batches."""
import hashlib
import math
import random
from collections import Counter, defaultdict

from torch.utils.data import Sampler


class CrossCropDiseaseBatchSampler(Sampler):
    def __init__(self, rows, batch_size=32, seed=42, drop_last=True):
        if batch_size < 1:
            raise ValueError('batch_size must be positive')
        self.rows, self.batch_size = rows, batch_size
        self.seed, self.drop_last, self.epoch = seed, drop_last, 0
        self._plan = None

    def set_epoch(self, epoch):
        self.epoch = epoch
        self._plan = None

    def __len__(self):
        count = len(self.rows) / self.batch_size
        return math.floor(count) if self.drop_last else math.ceil(count)

    def _build(self):
        if self._plan is not None:
            return self._plan
        rng = random.Random(self.seed + self.epoch)
        order = list(range(len(self.rows)))
        rng.shuffle(order)
        pools = defaultdict(lambda: defaultdict(list))
        for index in order:
            row = self.rows[index]
            pools[row['disease_id']][row['crop_id']].append(index)
        used = set()
        pointer, batches = 0, []
        while pointer < len(order):
            batch = []
            while len(batch) < self.batch_size:
                while pointer < len(order) and order[pointer] in used:
                    pointer += 1
                if pointer == len(order):
                    break
                anchor = order[pointer]
                pointer += 1
                used.add(anchor)
                batch.append(anchor)
                if len(batch) == self.batch_size:
                    continue
                row = self.rows[anchor]
                candidates = []
                for crop, pool in sorted(pools[row['disease_id']].items()):
                    while pool and pool[-1] in used:
                        pool.pop()
                    if crop != row['crop_id'] and pool:
                        candidates.append(crop)
                if candidates:
                    crop = rng.choice(candidates)
                    mate = pools[row['disease_id']][crop].pop()
                    used.add(mate)
                    batch.append(mate)
            if len(batch) == self.batch_size or (batch and not self.drop_last):
                batches.append(batch)
        self._plan = batches
        return batches

    def __iter__(self):
        return iter(self._build())

    def audit(self):
        return audit_batches(self.rows, self._build(), self.epoch)


def audit_batches(rows, batches, epoch=None):
    flat = [index for batch in batches for index in batch]
    if len(flat) != len(set(flat)):
        raise ValueError('Batch plan repeats an image')
    if any(i < 0 or i >= len(rows) for i in flat):
        raise ValueError('Batch index out of range')
    covered = 0
    for batch in batches:
        diseases = Counter(rows[i]['disease_id'] for i in batch)
        pairs = Counter((rows[i]['disease_id'], rows[i]['crop_id']) for i in batch)
        covered += sum(diseases[rows[i]['disease_id']] > pairs[rows[i]['disease_id'], rows[i]['crop_id']]
                       for i in batch)
    all_diseases = Counter(r['disease_id'] for r in rows)
    all_pairs = Counter((r['disease_id'], r['crop_id']) for r in rows)
    eligible = sum(all_diseases[r['disease_id']] > all_pairs[r['disease_id'], r['crop_id']] for r in rows)
    return {'epoch': epoch, 'source_images': len(rows), 'images_used': len(flat),
            'unique_images_used': len(set(flat)), 'batches': len(batches),
            'complete_coverage': set(flat) == set(range(len(rows))),
            'anchors_with_cross_crop_disease_positive': covered,
            'cross_crop_positive_fraction': covered/len(flat) if flat else 0.,
            'eligible_anchors_in_dataset': eligible,
            'eligible_fraction_upper_bound': eligible/len(rows) if rows else 0.,
            'order_sha256': hashlib.sha256(','.join(map(str, flat)).encode()).hexdigest()}
