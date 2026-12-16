"""Manifest based splitting. Only Evaluation ever joins A and B by identity."""
import csv
import hashlib
import random
from bisect import bisect_left
from collections import defaultdict
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset


def seed_for(*parts):
    key = '|'.join(map(str, parts)).encode()
    return int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), 'little') >> 1


class Slice(NamedTuple):
    path: Path
    subject: str
    axis: str
    position: int

    @property
    def identity(self):
        return self.subject, self.axis, self.position

    def read(self, size, flip=False):
        with Image.open(self.path) as im:
            im = im.convert('L').resize((size, size), Image.Resampling.BICUBIC)
            if flip:
                im = im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            return torch.from_numpy(np.array(im, dtype=np.float32))[None].div_(127.5).sub_(1)


class Catalog:
    def __init__(self, root):
        root = Path(root)
        manifest = root.with_name(root.name + '.slices.csv')
        if not manifest.exists():
            manifest = root / 'manifest.csv'
        if not manifest.exists():
            raise FileNotFoundError(f'Index registered PNGs with python -m flowsb.index_ixi first: {root}')
        # The training population and negative sampler changed after v3.0.0.
        self.digest = hashlib.sha256(b'registered-v1\0' + manifest.read_bytes()).hexdigest()
        self.groups = defaultdict(list)
        patients, seen, files = {}, set(), set()
        with manifest.open(encoding='utf-8-sig', newline='') as stream:
            reader = csv.DictReader(stream)
            append = 'source_slice_index' in reader.fieldnames
            if not append and 'domain' not in reader.fieldnames:
                raise ValueError('Use flowsb.index_ixi for exact metadata, not estimated stack positions')
            for row in reader:
                phase, name = row['split'], row['file']
                if phase not in ('train', 'val', 'test') or Path(name).name != name:
                    raise ValueError('Invalid split or filename in manifest')
                subject, axis = row['subject'], row['axis']
                if not subject or not axis or patients.setdefault(subject, phase) != phase:
                    raise ValueError('Missing metadata or patient leakage across splits')
                position = int(row['source_slice_index' if append else 'position'])
                # APPEND lists both registered exports on one row. Only domain-local IDs
                # enter the sampler. No cross-modal lookup is used to draw an example.
                for domain in ('AB' if append else [row['domain']]):
                    if domain not in ('A', 'B'):
                        raise ValueError('Invalid domain')
                    s = Slice(root / (phase+domain) / name, subject, axis, position)
                    key = (domain, s.identity)
                    if key in seen or s.path in files:
                        raise ValueError('Duplicate patient slice or file in manifest')
                    seen.add(key)
                    files.add(s.path)
                    self.groups[phase, domain].append(s)

    def pools(self, subset='train', fraction=.2, seed=0):
        if subset == 'train':
            return {d: self.groups['train', d] for d in 'AB'}
        subjects = sorted({s.subject for d in 'AB' for s in self.groups['train', d]})
        held = set(random.Random(seed).sample(subjects, round(len(subjects)*fraction)))
        groups = {d: [s for s in self.groups['train', d]
                      if (s.subject in held) == (subset == 'holdout')] for d in 'AB'}
        if not all(groups.values()):
            raise ValueError('Both domains need patients in the requested subset')
        return groups


NEGATIVE_KINDS = ('adjacent', 'layer', 'patient')


class Negatives:
    """One negative per anchor, uniform over the available same-domain categories."""
    def __init__(self, rows, adjacent=True):
        self.adjacent = adjacent
        self.by_patient = defaultdict(list)
        self.by_axis = defaultdict(set)
        for row in rows:
            self.by_patient[row.axis, row.subject].append(row)
            self.by_axis[row.axis].add(row.subject)
        self.by_axis = {a: sorted(p) for a, p in self.by_axis.items()}
        self.positions = {}
        for key, stack in self.by_patient.items():
            stack.sort(key=lambda s: s.position)
            self.positions[key] = [s.position for s in stack]

    def choose(self, x, rng):
        key = x.axis, x.subject
        own, positions = self.by_patient[key], self.positions[key]
        patients = self.by_axis[x.axis]
        i = bisect_left(positions, x.position)
        # Only a difference of one in the source volume is an adjacent slice.
        lo = i - int(i > 0 and positions[i-1] == x.position-1)
        hi = i + 1 + int(i+1 < len(own) and positions[i+1] == x.position+1)
        choices = []
        if self.adjacent and hi-lo > 1:
            choices.append('adjacent')
        if len(own) > hi-lo:
            choices.append('layer')
        if len(patients) > 1:
            choices.append('patient')
        if not choices:
            raise ValueError('No verified within-domain negative for this plane')
        kind = rng.choice(choices)
        if kind == 'adjacent':
            return rng.choice(own[lo:i] + own[i+1:hi]), kind
        if kind == 'layer':
            j = rng.randrange(len(own)-(hi-lo))
            return own[j if j < lo else j+hi-lo], kind
        p = rng.choice(patients)
        while p == x.subject:
            p = rng.choice(patients)
        stack = self.by_patient[x.axis, p]
        j = bisect_left(self.positions[x.axis, p], x.position)
        return min(stack[max(0,j-1):j+1], key=lambda s: abs(s.position-x.position)), kind


class Streams(Dataset):
    def __init__(self, pools, cfg, epoch, auxiliary=False, pairs=False, flip=False, evaluation=False,
                 adjacent=True):
        self.cfg, self.epoch, self.pools = cfg, epoch, pools
        self.flip, self.auxiliary, self.evaluation = flip, auxiliary, evaluation
        self.negatives = {d: Negatives(rows, adjacent) for d, rows in pools.items()} if pairs else {}
        self.order = {}
        for d, rows in pools.items():
            for stream in range(1+int(auxiliary)):
                indices = list(range(len(rows)))
                random.Random(seed_for(cfg.seed, epoch, d, stream)).shuffle(indices)
                self.order[d, stream] = indices

    def __len__(self):
        return (max if self.evaluation else min)(map(len, self.pools.values()))

    def __getitem__(self, i):
        result = {}
        for d, rows in self.pools.items():
            if i >= len(rows):  # Only unequal, non-padded pretraining holdouts.
                continue
            x = rows[self.order[d, 0][i]]
            rng = random.Random(seed_for(self.cfg.seed, self.epoch, d, i, 'view'))
            flip = self.flip and rng.random() < .5
            result[d] = x.read(self.cfg.size, flip)
            result[d+'_id'] = x.path.stem
            if self.auxiliary:
                aux = rows[self.order[d, 1][i]]
                result[d+'_aux'] = aux.read(self.cfg.size, flip)
                result[d+'_valid'] = x.identity != aux.identity and x.axis == aux.axis
            if self.negatives:
                other, kind = self.negatives[d].choose(x, rng)
                result[d+'_neg'] = other.read(self.cfg.size, flip)
                result[d+'_kind'] = kind
        return result


def loader(dataset, world, start=0, training=True):
    cfg = dataset.cfg
    batch = cfg.batch_size if training else 1
    count = len(dataset)
    if training:
        count -= count % (world.size * batch)
        if not count:
            raise ValueError('Training set is smaller than one global batch')
    indices = range(start*batch*world.size + world.rank, count, world.size)
    generator = torch.Generator().manual_seed(seed_for(cfg.seed, dataset.epoch, world.rank))
    return DataLoader(dataset, sampler=indices, batch_size=batch, generator=generator,
                      pin_memory=world.device.type == 'cuda', num_workers=cfg.num_workers)


class Evaluation(Dataset):
    def __init__(self, catalog, phase, size, limit=0):
        if phase not in ('val', 'test'):
            raise ValueError('Pairing is restricted to evaluation')
        a, b = ({s.identity: s for s in catalog.groups[phase, d]} for d in 'AB')
        if not a or a.keys() != b.keys():
            raise ValueError('Evaluation needs aligned references with matching metadata')
        self.rows = [(a[key], b[key]) for key in sorted(a)[:limit or None]]
        self.size = size

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        a, b = self.rows[i]
        return dict(A=a.read(self.size), B=b.read(self.size), subject=a.subject, axis=a.axis,
                    position=a.position, sample=a.path.stem, ordinal=i)
