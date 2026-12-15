"""Manifest based splitting. Only Evaluation ever joins A and B by identity."""
import csv
import hashlib
import random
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
        manifest = root / 'manifest.csv'
        self.digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
        self.groups = defaultdict(list)
        patients, seen, files = {}, set(), set()
        with manifest.open(encoding='utf-8-sig', newline='') as stream:
            for row in csv.DictReader(stream):
                phase, domain, name = row['split'], row['domain'], row['file']
                if phase not in ('train', 'val', 'test') or domain not in ('A', 'B') or Path(name).name != name:
                    raise ValueError('Invalid split/domain/filename in manifest')
                s = Slice(root / (phase+domain) / name, row['subject'], row['axis'], int(row['position']))
                if not s.subject or not s.axis or patients.setdefault(s.subject, phase) != phase:
                    raise ValueError('Missing metadata or patient leakage across splits')
                key = (domain, s.identity)
                if key in seen or s.path in files:
                    raise ValueError('Duplicate patient slice or file in manifest')
                seen.add(key)
                files.add(s.path)
                self.groups[phase, domain].append(s)

    def pools(self, subset='train', fraction=.2, seed=0):
        subjects = sorted({s.subject for d in 'AB' for s in self.groups['train', d]})
        held = set(random.Random(seed).sample(subjects, round(len(subjects)*fraction)))
        groups = {d: [s for s in self.groups['train', d] if subset == 'train' or
                      (s.subject in held) == (subset == 'holdout')] for d in 'AB'}
        if not all(groups.values()):
            raise ValueError('Both domains need patients in the requested subset')
        return groups


class Negatives:
    """Nearest available position in a different patient, or another layer of this patient."""
    def __init__(self, rows):
        self.by_patient = defaultdict(list)
        self.by_axis = defaultdict(set)
        for row in rows:
            self.by_patient[row.axis, row.subject].append(row)
            self.by_axis[row.axis].add(row.subject)
        self.by_axis = {a: sorted(p) for a, p in self.by_axis.items()}

    def choose(self, x, rng):
        own = self.by_patient[x.axis, x.subject]
        patients = self.by_axis[x.axis]
        if len(own) > 1 and (len(patients) == 1 or rng.random() < .5):
            return rng.choice([s for s in own if s != x]), 'layer'
        if len(patients) < 2:
            raise ValueError('No verified within-domain negative for this plane')
        p = rng.choice(patients)
        while p == x.subject:
            p = rng.choice(patients)
        return min(self.by_patient[x.axis, p], key=lambda s: abs(s.position-x.position)), 'patient'


class Streams(Dataset):
    def __init__(self, pools, cfg, epoch, auxiliary=False, pairs=False, flip=False, evaluation=False):
        self.cfg, self.epoch, self.pools = cfg, epoch, pools
        self.flip, self.auxiliary, self.evaluation = flip, auxiliary, evaluation
        self.negatives = {d: Negatives(rows) for d, rows in pools.items()} if pairs else {}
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
