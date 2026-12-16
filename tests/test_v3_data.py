import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from flowsb.config import parse
from flowsb.data import Catalog, Evaluation, Streams, loader
from flowsb.distributed import World
from flowsb.scorers import SameSource, Modality, pair_logits


def fixture(root, patients=6):
    root = Path(root)
    with (root/'manifest.csv').open('w', newline='') as stream:
        w = csv.writer(stream)
        w.writerow(['split','domain','file','subject','axis','position'])
        for s in ('train','val','test'):
            for d in 'AB':
                folder = root/(s+d)
                folder.mkdir()
                for i in range(patients if s == 'train' else 1):
                    for j in range(3):
                        name = f'{i}-{j}.png'
                        w.writerow([s,d,name,f'{s}{i}','z',j])
                        x = np.random.default_rng(i*7+j).integers(0,100,(32,32),dtype=np.uint8)
                        Image.fromarray(x + 128*(d=='B')).save(folder/name)


class Data(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_splits_shards_and_negatives(self):
        with tempfile.TemporaryDirectory() as root:
            fixture(root)
            cfg = parse('train', ['--size','32'])
            c = Catalog(root)
            group, held = [c.pools(s) for s in ('fit','holdout')]
            self.assertFalse({s.subject for rows in group.values() for s in rows} &
                             {s.subject for rows in held.values() for s in rows})
            data = Streams(group, cfg, 1, True, True)
            orders = list(data.order.values())
            self.assertEqual(len(set(map(tuple, orders))), 4)
            self.assertEqual({data[i]['A_kind'] for i in range(len(data))}, {'adjacent','patient','layer'})
            shards = [list(loader(data, World('cpu', i, 2)).sampler) for i in range(2)]
            self.assertFalse(set(shards[0]) & set(shards[1]))
            self.assertEqual(len(shards[0]),len(shards[1]))
            self.assertEqual(len(Evaluation(c, 'val', 32)), 3)
            with (Path(root)/'manifest.csv').open('a') as f:
                f.write('test,A,new.png,train1,z,8\n')
            with self.assertRaises(ValueError):
                Catalog(root)

    def test_logits_and_freezing(self):
        x = torch.randn(3, 1, 32, 32, requires_grad=True)
        y = torch.randn_like(x)
        dc, dt = SameSource(4, 2), Modality(4, 2)
        self.assertTrue(torch.equal(dc(x, y), dc(y, x)))
        p, n = pair_logits(dc, x, y)
        (p+n).mean().backward()
        self.assertIsNone(x.grad)
        for net in (dt, dc):
            net.zero_grad(set_to_none=True)
            net.eval().requires_grad_(False)
        (dc(x, y)+dt(x)).mean().backward()
        self.assertGreater(x.grad.abs().sum(), 0)
        self.assertTrue(all(p.grad is None for m in (dt, dc) for p in m.parameters()))
