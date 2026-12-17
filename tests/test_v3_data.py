import csv
import random
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from flowsb.config import parse
from flowsb.data import Catalog, Evaluation, Negatives, Slice, Streams, loader, png_pools
from flowsb.distributed import World
from flowsb.index_ixi import index
from flowsb.pilot import adjacent_pairs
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

    def test_registered_append_and_original_population(self):
        self.assertEqual(parse('pretrain', ['dt']).dataroot, 'dataset/IXI_APPEND')
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            fixture(root)
            with (root/'manifest.csv').open('w', newline='') as stream:
                w = csv.writer(stream)
                w.writerow(['split','file','subject','axis','source_slice_index'])
                for i in range(6):
                    for j, z in enumerate([81,83,84]):
                        w.writerow(['train',f'{i}-{j}.png',f'P{i}','z',z])
                w.writerow(['val','0-0.png','V','x',41])
            c = Catalog(root)
            self.assertEqual([len(pool) for pool in c.pools().values()], [18,18])
            self.assertEqual([len(pool) for pool in c.pools('fit').values()], [15,15])
            self.assertEqual(c.pools()['B'][2].identity, ('P0','z',84))
            x = Evaluation(root,'val',32)[0]
            self.assertEqual(c.groups['val','A'][0].position, 41)
            self.assertTrue(torch.all(x['B'] > x['A']))
            with (root/'manifest.csv').open('a') as stream:
                stream.write('test,other.png,P0,y,5\n')
            with self.assertRaisesRegex(ValueError, 'leakage'):
                Catalog(root)

    def test_index_for_shuffled_png_and_estimated_easy_metadata(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)/'IXI_easy'
            root.mkdir()
            (root/'manifest.csv').write_text('split,file,subject_stack,t1_slice_in_stack\n')
            with self.assertRaisesRegex(ValueError, 'estimated'):
                Catalog(root)
            (root.parent/'IXI_easy.slices.csv').write_text(
                'split,domain,file,subject,axis,position\n'
                'train,A,000000.png,P,z,131\ntrain,B,000005.png,Q,z,138\n')
            a, b = Catalog(root).pools().values()
            self.assertEqual(a[0].path, root/'trainA/000000.png')
            self.assertEqual(b[0].identity, ('Q','z',138))

    def test_adjacent_in_source_coordinates_and_control(self):
        rows = [Slice(Path(str(i)), patient, axis, z)
                for i, (patient, axis, z) in enumerate([
                    ('P','z',7), ('P','z',14), ('P','z',6), ('P','z',9),
                    ('P','z',8), ('P','x',8), ('Q','z',34), ('Q','z',5)])]
        rng = random.Random(0)
        for adjacent in [True, False]:
            sampler = Negatives(rows, adjacent)
            drawn = {sampler.choose(rows[0], rng) for _ in range(200)}
            expected = {(rows[1],'layer'), (rows[3],'layer'), (rows[7],'patient')}
            if adjacent:
                expected.update({(rows[2],'adjacent'), (rows[4],'adjacent')})
            self.assertEqual(drawn, expected)
        # A missing source slice cannot turn two consecutive files into neighbors.
        self.assertEqual(Negatives(rows[:2]).choose(rows[0], rng)[1], 'layer')
        with self.assertRaises(ValueError):
            Negatives([rows[0],rows[5]]).choose(rows[0],rng)
        stack = [dict(source_slice_index=z) for z in [3,6,1,7,2,15]]
        self.assertEqual([s['source_slice_index'] for s in adjacent_pairs(stack,2)], [1,2,6,7])

    def test_subset_index_never_crosses_domains_or_splits(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)/'IXI_png'
            base.mkdir()
            fixture(base)
            (base.parent/'IXI_png.slices.csv').write_bytes((base/'manifest.csv').read_bytes())
            for case in ('valid', 'wrong_domain', 'wrong_split'):
                root = base.parent/case
                for split in ('train','val','test'):
                    for d in 'AB':
                        target = root/(split+d)
                        target.mkdir(parents=True)
                        src = base/(split+d)/'0-1.png'
                        if split+d == 'valA':
                            if case == 'wrong_domain':
                                src = base/'valB/0-1.png'
                            if case == 'wrong_split':
                                src = base/'trainA/3-1.png'
                        (target/'000007.png').write_bytes(src.read_bytes())
                if case == 'valid':
                    index(root, indexed=base)
                    self.assertEqual(Catalog(root).pools()['A'][0].identity, ('train0','z',1))
                else:
                    with self.assertRaisesRegex(ValueError, 'exact match'):
                        index(root, indexed=base)
                    self.assertFalse((root.parent/(case+'.slices.csv')).exists())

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
            self.assertEqual(len(Evaluation(root, 'val', 32)), 3)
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

    def test_independent_training_files_and_strict_eval_names(self):
        with tempfile.TemporaryDirectory(dir='.') as folder:
            root = Path(folder)
            fixture(root)
            (root/'trainB/0-0.png').rename(root/'trainB/unrelated.png')
            pools, digest = png_pools(root, 'train')
            cfg = parse('train', ['--size','32'])
            data = Streams(pools, cfg, 1, auxiliary=True, pairs=True)
            self.assertEqual(len(set(map(tuple, data.order.values()))), 4)
            for i in range(len(data)):
                sample = data[i]
                for d in 'AB':
                    self.assertEqual(sample[d+'_kind'], 'slice')
                    self.assertFalse(torch.equal(sample[d], sample[d+'_neg']))
                    self.assertEqual(sample[d+'_valid'], data.order[d,0][i] != data.order[d,1][i])
            (root/'valB/0-0.png').rename(root/'valB/unrelated.png')
            self.assertEqual(digest, png_pools(root,'train')[1])
            (root/'trainA/0-0.png').write_bytes((root/'trainA/0-1.png').read_bytes())
            self.assertNotEqual(digest, png_pools(root,'train')[1])
            with self.assertRaisesRegex(ValueError, 'filenames'):
                Evaluation(root, 'val', 32)
