import random
import unittest
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.scorer_eval import binary, comparisons
from experiments.scorer_report import aggregate, cutpoint
from experiments.scorer_study import Policy, cohorts, dc_logits, epoch_indices, translate
from flowsb.config import parse
from flowsb.data import Slice, Streams, seed_for
from flowsb.scorers import SameSource, pair_logits


class Study(unittest.TestCase):
    def test_partitions(self):
        subjects = [f'{i:04}-{site}-0000' for i in range(150) for site in ('HH','Guys','IOP')]
        groups = cohorts(subjects)
        seen = set()
        for seed in (17,18):
            pool = sorted(subjects)
            random.Random(seed).shuffle(pool)
            seen.update(pool[:40])
        for phase, n in [('fit',24),('screen',8),('confirm',12)]:
            for domain in 'AB':
                people = groups[phase][domain]
                self.assertEqual(len(set(people)),n)
                self.assertFalse(seen.intersection(people))
                seen.update(people)

    def test_same_domain_and_exact_adjacency(self):
        rows = {d:[Slice(Path(d,str(i),a,str(z)),str(i),a,z)
                   for i in range(5) for a in 'xyz' for z in (20,21,40,41)] for d in 'AB'}
        samples = rows['A']+rows['B']
        for i,(a,b,c) in enumerate(zip(*comparisons(rows))):
            for j in (a,b,c):
                self.assertEqual(samples[j].axis,samples[i].axis)
                self.assertEqual(samples[j].path.parts[0],samples[i].path.parts[0])
            self.assertEqual(abs(samples[a].position-samples[i].position),1)
            self.assertGreater(abs(samples[b].position-samples[i].position),1)
            self.assertNotEqual(samples[c].subject,samples[i].subject)
        cfg = parse('pretrain',['dc'])
        original = Streams(rows,cfg,1,pairs=True)
        main,neg,kinds = epoch_indices(rows,cfg,1,Policy())
        for j,d in enumerate('AB'):
            for i,ix in enumerate(original.order[d,0]):
                self.assertEqual(samples[main[j][i]],rows[d][ix])
                rng = random.Random(seed_for(cfg.seed,1,d,i,'view'))
                other, _ = original.negatives[d].choose(rows[d][ix],rng)
                self.assertEqual(samples[neg[j][i]],other)
        self.assertGreater(kinds['adjacent'],0)
        self.assertEqual(epoch_indices(rows,cfg,1,Policy(adjacent_rate=0))[2]['adjacent'],0)
        self.assertEqual(epoch_indices(rows,cfg,1,Policy(adjacent_rate=1))[2]['adjacent'],120)

    def test_reflection_and_matched_geometry(self):
        x = torch.arange(72.).reshape(2,1,6,6)
        moved = translate(x,torch.tensor([[1,0],[-1,2]]))
        ref = F.pad(x,(2,2,2,2),mode='reflect')
        self.assertTrue(torch.equal(moved[0],ref[0,:,2:8,1:7]))
        self.assertTrue(torch.equal(moved[1],ref[1,:,:6,3:9]))
        def check(a,b):
            self.assertTrue(torch.equal(b[:2]+100,b[2:]))
            return b.mean((1,2,3))
        dc_logits(check,x,x+100,Policy(2,style='plain'),None,torch.Generator())

    def test_baseline_matches_production_pair_scores(self):
        torch.set_num_threads(1)
        x, n = torch.rand(2,2,1,32,32)
        net = SameSource(4,2)
        torch.manual_seed(123)
        p1,n1 = pair_logits(net,x,n)
        torch.manual_seed(123)
        p2,n2 = dc_logits(net,x,n,Policy(),None,None)
        self.assertTrue(torch.equal(p1,p2) and torch.equal(n1,n2))

    def test_auc_ties_and_fixed_threshold(self):
        result = binary(np.array([0.,1.]), np.array([-1.,0.]))
        self.assertEqual(result['auc'],.875)
        self.assertEqual(result['ba'],.75)

    def test_operating_point_and_patient_resampling(self):
        pos, neg = np.array([3.,4.]), np.array([1.,2.])
        t = cutpoint(pos,neg)
        self.assertTrue((pos>=t).all() and (neg<t).all())
        refs = [dict(rate=np.arange(6)/10 + seed/10) for seed in range(3)]
        arms = [dict(rate=item['rate']+.1) for item in refs]
        interval = aggregate({'base':refs, 'trial':arms})['trial_minus_base']['rate']
        np.testing.assert_allclose(interval, [.1,.1,.1])
