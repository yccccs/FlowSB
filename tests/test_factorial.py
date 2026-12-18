import random
import unittest
from pathlib import Path

import numpy as np
import torch

from experiments.factor_report import dc_metrics, dt_metrics, ci
from experiments.factorial import DC, DT, split_people
from experiments.factor_eval import dc_panel, dt_panel, match_mean
from experiments.scorer_study import dc_logits, epoch_indices, gamma_view, jitter_offsets, view
from flowsb.config import parse
from flowsb.data import Negatives, Slice
from flowsb.scorers import augment, pair_logits, rich_log


def example():
    return {d:[Slice(Path(d, str(i), a, str(z)), str(i), a, z)
               for i in range(4) for a in 'xyz' for z in (20,21,40,41)] for d in 'AB'}


class Factorial(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_no_reuse(self):
        names = {f'{i}-{site}-0' for i in range(170) for site in ('Guys','HH','IOP')}
        groups, used = split_people(names)
        for phase, count in [('fit',24),('screen',8),('confirm',16)]:
            for d in 'AB':
                patients = set(groups[phase][d])
                self.assertEqual(len(patients),count)
                self.assertFalse(used & patients)
                used.update(patients)

    def test_matched_negatives_and_geometry(self):
        rows = example()
        cfg = parse('pretrain',['dc'])
        draws = {}
        self.assertEqual(len(DC),8)
        for policy in DC.values():
            sample = epoch_indices(rows,cfg,3,policy)
            self.assertEqual(draws.setdefault(policy.adjacent_rate, sample), sample)
        self.assertEqual(draws[.75][0],draws[1/3][0])
        self.assertGreater(draws[.75][2]['adjacent'],draws[1/3][2]['adjacent'])
        def offsets(r, p):
            return jitter_offsets(2048,r,'cpu',torch.Generator().manual_seed(0),p)
        for p in (.25,2/3):
            self.assertTrue(torch.equal(offsets(1,p).any(1),offsets(2,p).any(1)))
        a,b = offsets(2,.25),offsets(2,2/3)
        self.assertTrue(torch.equal(a[a.any(1)],b[a.any(1)]))

    def test_production_views_match_r2_and_rich_log(self):
        x = torch.linspace(-1.,1.,32*16*16).reshape(32,1,16,16)
        negative = x.flip(0)
        torch.manual_seed(31)
        expected = view(x,'rich_log',None)
        torch.manual_seed(31)
        self.assertTrue(torch.equal(rich_log(x),expected))
        def pairs(a,b):
            return torch.cat([a,b],1)
        torch.manual_seed(17)
        expected = dc_logits(pairs,x,negative,DC['r2p67a75'],None,None)
        torch.manual_seed(17)
        actual = pair_logits(pairs,x,negative,r2=True)
        for a,b in zip(actual,expected):
            self.assertTrue(torch.equal(a,b))

    def test_r2_negative_mix_and_missing_categories(self):
        rows = example()['A']
        rng = random.Random(57)
        sampler = Negatives(rows)
        kinds = [sampler.choose(rows[0],rng,.75)[1] for _ in range(10000)]
        for kind,rate in [('adjacent',.75),('patient',.125),('layer',.125)]:
            self.assertAlmostEqual(kinds.count(kind)/len(kinds),rate,delta=.015)
        self.assertEqual(Negatives(rows[:2]).choose(rows[0],rng,.75)[1],'adjacent')
        self.assertEqual(Negatives(rows[:4:2]).choose(rows[0],rng,.75)[1],'layer')
        control = Negatives(rows,adjacent=False)
        self.assertEqual({control.choose(rows[0],rng,.75)[1] for _ in range(100)}, {'patient','layer'})

    def test_gamma_reuses_all_other_draws(self):
        x = torch.linspace(-1.,1.,256).reshape(4,1,8,8)
        sigma = torch.rand(4,1,1,1)*.08
        torch.manual_seed(77)
        original = augment(x,noise=sigma)
        torch.manual_seed(77)
        self.assertTrue(torch.equal(original, gamma_view(x,sigma,(.75,1.25))))
        for name in DT:
            torch.manual_seed(11)
            rng = torch.Generator().manual_seed(17)
            data = view(x,name,rng)
            self.assertTrue(torch.isfinite(data).all())
            if name == 'rich':
                state = torch.get_rng_state(), rng.get_state()
            self.assertTrue(torch.equal(torch.get_rng_state(),state[0]))
            self.assertTrue(torch.equal(rng.get_state(),state[1]))

    def test_control_inputs(self):
        rows = example()
        x = torch.rand(96,1,12,12)*2-1
        for ref in [x*.8,(x+.3).clamp(-1,1)]:
            add = match_mean(x,ref)
            self.assertLess((add.mean((1,2,3))-ref.mean((1,2,3))).abs().max(),2e-5)
        dt,dc = dt_panel(x),dc_panel(x,rows)
        self.assertTrue(torch.equal(dt['g1.000'][0],x))
        self.assertTrue(torch.equal(dc['adjacent'][1][0::2],x[1::2]))
        for side in ('shift','down','left','up'):
            self.assertTrue(torch.equal(dc[side+'1'][0],dc['adjacent'][0]))

    def test_rates_and_calibration_use_screen_only(self):
        x = torch.rand(96,1,12,12)*2-1
        raw = np.r_[-np.ones(48),np.ones(48)]
        dt = {k:raw.copy() for k in dt_panel(x)}
        screen = {'clean':2*raw}
        dt['g0.650'] -= 2
        dt['noise03'] += .1
        row,_ = dt_metrics(dt,screen)
        self.assertAlmostEqual(row['margin'],.08)
        self.assertEqual(row['T1_noise03_apparent_progress'],1)
        self.assertEqual(row['T2_noise03_apparent_progress'],0)
        self.assertEqual(row['floor'],0)
        self.assertEqual(row['g0.650_auc'],1.)
        dc = {k:np.ones(96) for k in dc_panel(x,example())}
        dc.update(adjacent=np.zeros(96),shift1=-np.ones(96),grad_shift1_loss_l2=raw,
                  grad_noise03_cos=raw)
        held = {k:v+2 for k,v in dc.items()}
        held['shift1'] += 2
        row,_ = dc_metrics(dc,held)
        self.assertEqual(row['rank1'],.75)
        self.assertEqual(row['adjacent'],0.)
        self.assertEqual(row['cal_accept1'],0.)
        self.assertEqual(row['cal_reject'],1.)
        np.testing.assert_allclose(ci(np.r_[np.ones(4),np.zeros(4)]), [.5]*3)
        np.testing.assert_allclose(ci(np.r_[np.ones(4),np.zeros(4)],difference=True), [-1.]*3)
