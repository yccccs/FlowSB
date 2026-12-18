import unittest
from pathlib import Path

import torch

from experiments.factorial import DC, DT, split_people
from experiments.factor_eval import dc_panel, dt_panel, match_mean
from experiments.scorer_study import epoch_indices, gamma_view, jitter_offsets, view
from flowsb.config import parse
from flowsb.data import Slice
from flowsb.scorers import augment


def example():
    return {d:[Slice(Path(d, str(i), a, str(z)), str(i), a, z)
               for i in range(4) for a in 'xyz' for z in (20,21,40,41)] for d in 'AB'}


class Factorial(unittest.TestCase):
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
