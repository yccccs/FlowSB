"""Small V3 ablations. Historical B0 and B1 remain on the UNSB branch."""
import unittest

import torch

from flowsb.distributed import World
from flowsb.model import FlowSB
from tests.test_v3_gradients import meta, synthetic, tiny


class Stages(unittest.TestCase):
    def test_progressive_ablations(self):
        torch.set_num_threads(1)
        for stage in range(2, 7):
            with self.subTest(stage=stage):
                torch.manual_seed(281)
                cfg = tiny()
                if stage < 3:
                    cfg.lambda_rec = cfg.lambda_cyc = 0.
                if stage < 4:
                    cfg.lambda_prog = cfg.lambda_pi = 0.
                if stage < 5:
                    cfg.lambda_id = cfg.lambda_anchor = 0.
                if stage < 6:
                    cfg.no_time_weights = True
                    cfg.bridge_grad_alpha = 0.
                model = FlowSB(cfg, World('cpu'), 'fixture', meta())
                for step in (1, 2):
                    log = model.optimize(synthetic(71+step), 1, step, k=0)
                    self.assertEqual(log['G/updates'],step)
                self.assertIn('AB/f/queue/online',log)
                self.assertEqual('AB/cyc' in log,stage>=3)
                self.assertEqual('AB/pi' in log,stage>=4)
                self.assertEqual('AB/id' in log,stage>=5)
                self.assertEqual(log['AB/f/inverse'],4 if stage==6 else 1)

    def test_full_size_latent_and_no_extra_final_call(self):
        from flowsb.paths import sample_path
        from flowsb.unit import SpatialVAE
        torch.set_num_threads(1)
        cfg = tiny(['--size','256','--ngf','64'])
        g = SpatialVAE(cfg)
        self.assertEqual(g.noise(torch.zeros(1,1,256,256)).shape,(1,256,64,64))
        cfg = tiny()
        g = SpatialVAE(cfg)
        seen = []
        g.register_forward_hook(lambda net,args,out: seen.append((int(args[1][0]),out.endpoint)))
        out, states = sample_path(g,torch.rand(1,1,32,32),cfg,save=True)
        self.assertEqual([i for i,_ in seen],list(range(4)))
        self.assertTrue(torch.equal(out,seen[-1][1]))
        self.assertFalse(torch.equal(states[1],seen[0][1]))
