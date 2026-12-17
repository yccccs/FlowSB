import unittest
from types import SimpleNamespace

import torch

from flowsb.latent import LatentQueue, full_mmd, online_mmd
from flowsb.paths import (bridge_step, grad_scale, prepare_call, reverse_index, sample_path,
                          time_grid, weights)
from flowsb.unit import SpatialVAE


def small():
    return SimpleNamespace(ngf=4, n_downsample=2, enc_resblocks=1, dec_resblocks=1,
                           num_timesteps=4, tau=.04, share_epsilon=False, seed=5,
                           mmd_warmup=0, mmd_scales=[.5, 1., 2.], latent_queue_size=2)


class Math(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(11)

    def test_spatial_posterior(self):
        g, b = SpatialVAE(small()).eval(), SpatialVAE(small())
        self.assertFalse(set(g.parameters()) & set(b.parameters()))
        x, t = torch.randn(2, 1, 32, 40), torch.tensor([0, 2])
        eps = g.noise(x)
        y = g(x, t, eps)
        self.assertEqual(y.z.shape, (2, 16, 8, 10))
        self.assertEqual(y.endpoint.shape, x.shape)
        self.assertTrue(torch.equal(y.endpoint, g(x, t, eps).endpoint))
        self.assertFalse(torch.equal(y.endpoint, g(x, 3-t, eps).endpoint))
        self.assertFalse(torch.equal(g(x, t).endpoint, g(x, t).endpoint))
        self.assertTrue(torch.equal(y.logvar, torch.zeros_like(y.logvar)))
        self.assertTrue(torch.equal(y.z, y.mu + eps))
        self.assertTrue(torch.allclose(y.z, y.mu + (y.logvar*.5).exp()*eps))
        y.endpoint.mean().backward()
        for layer in (g.mu, g.logvar, g.enc_res[0].bias, g.dec_res[0].bias):
            self.assertGreater(layer.weight.grad.abs().sum(), 0)
        # Fix z to zero to rule out a deterministic image bypass.
        with torch.no_grad():
            g.mu.weight.zero_()
            self.assertTrue(torch.equal(g(x, t, eps*0).endpoint, g(-x, t, eps*0).endpoint))

    def test_grid_and_compensation(self):
        for n in (2, 4, 5):
            grid = time_grid(n)
            self.assertTrue(torch.allclose(grid + grid.flip(0), torch.ones_like(grid)))
            self.assertEqual(sorted(reverse_index(k, n) for k in range(n)), list(range(n)))
            for k in range(n):
                l = reverse_index(k, n)
                if k < n-1:
                    self.assertEqual(k+l+2, n)
                x = torch.ones(1)
                y = torch.tensor([3.], requires_grad=True)
                t, s = k/n, (k+1)/n
                b = (s-t)/(1-t)
                out = bridge_step(x, y, k, n, .2, x)
                self.assertAlmostEqual(out.item(), 1+2*b+(.2*(s-t)*(1-s)/(1-t))**.5, places=6)
                if k == n-1:
                    self.assertIs(out, y)
                for alpha in (0, .5, 1):
                    wd, wc = weights(t, 2, .1)
                    self.assertAlmostEqual(wc, weights(1-t, 2, .1)[0])
                    p = grad_scale(out, wd*b**(-alpha))
                    self.assertTrue(torch.equal(p, out))
                    self.assertAlmostEqual(torch.autograd.grad(p, y, retain_graph=True)[0].item(),
                                           wd*b**(1-alpha), places=6)

    def test_detached_history_and_replay(self):
        cfg = small()
        g = SpatialVAE(cfg)
        for cfg.share_epsilon in (False, True):
            x = torch.randn(1, 1, 32, 32, requires_grad=True)
            seen = []
            handle = g.register_forward_hook(lambda m, args, out: seen.append(args[2]))
            f = prepare_call(g, x, 2, cfg)
            self.assertEqual(torch.equal(seen[0], f.eps), cfg.share_epsilon)
            handle.remove()
            b = prepare_call(g, f.endpoint, 0, cfg)
            self.assertTrue(torch.equal(b.x, f.replay(g).endpoint))
            self.assertFalse(f.x.requires_grad or b.x.requires_grad)
            b.replay(g).endpoint.sum().backward()
            self.assertIsNone(x.grad)

    def test_mmd_only_current(self):
        q = torch.randn(1, 3, 2, 2, requires_grad=True)
        h = torch.randn(9, 3, 2, 2, requires_grad=True)
        p = torch.randn(10, 3, 2, 2, requires_grad=True)
        loss, _ = online_mmd(q, h, p, small().mmd_scales)
        loss.backward()
        u = full_mmd(torch.cat([h.detach(), q]), p.detach(), small().mmd_scales)
        self.assertTrue(torch.allclose(q.grad, 10*torch.autograd.grad(u, q)[0], atol=1e-6))
        self.assertIsNone(h.grad)
        self.assertIsNone(p.grad)
        negative, _ = online_mmd(q, h*100, q.expand_as(p), [1])
        self.assertLess(negative, 0)

    def test_queue_transaction(self):
        fifo = LatentQueue(small())
        key = ('AB', 1)
        for step in (1, 2, 3, 4):
            for _ in range(2):
                loss, stats = fifo.observe(key, torch.randn(2, 3, requires_grad=True), step, True)
                if step < 3:
                    self.assertEqual(loss.item(), 0)
                else:
                    self.assertIn('U', stats)
                self.assertEqual(stats['occupancy'], min(step-1, 2))
            fifo.finish(step != 4, step, lambda items, rng: rng.choice(items))
        self.assertEqual([i for i, _ in fifo.history[key]], [2, 3])
        self.assertEqual(sum(map(len, fifo.history.values())), 2)
        self.assertFalse(fifo.history[key][0][1].requires_grad)
