"""Mathematical, gradient and checkpoint regression tests for the shared flow."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from models.bridge import endpoint, time_grid, transition
from models.flow_sb_model import FlowSBModel, set_grad
from models.losses_sesim import MINDLoss
from options.flow_options import parse_options
from data.ixi_dataset import create_loader
from util.evaluation import evaluate
from util.runtime import seed_everything, rng_state, restore_rng, save_checkpoint


def options():
    return parse_options(args=['--device', 'cpu', '--ngf', '8', '--ndf', '8',
                               '--blocks', '1', '--crop_size', '64', '--load_size', '64'])


class BridgeTests(unittest.TestCase):
    def test_grid_and_single_step(self):
        self.assertTrue(torch.allclose(time_grid(5, 'cpu'), torch.tensor([0., .5, .74, .86, .94, 1.])))
        self.assertTrue(torch.equal(time_grid(1, 'cpu'), torch.tensor([0., 1.])))

    def test_endpoint_identity(self):
        x, v = torch.randn(3, 1, 8, 8), torch.randn(3, 1, 8, 8)
        t = torch.tensor([0., .37, 1.])
        a, b = endpoint(x, t, v, False), endpoint(x, t, v, True)
        self.assertTrue(torch.allclose(b - a, v, atol=1e-6))
        self.assertTrue(torch.allclose((1-t[:, None, None, None])*a + t[:, None, None, None]*b, x, atol=1e-6))

    def test_transition_mean_and_variance_both_directions(self):
        for t, next_t in ((.5, .74), (.74, .5)):
            x, v = torch.randn(2, 1, 8, 8), torch.randn(2, 1, 8, 8)
            time, next_time = torch.full((2,), t), torch.full((2,), next_t)
            noise = torch.randn_like(x)
            remain = 1-t if next_t > t else t
            delta = next_t-t
            sigma = (.2 * abs(delta) * (1-abs(delta)/remain)) ** .5
            actual = transition(x, time, next_time, v, .2, noise)
            self.assertTrue(torch.allclose(actual, x + delta*v + sigma*noise, atol=1e-6))

    def test_final_variance_zero(self):
        x, v = torch.randn(2, 1, 8, 8), torch.randn(2, 1, 8, 8)
        for start, end, forward in ((.94, 1., True), (.5, 0., False)):
            t, s = torch.full((2,), start), torch.full((2,), end)
            actual = transition(x, t, s, v, .3, torch.randn_like(x)*1e6)
            self.assertTrue(torch.allclose(actual, endpoint(x, t, v, forward), atol=1e-6))


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        seed_everything(123)
        self.opt = options()
        self.model = FlowSBModel(self.opt)
        self.first = {'A': torch.rand(1, 1, 64, 64)*2-1, 'B': torch.rand(1, 1, 64, 64)*2-1}
        self.second = {k: torch.randn_like(v) for k, v in self.first.items()}

    def batch(self, forward=True):
        return self.model.prepare_direction(self.first['A'], self.second['A'], self.first['B'], forward)

    def test_shape_unbounded_output_and_time_gradient(self):
        x = self.first['A']
        output = self.model.G(x, torch.tensor([.3]), self.model.latent(x))
        self.assertEqual(output.shape, x.shape)
        output.square().mean().backward()
        for name in ('time.mlp.2.weight', 'residual.0.time.weight', 'residual.0.conv1.weight'):
            gradient = dict(self.model.G.named_parameters())[name].grad
            self.assertGreater(gradient.abs().sum().item(), 0, name)
        with torch.no_grad():
            self.model.G.up[-1].bias.fill_(4.)
            self.assertGreater(self.model.G(x, torch.zeros(1), self.model.latent(x)).min().item(), 1)

    def test_prefix_detached(self):
        batch = self.batch()
        for key in ('state', 'state2', 'fake', 'fake2', 'boundary'):
            self.assertFalse(batch[key].requires_grad)

    def test_all_losses_update_shared_generator(self):
        before = self.model.G.up[-1].weight.detach().clone()
        logs = self.model.optimize(self.first, self.second)
        self.assertTrue(all(np.isfinite(v) for v in logs.values()))
        self.assertGreater(logs['grad_norm'], 0)
        self.assertFalse(torch.equal(before, self.model.G.up[-1].weight))
        self.assertEqual(sum(isinstance(m, type(self.model.G)) for m in self.model.modules()), 1)
        for direction in ('AtoB', 'BtoA'):
            for loss in ('GAN', 'SB', 'MIND', 'FM', 'cyc'):
                self.assertIn(direction + '/' + loss, logs)

    def test_each_loss_has_gradient_in_both_directions(self):
        set_grad([self.model.D, self.model.E], False)
        for forward, direction in ((True, 'AtoB'), (False, 'BtoA')):
            for active in ('GAN', 'SB', 'MIND', 'FM', 'cyc'):
                for name in ('GAN', 'SB', 'MIND', 'FM', 'cyc'):
                    setattr(self.opt, 'lambda_' + name, float(name == active))
                self.model.G.zero_grad(set_to_none=True)
                loss, _ = self.model.generator_loss(direction, self.batch(forward))
                loss.backward()
                norm = sum(p.grad.abs().sum().item() for p in self.model.G.parameters() if p.grad is not None)
                self.assertGreater(norm, 0, direction + '/' + active)

    def test_fm_teacher_detached_and_same_latent(self):
        self.opt.lambda_GAN = self.opt.lambda_SB = self.opt.lambda_MIND = self.opt.lambda_cyc = 0
        batch = self.batch()
        calls = []
        def capture(module, inputs, output):
            output.retain_grad()
            calls.append((inputs, output))
        handle = self.model.G.register_forward_hook(capture)
        loss, _ = self.model.generator_loss('AtoB', batch)
        loss.backward()
        handle.remove()
        boundary, student = calls[1], calls[2]
        self.assertFalse(student[0][0].requires_grad)
        self.assertEqual(boundary[0][2].data_ptr(), student[0][2].data_ptr())
        grad = boundary[1].grad
        self.assertTrue(grad is None or grad.abs().sum() == 0)
        self.assertGreater(student[1].grad.abs().sum().item(), 0)

    def test_cycle_same_latent_and_gradients_through_both_calls(self):
        self.opt.lambda_GAN = self.opt.lambda_SB = self.opt.lambda_MIND = self.opt.lambda_FM = 0
        batch = self.batch(False)
        calls = []
        def capture(module, inputs, output):
            output.retain_grad()
            calls.append((inputs, output))
        handle = self.model.G.register_forward_hook(capture)
        with patch('torch.randn_like', side_effect=AssertionError('Cycle used bridge noise')):
            loss, _ = self.model.generator_loss('BtoA', batch)
            loss.backward()
        handle.remove()
        self.assertEqual(calls[1][0][2].data_ptr(), calls[2][0][2].data_ptr())
        self.assertTrue(calls[2][0][0].requires_grad)
        self.assertGreater(calls[1][1].grad.abs().sum().item(), 0)
        self.assertGreater(calls[2][1].grad.abs().sum().item(), 0)

    def test_optional_nce_edge_and_core_ablation(self):
        self.opt.lambda_NCE = self.opt.lambda_edge = .1
        self.opt.lambda_FM = self.opt.lambda_cyc = self.opt.lambda_MIND = 0
        model = FlowSBModel(self.opt)
        logs = model.optimize(self.first, self.second)
        self.assertTrue(all(np.isfinite(v) for v in logs.values()))
        self.assertGreater(logs['AtoB/NCE'], 0)
        self.assertGreater(sum(p.grad.abs().sum().item() for p in model.projector.parameters()), 0)

    def test_batch_two_and_single_bridge_step(self):
        self.opt.num_timesteps = 1
        model = FlowSBModel(self.opt)
        first = {key: value.repeat(2, 1, 1, 1) for key, value in self.first.items()}
        second = {key: value.repeat(2, 1, 1, 1) for key, value in self.second.items()}
        logs = model.optimize(first, second)
        self.assertEqual(logs['AtoB/time'], 0.)
        self.assertEqual(logs['BtoA/time'], 1.)
        self.assertTrue(all(np.isfinite(v) for v in logs.values()))

    def test_loss_weights_and_real_time_entropy_factor(self):
        for forward, direction in ((True, 'AtoB'), (False, 'BtoA')):
            batch = self.batch(forward)
            total, logs = self.model.generator_loss(direction, batch)
            remaining = 1 - batch['time'][0].item() if forward else batch['time'][0].item()
            expected_sb = (logs[direction + '/transport']
                           - 2*self.opt.tau*remaining*logs[direction + '/entropy_proxy'])
            self.assertAlmostEqual(logs[direction + '/SB'], expected_sb, places=6)
            weighted = sum(getattr(self.opt, 'lambda_' + name) * logs[direction + '/' + name]
                           for name in ('GAN', 'SB', 'MIND', 'FM', 'cyc'))
            self.assertAlmostEqual(total.item(), weighted, places=6)

    def test_deterministic_sampling_reuses_z(self):
        x = self.first['A']
        z = self.model.latent(x)
        one = self.model.sample(x, deterministic=True, z=z)
        torch.randn(5)
        two = self.model.sample(x, deterministic=True, z=z)
        self.assertTrue(torch.equal(one, two))
        with patch.object(self.model, 'latent', wraps=self.model.latent) as latent:
            self.model.sample(x)
            self.assertEqual(latent.call_count, self.opt.num_timesteps)

    def test_checkpoint_replays_next_update(self):
        self.model.optimize(self.first, self.second)
        temporary_root = Path('runs')
        temporary_root.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=temporary_root) as tmp:
            path = Path(tmp) / 'state.pt'
            save_checkpoint(self.model, path, 1, 1, 1, 0.)
            expected = self.model.optimize(self.first, self.second)
            state = torch.load(path)
            resumed = FlowSBModel(self.opt)
            resumed.load_state_dict(state['model'])
            for optimizer, saved in zip(resumed.optimizers, state['optimizers']):
                optimizer.load_state_dict(saved)
            restore_rng(state['rng'])
            actual = resumed.optimize(self.first, self.second)
            self.assertEqual(expected, actual)
            for key, value in self.model.state_dict().items():
                self.assertTrue(torch.equal(value, resumed.state_dict()[key]), key)

    def test_evaluation_restores_rng_and_training_mode(self):
        batch = dict(self.first, A_path=['a.png'], B_path=['a.png'])
        before = torch.get_rng_state().clone()
        one = evaluate(self.model, [batch])
        self.assertTrue(self.model.training)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        self.assertEqual(one, evaluate(self.model, [batch]))

    def test_loader_resume_and_distinct_streams(self):
        first = create_loader(self.opt, 'train', epoch=2, stream=0)
        replay = create_loader(self.opt, 'train', epoch=2, stream=0)
        a, b = next(iter(first)), next(iter(replay))
        self.assertEqual(a['A_path'], b['A_path'])
        self.assertTrue(torch.equal(a['B'], b['B']))
        other = next(iter(create_loader(self.opt, 'train', epoch=2, stream=1)))
        self.assertNotEqual(a['A_path'], other['A_path'])

    def test_mind_constant_images_and_gradient(self):
        mind = MINDLoss()
        self.assertTrue(torch.isfinite(mind.descriptor(torch.zeros(2, 1, 32, 32))).all())
        x = torch.randn(1, 1, 32, 32, requires_grad=True)
        mind(x, torch.randn_like(x)).backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertGreater(x.grad.abs().sum().item(), 0)


if __name__ == '__main__':
    unittest.main()
