"""Mathematical, gradient and checkpoint regression tests for the shared flow."""
from contextlib import contextmanager
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from models.bridge import endpoint, corrected_endpoint, gamma, time_grid, transition
from models.flow_sb_model import FlowSBModel, capture_gradients, set_grad
from models.losses_sesim import MINDLoss
from options.flow_options import parse_options
from data.ixi_dataset import create_loader
from util.evaluation import evaluate
from util.runtime import seed_everything, rng_state, restore_rng, save_checkpoint, load_checkpoint


def options():
    return parse_options(args=['--device', 'cpu', '--ngf', '8', '--ndf', '8',
                               '--blocks', '1', '--crop_size', '64', '--load_size', '64'])


class OptionTests(unittest.TestCase):
    def test_sb_entropy_flag_preserves_other_options(self):
        default = vars(parse_options(args=[]))
        transport_only = vars(parse_options(args=['--no_sb_entropy']))
        self.assertFalse(default.pop('no_sb_entropy'))
        self.assertTrue(transport_only.pop('no_sb_entropy'))
        self.assertEqual(default, transport_only)


class GradientCaptureTests(unittest.TestCase):
    def test_observation_preserves_accumulation_and_removes_hooks_on_error(self):
        parameter = torch.nn.Parameter(torch.tensor([1., 2.]))
        parameter.grad = torch.tensor([10., 20.])
        with self.assertRaisesRegex(RuntimeError, 'stop'):
            with capture_gradients([parameter]) as gradients:
                (parameter * torch.tensor([3., 4.])).sum().backward()
                (parameter * torch.tensor([-1., 2.])).sum().backward()
                raise RuntimeError('stop')
        self.assertTrue(torch.equal(gradients[0], torch.tensor([2., 6.])))
        self.assertTrue(torch.equal(parameter.grad, torch.tensor([12., 26.])))
        self.assertFalse(gradients[0].requires_grad)
        self.assertFalse(parameter._backward_hooks)
        parameter.sum().backward()
        self.assertTrue(torch.equal(gradients[0], torch.tensor([2., 6.])))


class BridgeTests(unittest.TestCase):
    def test_corrected_endpoints_and_boundary(self):
        x, displacement, eta = torch.randn(3, 3, 1, 8, 8)
        t = torch.tensor([0., .37, 1.])
        g = gamma(t, .2)[:, None, None, None]
        left = corrected_endpoint(x, t, displacement, eta, .2, False)
        right = corrected_endpoint(x, t, displacement, eta, .2, True)
        self.assertTrue(torch.allclose(right - left, displacement, atol=1e-6))
        weight = t[:, None, None, None]
        self.assertTrue(torch.allclose((1-weight)*left + weight*right, x-g*eta, atol=1e-6))
        for forward in (True, False):
            clean = endpoint(x, t, displacement, forward)
            corrected = corrected_endpoint(x, t, displacement, eta, .2, forward)
            self.assertTrue(torch.equal(clean[[0, 2]], corrected[[0, 2]]))
            self.assertTrue(torch.equal(clean, corrected_endpoint(
                x, t, displacement, torch.zeros_like(eta), .2, forward)))

    def test_gaussian_conditional_fields(self):
        # Independent unit-variance Gaussian endpoints: Var(Xt)=(1-t)^2+t^2+gamma^2.
        t, tau = torch.tensor([.2, .7]), .3
        x = torch.tensor([1., -2.])[:, None, None, None]
        variance = (1-t).square() + t.square() + tau*t*(1-t)
        score = -x / variance[:, None, None, None]
        a = (2*t-1)[:, None, None, None] * x / variance[:, None, None, None]
        eta = -gamma(t, tau)[:, None, None, None] * score
        left = corrected_endpoint(x, t, a, eta, tau, False)
        right = corrected_endpoint(x, t, a, eta, tau, True)
        self.assertTrue(torch.allclose(left, (1-t)[:, None, None, None]*x/variance[:, None, None, None]))
        self.assertTrue(torch.allclose(right, t[:, None, None, None]*x/variance[:, None, None, None]))
        uf = (right-x)/(1-t)[:, None, None, None]
        ub = (x-left)/t[:, None, None, None]
        b = a - .5*tau*(1-2*t)[:, None, None, None]*score
        self.assertTrue(torch.allclose(uf-ub, tau*score, atol=1e-6))
        self.assertTrue(torch.allclose((uf+ub)/2, b, atol=1e-6))
        for next_t, target in ((t+.1, right), (t-.1, left)):
            h = (next_t-t).abs()
            remaining = torch.where(next_t > t, 1-t, t)
            alpha = h/remaining
            noise = torch.ones_like(x)
            actual = transition(x, t, next_t, target, tau, noise)
            expected = x + alpha[:, None, None, None]*(target-x)
            expected += (tau*h*(1-alpha)).sqrt()[:, None, None, None]*noise
            self.assertTrue(torch.allclose(actual, expected))
        for next_t, target in ((torch.ones_like(t), right), (torch.zeros_like(t), left)):
            self.assertTrue(torch.allclose(transition(x, t, next_t, target, tau, x*1e6), target))

    def test_cross_loss_expectation_does_not_penalize_variance(self):
        samples = torch.tensor([-1., 3.])
        target = 2.
        cross = ((samples[:, None]-target)*(samples[None, :]-target)).mean()
        self.assertEqual(cross.item(), (samples.mean()-target).square().item())
        self.assertGreater((samples-target).square().mean().item(), cross.item())
        self.assertLess(((samples[0]-target)*(samples[1]-target)).item(), 0)

    def test_grid_and_single_step(self):
        expected = torch.tensor([0., .0954915028, .3454915028, .6545084972, .9045084972, 1.])
        self.assertTrue(torch.allclose(time_grid(5, 'cpu'), expected, atol=1e-7))
        self.assertTrue(torch.equal(time_grid(1, 'cpu'), torch.tensor([0., 1.])))

    def test_grid_symmetry_and_endpoint_density(self):
        for steps in (1, 2, 3, 4, 5, 8, 16, 32):
            with self.subTest(steps=steps):
                grid = time_grid(steps, 'cpu')
                widths = grid[1:] - grid[:-1]
                self.assertEqual(grid.shape, (steps + 1,))
                self.assertEqual(grid.device.type, 'cpu')
                self.assertFalse(grid.requires_grad)
                self.assertTrue(torch.equal(grid[[0, -1]], torch.tensor([0., 1.])))
                self.assertTrue((widths > 0).all())
                self.assertTrue(torch.allclose(grid, 1 - grid.flip(0), atol=1e-7))
                self.assertTrue(torch.allclose(widths, widths.flip(0), atol=1e-7))
                left = widths[:(steps + 1) // 2]
                self.assertTrue((left[1:] > left[:-1]).all())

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
            actual = transition(x, time, next_time, endpoint(x, time, v, next_t > t), .2, noise)
            self.assertTrue(torch.allclose(actual, x + delta*v + sigma*noise, atol=1e-6))

    def test_final_variance_zero(self):
        x, v = torch.randn(2, 1, 8, 8), torch.randn(2, 1, 8, 8)
        for steps in (1, 5, 8):
            grid = time_grid(steps, 'cpu')
            for nodes, forward in ((grid, True), (grid.flip(0), False)):
                t, s = nodes[-2].expand(2), nodes[-1].expand(2)
                actual = transition(x, t, s, endpoint(x, t, v, forward), .3, torch.randn_like(x)*1e6)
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

    def test_noise_independent_of_latent_and_feature_interface(self):
        g, x, t = self.model.G, self.first['A'], torch.tensor([.4])
        # Nonzero output weights ensure independence is not merely zero initialization.
        self.assertEqual(g.predict_noise(x, t).abs().sum().item(), 0)
        with torch.no_grad():
            g.noise_head.up[-1].weight.fill_(.01)
        z1, z2 = self.model.latent(x), self.model.latent(x)
        a1, eta1 = g.forward_fields(x, t, z1)
        a2, eta2 = g.forward_fields(x, t, z2)
        self.assertTrue(torch.equal(eta1, eta2))
        self.assertTrue(torch.equal(eta1, g.predict_noise(x, t)))
        self.assertTrue(torch.equal(a1, g(x, t, z1)))
        self.assertFalse(torch.equal(a1, a2))
        self.assertEqual([f.size(1) for f in g(x, t, z1, encode_only=True)], g.feature_channels)

    def test_interpolant_labels_and_both_student_gradients(self):
        for forward in (True, False):
            batch = self.batch(forward)
            batch['source'].requires_grad_()
            captured = []
            original = self.model.G._displacement_features
            def capture(x, time, z):
                out = original(x, time, z)
                out.retain_grad()
                captured.append((x, out, z))
                return out
            with patch.object(self.model.G, '_displacement_features', side_effect=capture):
                loss, metrics = self.model.interpolant_loss(batch, torch.tensor([.5]))
                loss.backward()
            self.assertIsNone(batch['source'].grad)
            self.assertEqual(len(captured), 2)
            for _, output, _ in captured:
                self.assertGreater(output.grad.abs().sum().item(), 0)
            self.assertFalse(torch.equal(captured[0][2], captured[1][2]))
            self.assertAlmostEqual(loss.item(), .5*(metrics['mean']+metrics['noise']), places=5)

    def test_noise_and_corrected_endpoint_gradients(self):
        g, x, t = self.model.G, self.first['A'], torch.tensor([.5])
        (g.predict_noise(x, t)-1).square().mean().backward()
        self.assertGreater(g.noise_head.up[-1].weight.grad.abs().sum().item(), 0)
        with torch.no_grad():
            g.noise_head.up[-1].weight.fill_(.01)
        g.zero_grad(set_to_none=True)
        (g.predict_noise(x, t)-1).square().mean().backward()
        for parameter in (g.stem[1].weight, g.noise_head.residual[0].conv1.weight):
            self.assertGreater(parameter.grad.abs().sum().item(), 0)
        for forward in (True, False):
            g.zero_grad(set_to_none=True)
            fields = g.forward_fields(x, t, self.model.latent(x))
            corrected_endpoint(x, t, *fields, self.opt.tau, forward).square().mean().backward()
            self.assertGreater(g.noise_head.up[-1].weight.grad.abs().sum().item(), 0)

    def test_interpolant_uses_canonical_detached_pairs(self):
        time = torch.tensor([.3, .8])
        source = torch.ones(2, 1, 8, 8, requires_grad=True)
        boundary = 3 * source
        xi = torch.full_like(source, .7)
        for forward in (True, False):
            x0, x1 = (source, boundary) if forward else (boundary, source)
            target = (x1-x0).detach()
            with patch('torch.randn_like', return_value=xi), \
                    patch.object(self.model.G, 'forward_fields', return_value=(target, xi)) as fields, \
                    patch.object(self.model.G, 'forward', return_value=target) as displacement:
                loss, metrics = self.model.interpolant_loss(
                    dict(source=source, boundary=boundary, forward=forward), time)
            state = fields.call_args[0][0]
            weight = time[:, None, None, None]
            expected = (1-weight)*x0 + weight*x1 + gamma(time, self.opt.tau)[:, None, None, None]*xi
            self.assertTrue(torch.equal(state, expected))
            self.assertFalse(state.requires_grad)
            self.assertTrue(torch.equal(state, displacement.call_args[0][0]))
            self.assertEqual(loss.item(), 0)
            self.assertEqual(metrics['mean'], 0)
            self.assertEqual(metrics['noise'], 0)

    def test_internal_generation_losses_reach_noise_head(self):
        set_grad([self.model.D, self.model.E], False)
        for forward, direction in ((True, 'AtoB'), (False, 'BtoA')):
            batch = self.batch(forward)
            batch['time'] = torch.tensor([.5])
            for active in ('GAN', 'SB', 'MIND'):
                for name in ('GAN', 'SB', 'MIND', 'FM', 'cyc'):
                    setattr(self.opt, 'lambda_' + name, float(name == active))
                self.model.G.zero_grad(set_to_none=True)
                loss, _ = self.model.generator_loss(direction, batch)
                loss.backward()
                gradient = self.model.G.noise_head.up[-1].weight.grad
                self.assertGreater(gradient.abs().sum().item(), 0, direction + '/' + active)

    def test_checkpoint_version_and_inference_noise_head(self):
        temporary_root = Path('runs')
        temporary_root.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=temporary_root) as tmp:
            path = Path(tmp) / 'state.pt'
            save_checkpoint(self.model, path, 1, 0, 0, 0.)
            state = load_checkpoint(path)
            inference = FlowSBModel(self.opt, training=False)
            inference.G.load_state_dict({key[2:]: value for key, value in state['model'].items()
                                         if key.startswith('G.')})
            self.assertEqual(state['format_version'], 2)
            parameters = {id(p) for group in self.model.optimizer_G.param_groups for p in group['params']}
            self.assertTrue(all(id(p) in parameters for p in self.model.G.noise_head.parameters()))
            for key, value in self.model.G.state_dict().items():
                self.assertTrue(torch.equal(value, inference.G.state_dict()[key]), key)
            state.pop('format_version')
            torch.save(state, path)
            with self.assertRaisesRegex(ValueError, 'V1'):
                load_checkpoint(path)

    def test_all_losses_update_shared_generator(self):
        before = self.model.G.up[-1].weight.detach().clone()
        logs = self.model.optimize(self.first, self.second)
        self.assertTrue(all(np.isfinite(v) for v in logs.values()))
        self.assertNotIn('grad_norm', logs)
        for direction in ('AtoB', 'BtoA'):
            self.assertGreater(logs[direction + '/grad_norm'], 0)
        expected = sum(getattr(self.opt, 'lambda_' + name) * logs[direction + '/' + name]
                       for direction in ('AtoB', 'BtoA')
                       for name in ('GAN', 'SB', 'MIND', 'FM', 'cyc'))
        expected += self.opt.lambda_mean*logs['SI/mean'] + self.opt.lambda_noise*logs['SI/noise']
        self.assertAlmostEqual(logs['G'], expected, places=5)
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

    def test_directional_gradients_include_si_without_cross_direction_accumulation(self):
        parameter = next(self.model.G.parameters())

        def generation(direction, batch):
            weights = (3., 0.) if batch['forward'] else (-3., 0.)
            return (parameter.flatten()[:2] * parameter.new_tensor(weights)).sum(), {}

        def interpolant(batch, time):
            weights = (0., 4.) if batch['forward'] else (0., -8.)
            loss = (parameter.flatten()[:2] * parameter.new_tensor(weights)).sum()
            return loss, dict(mean=0., noise=0., displacement_variance=0.)

        with patch.object(self.model, 'prepare_direction',
                          side_effect=lambda a, a2, b, forward: dict(forward=forward)), \
                patch.object(self.model, 'update_critics', return_value={}), \
                patch.object(self.model, 'generator_loss', side_effect=generation), \
                patch.object(self.model, 'interpolant_loss', side_effect=interpolant), \
                patch.object(self.model.optimizer_G, 'step', wraps=self.model.optimizer_G.step) as step:
            logs = self.model.optimize(self.first, self.second)
        self.assertEqual(logs['AtoB/grad_norm'], 5.)
        self.assertAlmostEqual(logs['BtoA/grad_norm'], 73**.5, places=5)
        self.assertEqual(parameter.grad.norm().item(), 4.)
        self.assertNotIn('grad_norm', logs)
        step.assert_called_once()

    def test_directional_logging_preserves_updates_and_rng_with_nce(self):
        opt = options()
        opt.lambda_NCE = .5
        monitored, reference = FlowSBModel(opt), FlowSBModel(opt)
        reference.load_state_dict(monitored.state_dict())

        @contextmanager
        def no_capture(parameters):
            yield {0: torch.zeros(1)}

        before = rng_state()
        logged = monitored.optimize(self.first, self.second)
        after = torch.get_rng_state().clone()
        restore_rng(before)
        with patch('models.flow_sb_model.capture_gradients', no_capture):
            plain = reference.optimize(self.first, self.second)
        self.assertTrue(torch.equal(after, torch.get_rng_state()))
        for key, value in logged.items():
            if not key.endswith('/grad_norm'):
                self.assertEqual(value, plain[key], key)
        for key, value in monitored.state_dict().items():
            self.assertTrue(torch.equal(value, reference.state_dict()[key]), key)
        for actual, expected in zip(monitored.optimizers, reference.optimizers):
            actual, expected = actual.state_dict(), expected.state_dict()
            self.assertEqual(actual['param_groups'], expected['param_groups'])
            for parameter, state in actual['state'].items():
                for key, value in state.items():
                    target = expected['state'][parameter][key]
                    if torch.is_tensor(value):
                        self.assertTrue(torch.equal(value, target))
                    else:
                        self.assertEqual(value, target)
        self.assertTrue(all(not p._backward_hooks for p in monitored.G.parameters()))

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
        boundary = next(call for call in calls if call[0][0] is batch['source'])
        student = next(call for call in calls if call[0][0] is not batch['source'])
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
        outward = next(call for call in calls if call[0][0] is batch['source'])
        returned = next(call for call in calls if call[0][0] is not batch['source'])
        self.assertEqual(outward[0][2].data_ptr(), returned[0][2].data_ptr())
        self.assertTrue(returned[0][0].requires_grad)
        self.assertGreater(outward[1].grad.abs().sum().item(), 0)
        self.assertGreater(returned[1].grad.abs().sum().item(), 0)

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

    def test_sb_entropy_ablation_preserves_proxy_and_legacy_default(self):
        for forward, direction in ((True, 'AtoB'), (False, 'BtoA')):
            batch = self.batch(forward)
            before = rng_state()
            enabled, enabled_logs = self.model.generator_loss(direction, batch)
            self.opt.no_sb_entropy = True
            restore_rng(before)
            disabled, disabled_logs = self.model.generator_loss(direction, batch)
            self.assertEqual(disabled_logs[direction + '/SB'], disabled_logs[direction + '/transport'])
            self.assertNotEqual(disabled_logs[direction + '/entropy_proxy'], 0.)
            for key, value in enabled_logs.items():
                if key != direction + '/SB':
                    self.assertEqual(value, disabled_logs[key], key)
            remaining = 1 - batch['time'][0].item() if forward else batch['time'][0].item()
            removed = 2 * self.opt.tau * remaining * enabled_logs[direction + '/entropy_proxy']
            self.assertAlmostEqual(disabled.item() - enabled.item(), self.opt.lambda_SB * removed, places=6)
            del self.opt.no_sb_entropy
            restore_rng(before)
            legacy, legacy_logs = self.model.generator_loss(direction, batch)
            self.assertTrue(torch.equal(enabled, legacy))
            self.assertEqual(enabled_logs, legacy_logs)
            self.opt.no_sb_entropy = False

    def test_transport_only_sb_gradient(self):
        self.opt.no_sb_entropy = True
        self.opt.lambda_GAN = self.opt.lambda_MIND = self.opt.lambda_FM = self.opt.lambda_cyc = 0.
        set_grad([self.model.D, self.model.E], False)
        parameters = tuple(self.model.G.parameters())
        for forward, direction in ((True, 'AtoB'), (False, 'BtoA')):
            batch = self.batch(forward)
            batch['time'] = torch.tensor([.37])
            fields = self.model.G.forward_fields(batch['state'], batch['time'], batch['z'])
            fake = corrected_endpoint(batch['state'], batch['time'], *fields, self.opt.tau, forward)
            transport = self.opt.lambda_SB * (batch['state'] - fake).square().mean()
            expected = torch.autograd.grad(transport, parameters, allow_unused=True)
            loss, _ = self.model.generator_loss(direction, batch)
            actual = torch.autograd.grad(loss, parameters, allow_unused=True)
            self.assertTrue(any(g is not None and g.abs().sum() > 0 for g in actual))
            for parameter, want, got in zip(parameters, expected, actual):
                want = torch.zeros_like(parameter) if want is None else want
                got = torch.zeros_like(parameter) if got is None else got
                self.assertTrue(torch.allclose(want, got, atol=1e-7, rtol=1e-5))

    def test_transport_only_step_preserves_critics_and_randomness(self):
        ablated_opt = options()
        ablated_opt.no_sb_entropy = True
        ablated = FlowSBModel(ablated_opt)
        ablated.load_state_dict(self.model.state_dict())
        old_estimator = {key: value.clone() for key, value in self.model.E.state_dict().items()}
        before = rng_state()
        enabled_logs = self.model.optimize(self.first, self.second)
        enabled_rng = torch.get_rng_state().clone()
        restore_rng(before)
        disabled_logs = ablated.optimize(self.first, self.second)
        self.assertTrue(torch.equal(enabled_rng, torch.get_rng_state()))
        self.assertTrue(all(np.isfinite(v) for v in disabled_logs.values()))
        for direction in ('AtoB', 'BtoA'):
            self.assertGreater(disabled_logs[direction + '/grad_norm'], 0.)
        for key, value in enabled_logs.items():
            if key not in ('G', 'AtoB/grad_norm', 'BtoA/grad_norm', 'AtoB/SB', 'BtoA/SB'):
                self.assertEqual(value, disabled_logs[key], key)
        for direction in ('AtoB', 'BtoA'):
            self.assertEqual(disabled_logs[direction + '/SB'], disabled_logs[direction + '/transport'])
        for name in ('D', 'E'):
            for key, value in getattr(self.model, name).state_dict().items():
                self.assertTrue(torch.equal(value, getattr(ablated, name).state_dict()[key]), name + '/' + key)
        self.assertTrue(any(not torch.equal(value, old_estimator[key])
                            for key, value in ablated.E.state_dict().items()))
        self.assertEqual(self.opt.tau, ablated_opt.tau)
        self.assertEqual(self.opt.lambda_SB, ablated_opt.lambda_SB)

    def test_sb_entropy_flag_saved_in_checkpoint(self):
        self.opt.no_sb_entropy = True
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'state.pt'
            save_checkpoint(self.model, path, 1, 0, 0, 0.)
            saved = load_checkpoint(path)['options']
        self.assertTrue(saved['no_sb_entropy'])
        self.assertEqual(saved['lambda_SB'], self.opt.lambda_SB)
        self.assertEqual(saved['tau'], self.opt.tau)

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
            state = load_checkpoint(path)
            self.assertEqual(state['format_version'], 2)
            self.assertIn('G.noise_head.up.9.weight', state['model'])
            resumed = FlowSBModel(self.opt)
            resumed.load_state_dict(state['model'])
            for optimizer, saved in zip(resumed.optimizers, state['optimizers']):
                optimizer.load_state_dict(saved)
            restore_rng(state['rng'])
            actual = resumed.optimize(self.first, self.second)
            self.assertEqual(expected, actual)
            for key, value in self.model.state_dict().items():
                self.assertTrue(torch.equal(value, resumed.state_dict()[key]), key)
            state.pop('format_version')
            torch.save(state, path)
            with self.assertRaisesRegex(ValueError, 'V1'):
                load_checkpoint(path)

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
