"""Clipped metrics, range diagnostics and best selection without model training."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
import torch

from options.flow_options import parse_options
from train import train
from util.evaluation import evaluate, image_metrics
from util.image_range import out_of_range_metrics
from util.runtime import save_checkpoint


class DoubledSampler(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.device = torch.device('cpu')

    def sample(self, source, forward, deterministic=False, return_states=False):
        prediction = 2 * source
        return prediction, [source, prediction]


class ScriptedModel(DoubledSampler):
    """Two prescribed predictions; no learned parameters are updated."""
    def __init__(self, opt):
        super().__init__()
        self.opt = opt
        self.G = torch.nn.Linear(1, 1)
        self.optimizers = []
        self.updates = 0

    def optimize(self, data, independent):
        self.updates += 1
        return {'G': 0.}

    def sample(self, source, forward, deterministic=False, return_states=False):
        prediction = torch.full_like(source, (.4, 1.4)[self.updates - 1])
        return prediction, [source, prediction]


class EvaluationTests(unittest.TestCase):
    def test_shared_validation_seed_replays_noise_and_restores_training_rng(self):
        class RandomSampler(DoubledSampler):
            def sample(self, source, forward, deterministic=False, return_states=False):
                prediction = torch.rand_like(source).mul(2).sub(1)
                return prediction, [source, prediction]

        batch = dict(A=torch.zeros(1, 1, 16, 16), B=torch.ones(1, 1, 16, 16))
        results = []
        for seed in (2, 7):
            torch.manual_seed(seed)
            before = torch.get_rng_state().clone()
            results.append(evaluate(RandomSampler(), [batch], seed=19))
            self.assertTrue(torch.equal(before, torch.get_rng_state()))
        self.assertEqual(results[0], results[1])

    def test_range_magnitude_and_in_range_zero(self):
        image = torch.tensor([-1.5, -1., 0., 1., 1.25], requires_grad=True)
        values = out_of_range_metrics(image)
        self.assertAlmostEqual(values['out_of_range_mean'], .15)
        self.assertEqual(values['out_of_range_max'], .5)
        self.assertEqual(out_of_range_metrics(image[1:4]),
                         dict(out_of_range_mean=0., out_of_range_max=0.))
        self.assertIsNone(image.grad)

    def test_metrics_use_clipped_float_prediction(self):
        target = torch.linspace(-.9, .9, 256, dtype=torch.float64).reshape(1, 1, 16, 16)
        prediction = target + .051
        prediction[:, :, :4] = -1.2
        prediction[:, :, -4:] = 1.5
        original = prediction.clone()
        metrics = image_metrics(prediction, target)
        reference = (target.numpy()[0, 0] + 1) / 2
        raw = (prediction.numpy()[0, 0] + 1) / 2
        clipped = np.clip(raw, 0, 1)
        self.assertAlmostEqual(metrics['PSNR'], peak_signal_noise_ratio(reference, clipped, data_range=1))
        self.assertAlmostEqual(metrics['SSIM'], structural_similarity(
            reference, clipped, data_range=1, win_size=11, gaussian_weights=True,
            sigma=1.5, use_sample_covariance=False))
        self.assertGreater(metrics['PSNR'], peak_signal_noise_ratio(reference, raw, data_range=1))
        self.assertNotAlmostEqual(metrics['PSNR'], peak_signal_noise_ratio(
            reference, np.rint(clipped * 255) / 255, data_range=1), places=6)
        self.assertAlmostEqual(metrics['out_of_range_mean'], .175)
        self.assertAlmostEqual(metrics['out_of_range_max'], .5)
        self.assertTrue(torch.equal(prediction, original))

    def test_evaluation_aggregates_amplitude_and_preserves_raw_predictions(self):
        model = DoubledSampler()
        batches = [dict(A=torch.full((1, 1, 16, 16), a), B=torch.full((1, 1, 16, 16), b),
                        A_path=['%d.png' % i], B_path=['%d.png' % i])
                   for i, (a, b) in enumerate(((.75, -.75), (.9, -.6)))]
        before = torch.get_rng_state().clone()
        with tempfile.TemporaryDirectory(dir='runs') as tmp:
            result = evaluate(model, batches, output=tmp, save_all=True)
            for direction, mean, maximum in [('AtoB', .65, .8), ('BtoA', .35, .5)]:
                self.assertAlmostEqual(result[direction]['out_of_range_mean'], mean)
                self.assertAlmostEqual(result[direction]['out_of_range_max'], maximum)
                self.assertEqual(result[direction]['num_images'], 2)
                self.assertNotIn('out_of_range', result[direction])
            saved = Path(tmp) / 'AtoB' / '0'
            self.assertTrue((np.load(saved / 'prediction.npy') == 1.5).all())
            with Image.open(saved / 'state_01.png') as png:
                self.assertTrue((np.asarray(png) == 255).all())
        self.assertTrue(model.training)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))


class BestCheckpointTests(unittest.TestCase):
    def run_scripted_training(self, root, resume=None):
        opt = parse_options(args=['--device', 'cpu', '--name', 'metric_test',
                                 '--checkpoints_dir', str(root), '--epochs', '1',
                                 '--decay_epochs', '0', '--max_steps', '2',
                                 '--val_freq', '1', '--save_freq', '100', '--print_freq', '100'])
        opt.resume = resume
        batch = dict(A=torch.full((1, 1, 16, 16), .8), B=torch.full((1, 1, 16, 16), .8),
                     A_path=['sample.png'], B_path=['sample.png'])
        loader = lambda config, phase, *args, **kwargs: [batch] if phase == 'val' else [batch, batch]
        with patch('train.FlowSBModel', ScriptedModel), patch('train.create_loader', side_effect=loader), \
                contextlib.redirect_stdout(io.StringIO()):
            train(opt)
        return root / opt.name

    def test_best_uses_clipped_validation_score(self):
        # Relative to target .8: raw .4 is better than 1.4, but clipped 1.0 is best.
        with tempfile.TemporaryDirectory(dir='runs') as tmp:
            directory = self.run_scripted_training(Path(tmp))
            records = [json.loads(line) for line in (directory / 'validation.jsonl').read_text().splitlines()]
            self.assertEqual([r['metric_prediction_range'] for r in records], [[-1, 1], [-1, 1]])
            first, last = [r['metrics']['AtoB'] for r in records]
            self.assertGreater(last['PSNR'], first['PSNR'])
            best = torch.load(directory / 'best.pt', map_location='cpu')
            self.assertEqual(best['step'], 2)
            self.assertEqual(best['metric_prediction_range'], [-1, 1])
            self.assertAlmostEqual(best['best_score'], last['PSNR'] + 20 * last['SSIM'])

    def test_resume_resets_only_legacy_raw_score(self):
        for clipped in (False, True):
            with self.subTest(clipped=clipped), tempfile.TemporaryDirectory(dir='runs') as tmp:
                root = Path(tmp)
                opt = parse_options(args=['--device', 'cpu', '--name', 'metric_test',
                                         '--checkpoints_dir', str(root), '--epochs', '1', '--decay_epochs', '0'])
                directory = root / opt.name
                directory.mkdir()
                checkpoint_path = directory / 'best.pt'
                save_checkpoint(ScriptedModel(opt), checkpoint_path, 1, 0, 0, 1e6)
                checkpoint = torch.load(checkpoint_path, map_location='cpu')
                if not clipped:
                    checkpoint.pop('metric_prediction_range')
                    torch.save(checkpoint, checkpoint_path)
                self.run_scripted_training(root, resume=str(checkpoint_path))
                best = torch.load(checkpoint_path, map_location='cpu')
                self.assertEqual(best['step'], 0 if clipped else 2)
                self.assertEqual(best['metric_prediction_range'], [-1, 1])
                latest = torch.load(directory / 'latest.pt', map_location='cpu')
                self.assertEqual(latest['best_score'], best['best_score'])


if __name__ == '__main__':
    unittest.main()
