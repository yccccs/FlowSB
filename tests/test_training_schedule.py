"""CPU-only continuation checks; no dataset training or GPU allocation."""
from argparse import Namespace
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from options.flow_options import parse_options
from queue_resume import run, validate_completion
from train import train
from util.runtime import load_checkpoint, save_checkpoint
from util.training_schedule import final_epoch, learning_rate, resume_options


class TinyModel(torch.nn.Module):
    def __init__(self, opt):
        super().__init__()
        self.opt, self.device = opt, torch.device('cpu')
        self.G = torch.nn.Linear(1, 1)
        self.optimizers = [torch.optim.Adam(self.G.parameters(), lr=opt.lr)]

    def optimize(self, data, independent):
        optimizer = self.optimizers[0]
        optimizer.zero_grad()
        loss = self.G(torch.ones(1, 1)).square().mean()
        loss.backward()
        optimizer.step()
        return {'G': loss.item()}


class ScheduleTests(unittest.TestCase):
    def test_validation_seed_is_shared_and_preserved_across_resume(self):
        metrics = {direction: {'PSNR': 1., 'SSIM': .5} for direction in ('AtoB', 'BtoA')}
        with tempfile.TemporaryDirectory() as tmp:
            for seed in (2, 7):
                opt = parse_options(args=['--device', 'cpu', '--seed', str(seed), '--val_seed', '19',
                                          '--name', 'seed%d' % seed, '--checkpoints_dir', tmp,
                                          '--epochs', '2', '--decay_epochs', '0', '--max_steps', '1'])
                directory = Path(tmp) / opt.name
                with patch('train.FlowSBModel', TinyModel), \
                        patch('train.create_loader', return_value=[None, None, None]), \
                        patch('train.evaluate', return_value=metrics) as evaluate, \
                        contextlib.redirect_stdout(io.StringIO()):
                    train(opt)
                    checkpoint = load_checkpoint(directory / 'latest.pt')
                    self.assertEqual(checkpoint['options']['seed'], seed)
                    self.assertEqual(checkpoint['options']['val_seed'], 19)
                    resumed = parse_options(args=['--device', 'cpu', '--resume', str(directory / 'latest.pt'),
                                                  '--max_steps', '2'])
                    train(resumed)
                    self.assertEqual([c.kwargs['seed'] for c in evaluate.call_args_list], [19, 19])
                rows = [json.loads(line) for line in (directory / 'validation.jsonl').read_text().splitlines()]
                self.assertEqual([(r['step'], r['val_seed']) for r in rows], [(1, 19), (2, 19)])

    def test_validation_seed_legacy_fallback_and_explicit_override(self):
        opt = self.options()
        opt.seed = 7
        saved = vars(opt).copy()
        saved.pop('val_seed')
        checkpoint = dict(options=saved)
        resolved = resume_options(self.options(), checkpoint)
        self.assertIsNone(getattr(resolved, 'val_seed', None))
        self.assertEqual(resolved.seed, 7)
        cli = self.options()
        cli.val_seed = 19
        self.assertEqual(resume_options(cli, checkpoint).val_seed, 19)

    def options(self):
        return parse_options(args=['--device', 'cpu', '--epochs', '200', '--decay_epochs', '50',
                                   '--no_sb_entropy', '--tau', '.005'])

    def test_original_schedule_and_restart_boundaries(self):
        opt = self.options()
        self.assertEqual(final_epoch(opt), 250)
        self.assertAlmostEqual(learning_rate(opt, 250), opt.lr / 51)
        opt.lr_restart = dict(start_epoch=251, constant_epochs=100, decay_epochs=50)
        self.assertEqual(final_epoch(opt), 400)
        for epoch in (251, 300, 350):
            self.assertEqual(learning_rate(opt, epoch), .0002)
        self.assertAlmostEqual(learning_rate(opt, 351), .000196)
        self.assertAlmostEqual(learning_rate(opt, 399), .000004)
        self.assertEqual(learning_rate(opt, 400), 0.)

    def test_restart_requires_completion_and_preserves_saved_settings(self):
        opt = self.options()
        checkpoint = dict(options=vars(opt).copy(), epoch=251, batch=0)
        cli = self.options()
        cli.resume = 'latest.pt'
        cli.resume_constant_epochs, cli.resume_decay_epochs = 100, 50
        cli.tau, cli.no_sb_entropy = .1, False
        resolved = resume_options(cli, checkpoint)
        self.assertEqual(resolved.tau, .005)
        self.assertTrue(resolved.no_sb_entropy)
        for key, value in checkpoint['options'].items():
            if key != 'resume':
                self.assertEqual(getattr(resolved, key), value, key)
        mid_phase = dict(options=vars(resolved).copy(), epoch=280, batch=100)
        self.assertEqual(resume_options(self.options(), mid_phase).lr_restart, resolved.lr_restart)
        for epoch, batch in ((250, 1000), (249, 0), (251, 1)):
            with self.assertRaises(ValueError):
                resume_options(cli, dict(checkpoint, epoch=epoch, batch=batch))
        with self.assertRaises(ValueError):
            resume_options(cli, None)
        cli.resume_decay_epochs = None
        with self.assertRaises(ValueError):
            resume_options(cli, checkpoint)

    def test_queued_resume_archives_appends_and_keeps_optimizer_steps(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / 'experiment'
            directory.mkdir()
            opt = self.options()
            opt.name, opt.checkpoints_dir = directory.name, tmp
            opt.print_freq, opt.save_freq, opt.val_freq = 200, 10000, 1000
            model = TinyModel(opt)
            model.optimize(None, None)  # Populate Adam state before the continuation.
            save_checkpoint(model, directory / 'latest.pt', 251, 0, 250000, 1e6)
            save_checkpoint(model, directory / 'best.pt', 240, 0, 239000, 1e6)
            (directory / 'options.json').write_text(json.dumps(vars(opt)))
            (directory / 'console.log').write_text('original console\n')
            prefix = json.dumps(dict(step=250000, epoch=250, lr=opt.lr/51)) + '\n'
            for name in ('train.jsonl', 'validation.jsonl'):
                (directory / name).write_text(prefix)
            original_checkpoint = (directory / 'latest.pt').read_bytes()
            original_best = (directory / 'best.pt').read_bytes()
            args = Namespace(experiment=directory, wait_pid=12345, after_epoch=250,
                             constant_epochs=100, decay_epochs=50, poll_seconds=.01)
            commands = []

            def launch(command, **kwargs):
                commands.append(command)
                metrics = {'AtoB': {'PSNR': 1., 'SSIM': .5}, 'BtoA': {'PSNR': 1., 'SSIM': .5}}
                with patch('train.FlowSBModel', TinyModel), \
                        patch('train.create_loader', return_value=[None]), \
                        patch('train.evaluate', return_value=metrics), \
                        contextlib.redirect_stdout(io.StringIO()):
                    train(parse_options(args=command[2:]))
                return Namespace(pid=12346, wait=lambda: 0)

            original_read = Path.read_bytes

            def read_bytes(path):
                if str(path) == '/proc/12345/cmdline':
                    return b'python\0train.py\0--name\0experiment\0'
                return original_read(path)

            with patch('queue_resume.process_token', side_effect=['original', 'original', None]), \
                    patch.object(Path, 'read_bytes', autospec=True, side_effect=read_bytes), \
                    patch('queue_resume.time.sleep') as sleep, \
                    patch('queue_resume.subprocess.Popen', side_effect=launch):
                run(args)
                sleep.assert_called_once_with(.01)
                with self.assertRaises(RuntimeError):
                    run(args)  # A second controller must not repeat the phase.
            self.assertEqual(len(commands), 1)
            archive = directory / 'phases/epoch_250'
            self.assertEqual((archive / 'latest.pt').read_bytes(), original_checkpoint)
            self.assertEqual((archive / 'best.pt').read_bytes(), original_best)
            self.assertEqual((directory / 'best.pt').read_bytes(), original_best)
            self.assertEqual((directory / 'console.log').read_text(), 'original console\n')
            for name in ('train.jsonl', 'validation.jsonl'):
                self.assertTrue((directory / name).read_text().startswith(prefix))
            rows = [json.loads(line) for line in (directory / 'train.jsonl').read_text().splitlines()][1:]
            self.assertEqual([r['epoch'] for r in rows], list(range(251, 401)))
            self.assertEqual([r['step'] for r in rows], list(range(250001, 250151)))
            self.assertTrue(all(r['lr'] == opt.lr for r in rows[:100]))
            self.assertEqual(rows[-1]['lr'], 0.)
            completed = load_checkpoint(directory / 'latest.pt')
            self.assertEqual((completed['epoch'], completed['batch']), (401, 0))
            self.assertEqual(completed['best_score'], 1e6)
            self.assertTrue(completed['options']['no_sb_entropy'])
            for state in completed['optimizers'][0]['state'].values():
                self.assertEqual(state['step'], 151)
            self.assertEqual(json.loads((directory / 'queued_resume.json').read_text())['status'], 'completed')

    def test_queue_rejects_incomplete_or_mismatched_logs(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            checkpoint = dict(options=vars(self.options()), epoch=251, batch=0, step=250000)
            for name in ('train.jsonl', 'validation.jsonl'):
                (directory / name).write_text('{"step": 249000}\n')
            with self.assertRaises(ValueError):
                validate_completion(checkpoint, directory, 250)
            with self.assertRaises(ValueError):
                validate_completion(dict(checkpoint, epoch=250), directory, 250)


if __name__ == '__main__':
    unittest.main()
