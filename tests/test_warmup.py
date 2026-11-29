"""Regression checks for stage budgets, validation windows and safe experiment selection."""
import contextlib
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from options.flow_options import parse_options
from warmup import compute_warmup_statistics, parse_args, read_validation, run


def validation(step, a, b):
    return dict(step=step, val_seed=0, metrics={'AtoB': {'PSNR': a, 'SSIM': .5},
                                    'BtoA': {'PSNR': b, 'SSIM': .25}})


class WarmupTests(unittest.TestCase):
    def test_window_uses_distinct_steps_and_population_std_over_time(self):
        rows = [validation(1, 100, 100), validation(2, 12, 9), validation(2, 14, 11),
                validation(3, 18, 19), validation(4, 500, 500)]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'validation.jsonl'
            path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
            stats = compute_warmup_statistics(read_validation(path, 3, 2), .5)
            self.assertEqual(stats, dict(validation_steps=[2, 3], num_validations=2,
                                         mean_AtoB=26., mean_BtoA=20., mean_joint=23.,
                                         std_joint=3., worst_direction=20., direction_gap=6.,
                                         rank_score=21.5))
            short = compute_warmup_statistics(read_validation(path, 1, 10), 1.)
            self.assertEqual((short['num_validations'], short['std_joint']), (1, 0.))
            with self.assertRaisesRegex(ValueError, 'Missing validation'):
                read_validation(path, 5, 10)
            path.write_text('')
            with self.assertRaisesRegex(ValueError, 'No validation'):
                read_validation(path, 1, 10)

    def test_cli_rejects_unsafe_names_budgets_and_managed_overrides(self):
        for extra in (['--base_name', '../old'], ['--seeds', '0', '0'],
                      ['--stage_steps', '3', '3'], ['--stage_keep', '2', '3'],
                      ['--stage_keep', '2'], ['--validation_window', '0'],
                      ['--std_weight', 'nan'], ['--val_seed', '-1'], ['--', '--val_seed=1'],
                      ['--', '--res=old.pt'], ['--', '--seed=0']):
            with self.subTest(extra=extra), contextlib.redirect_stderr(io.StringIO()), \
                    self.assertRaises(SystemExit):
                parse_args(['--base_name', 'trial'] + extra)

    def test_serial_selection_resumes_only_survivors_and_reports_failures(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = parse_args(['--base_name', 'trial', '--seeds', '5', '4', '3', '2', '1', '0',
                               '--stage_steps', '3', '8', '--stage_keep', '3', '2',
                               '--min_worst_direction', '10', '--max_direction_gap', '8',
                               '--', '--checkpoints_dir=' + tmp, '--device', 'cpu',
                               '--epochs', '4', '--decay_epochs', '2', '--no_flip'])
            launches = []

            def launch(command, check):
                self.assertTrue(check)
                self.assertEqual(Path(command[1]).name, 'train.py')
                options = parse_options(args=command[2:])
                seed, target = options.seed, options.max_steps
                self.assertEqual(options.val_seed, 0)
                launches.append((seed, target))
                self.assertEqual((options.epochs, options.decay_epochs, options.no_flip), (4, 2, True))
                directory = root / options.name
                latest = directory / 'latest.pt'
                self.assertEqual(options.resume, None if target == 3 else str(latest))
                if seed == 5:
                    raise subprocess.CalledProcessError(7, command)
                latest.touch()
                # Seed 4 fails the gap gate, seed 3 the floor. The others tie.
                a, b = {4: (40, 10), 3: (1, 0)}.get(seed, (10, 15))
                with (directory / 'validation.jsonl').open('a') as stream:
                    stream.write(json.dumps(validation(target or 12, a, b)) + '\n')

            with patch('warmup.subprocess.run', side_effect=launch), \
                    contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(run(args), 1)
                with self.assertRaises(FileExistsError):
                    run(args)
            self.assertEqual(launches, [(s, 3) for s in (5, 4, 3, 2, 1, 0)] +
                             [(s, 8) for s in (0, 1, 2)] + [(0, 0), (1, 0)])
            result = json.loads((root / 'trial_warmup/warmup_results.json').read_text())
            self.assertEqual(result['status'], 'completed_with_failures')
            first, second, final = [stage['runs'] for stage in result['stages']]
            self.assertEqual(first['trial_seed5']['status'], 'failed')
            self.assertEqual(first['trial_seed5']['returncode'], 7)
            self.assertIn('max_direction_gap', first['trial_seed4']['reason'])
            self.assertIn('min_worst_direction', first['trial_seed3']['reason'])
            self.assertFalse(second['trial_seed2']['selected'])
            self.assertEqual(final['trial_seed0']['end_step'], 12)

    def test_missing_checkpoint_and_unreached_step_cannot_advance(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = parse_args(['--base_name', 'trial', '--seeds', '0', '1', '--stage_steps', '4',
                               '--stage_keep', '1', '--', '--checkpoints_dir', tmp])

            def launch(command, check):
                opt = parse_options(args=command[2:])
                directory = root / opt.name
                if opt.seed == 1:
                    (directory / 'latest.pt').touch()
                (directory / 'validation.jsonl').write_text(json.dumps(validation(3, 1, 1)))

            with patch('warmup.subprocess.run', side_effect=launch) as child, \
                    contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(run(args), 1)
            result = json.loads((root / 'trial_warmup/warmup_results.json').read_text())
            self.assertEqual(result['status'], 'no_survivors')
            self.assertEqual(child.call_count, 2)
            runs = result['stages'][0]['runs']
            self.assertIn('latest.pt', runs['trial_seed0']['reason'])
            self.assertIn('last step 3', runs['trial_seed1']['reason'])

    def test_existing_candidate_blocks_all_launches(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'trial_seed1').mkdir()
            args = parse_args(['--base_name', 'trial', '--', '--checkpoints_dir', tmp])
            with patch('warmup.subprocess.run') as launch, self.assertRaises(FileExistsError):
                run(args)
            launch.assert_not_called()
            self.assertEqual(list(root.iterdir()), [root / 'trial_seed1'])

    def test_mismatched_validation_seed_cannot_be_scored(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = parse_args(['--base_name', 'trial', '--seeds', '2', '--stage_steps', '3',
                               '--stage_keep', '1', '--val_seed', '19', '--', '--checkpoints_dir', tmp])

            def train(args, directory, seed, target, resume):
                (directory / 'validation.jsonl').write_text(json.dumps(validation(3, 1, 1)) + '\n')

            with patch('warmup.train_candidate', side_effect=train), \
                    contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(run(args), 1)
            result = json.loads((Path(tmp) / 'trial_warmup/warmup_results.json').read_text())
            self.assertIn('shared val_seed=19', result['stages'][0]['runs']['trial_seed2']['reason'])

    def test_interrupt_preserves_previous_scores_and_active_candidate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = parse_args(['--base_name', 'trial', '--seeds', '0', '1', '--stage_steps', '3',
                               '--stage_keep', '1', '--', '--checkpoints_dir', tmp])

            def train(args, directory, seed, target, resume):
                if seed == 1:
                    raise KeyboardInterrupt
                (directory / 'validation.jsonl').write_text(json.dumps(validation(3, 1, 1)) + '\n')

            with patch('warmup.train_candidate', side_effect=train), \
                    contextlib.redirect_stdout(io.StringIO()), self.assertRaises(KeyboardInterrupt):
                run(args)
            result = json.loads((root / 'trial_warmup/warmup_results.json').read_text())
            self.assertEqual(result['status'], 'interrupted')
            runs = result['stages'][0]['runs']
            self.assertEqual(runs['trial_seed0']['num_validations'], 1)
            self.assertEqual(runs['trial_seed1']['status'], 'interrupted')


if __name__ == '__main__':
    unittest.main()
