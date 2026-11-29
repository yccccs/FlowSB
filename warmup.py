"""Screen seeds serially on validation trajectories to reduce training cost.

This warmup is a compute-budget filter, distinct from learning-rate warmup. FlowSB
can plateau for a long time and its directions can diverge late. Short-run scores
help discard weak or unstable trajectories; an early peak cannot identify the
eventual winner. Only validation data participates in selection. All phases use
train.py's full model, optimizer, cursor and RNG checkpoint and original LR plan.
All validation points use a shared val_seed (default 0) across training seeds,
including stage endpoints and the final full-training phase.

Example (use a new base_name for each schedule):
  python warmup.py --base_name flowsb_screen --seeds 0 1 2 3 4 5 \
      --stage_steps 30000 80000 --stage_keep 3 2 --validation_window 10 \
      --std_weight 1 -- --device cpu --dataroot ./dataset/IXI_png_cut \
      --epochs 200 --decay_epochs 200 --lr 0.0002 --val_freq 1000

Each stage ranks the last N distinct validation steps through its target (or
all available). Ties go to the smaller seed. Failed runs and runs outside an
optional direction threshold cannot fill a top-K slot. Other eligible runs
continue; any training/scoring failure gives the scheduler a nonzero exit.
Results are updated after each candidate in
<checkpoints_dir>/<base_name>_warmup/warmup_results.json.
"""
import argparse
from collections import deque
import json
import math
from pathlib import Path
from statistics import mean, pstdev
import subprocess
import sys

from options.flow_options import parse_options


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False,
                                     epilog='Place train.py arguments after a literal --.')
    parser.add_argument('--base_name', required=True, help='New prefix for run and summary directories')
    parser.add_argument('--seeds', type=int, nargs='+', default=list(range(6)))
    parser.add_argument('--val_seed', type=int, default=0,
                        help='Shared validation seed for every candidate and stage')
    parser.add_argument('--stage_steps', type=int, nargs='+', default=[30000, 80000],
                        help='Strictly increasing absolute global step targets')
    parser.add_argument('--stage_keep', type=int, nargs='+', default=[3, 2],
                        help='Maximum survivors at each target')
    parser.add_argument('--validation_window', type=int, default=10,
                        help='Most recent distinct validation steps through the stage target')
    parser.add_argument('--std_weight', type=float, default=1.)
    parser.add_argument('--min_worst_direction', type=float, help='Minimum weaker-direction window mean')
    parser.add_argument('--max_direction_gap', type=float, help='Maximum gap between direction means')
    split = argv.index('--') if '--' in argv else len(argv)
    args = parser.parse_args(argv[:split])
    args.train_args = argv[split + 1:]
    if not args.base_name or Path(args.base_name).name != args.base_name or args.base_name == '..':
        parser.error('--base_name must be a single directory name')
    if len(set(args.seeds)) != len(args.seeds) or any(s < 0 or s >= 2**32 for s in args.seeds):
        parser.error('--seeds must be unique integers in the NumPy seed range [0, 2**32)')
    if not 0 <= args.val_seed < 2**32:
        parser.error('--val_seed must be in [0, 2**32)')
    if len(args.stage_steps) != len(args.stage_keep):
        parser.error('Supply one --stage_keep count per --stage_steps target')
    prev_step, prev_keep = 0, len(args.seeds)
    for step, keep in zip(args.stage_steps, args.stage_keep):
        if step <= prev_step or not 1 <= keep <= prev_keep:
            parser.error('Step targets must increase from zero; keep counts must be positive and cannot increase')
        prev_step, prev_keep = step, keep
    if args.validation_window < 1 or args.std_weight < 0:
        parser.error('Use a positive window and nonnegative std_weight')
    if args.max_direction_gap is not None and args.max_direction_gap < 0:
        parser.error('--max_direction_gap must be nonnegative')
    for value in (args.std_weight, args.min_worst_direction, args.max_direction_gap):
        if value is not None and not math.isfinite(value):
            parser.error('Weights and thresholds must be finite')

    # The native parser also accepts abbreviations and --option=value.
    managed = ('--name', '--seed', '--val_seed', '--max_steps', '--resume', '--resume_constant_epochs',
               '--resume_decay_epochs')
    for token in args.train_args:
        flag = token.partition('=')[0]
        if flag.startswith('--') and any(option.startswith(flag) for option in managed):
            parser.error('warmup controls %s; remove it from the forwarded training arguments' % flag)
    opt = parse_options(args=args.train_args)
    args.checkpoints_dir = str(Path(opt.checkpoints_dir).resolve())
    return args


def read_validation(path, target, window):
    """Use one observation per global step, including when resume revalidates an epoch boundary."""
    recent = deque(maxlen=window)
    with path.open(encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            step = row['step']
            if target and step > target:
                break
            if recent and step < recent[-1]['step']:
                raise ValueError('Out-of-order validation at step %d' % step)
            if recent and step == recent[-1]['step']:
                recent.pop()
            recent.append(row)
    if not recent:
        raise ValueError('No validation observations in %s' % path)
    if target and recent[-1]['step'] != target:
        raise ValueError('Missing validation at stage target %d in %s (last step %d)' %
                         (target, path, recent[-1]['step']))
    return recent


def compute_warmup_statistics(rows, std_weight):
    def scores(direction):
        values = []
        for row in rows:
            metrics = row['metrics'][direction]
            value = metrics['PSNR'] + 20 * metrics['SSIM']
            if not math.isfinite(value):
                raise ValueError('Nonfinite %s score at step %d' % (direction, row['step']))
            values.append(value)
        return values

    a, b = scores('AtoB'), scores('BtoA')
    joint = [(x + y) / 2 for x, y in zip(a, b)]
    mean_a, mean_b = mean(a), mean(b)
    mean_joint, std_joint = mean(joint), pstdev(joint)
    rank_score = mean_joint - std_weight * std_joint
    if not math.isfinite(rank_score):
        raise ValueError('Nonfinite rank_score with std_weight=%g' % std_weight)
    return dict(num_validations=len(rows), validation_steps=[r['step'] for r in rows],
                mean_AtoB=mean_a, mean_BtoA=mean_b, mean_joint=mean_joint, std_joint=std_joint,
                worst_direction=min(mean_a, mean_b), direction_gap=abs(mean_a - mean_b),
                rank_score=rank_score)


def select_runs(runs, keep, args):
    scored = sorted((name for name, row in runs.items() if row['status'] == 'scored'),
                    key=lambda name: (-runs[name]['rank_score'], runs[name]['seed']))
    eligible, filtered = [], []
    for name in scored:
        row = runs[name]
        reasons = []
        if args.min_worst_direction is not None and row['worst_direction'] < args.min_worst_direction:
            reasons.append('below min_worst_direction')
        if args.max_direction_gap is not None and row['direction_gap'] > args.max_direction_gap:
            reasons.append('above max_direction_gap')
        if reasons:
            row.update(selected=False, reason=', '.join(reasons))
            filtered.append(name)
        else:
            eligible.append(name)
            rank = len(eligible)
            row.update(rank=rank, selected=rank <= keep,
                       reason='within top K' if rank <= keep else 'outside top K')

    failed = [name for name, row in runs.items() if row['status'] == 'failed']
    print_ranking(runs, eligible + filtered + failed)
    return eligible[:keep]


def print_ranking(runs, order):
    columns = ('mean_AtoB', 'mean_BtoA', 'mean_joint', 'std_joint', 'worst_direction', 'direction_gap', 'rank_score')
    labels = ('mean_A', 'mean_B', 'mean_joint', 'std_joint', 'worst', 'gap', 'rank_score')
    name_width = max(len('Run'), max(map(len, runs)))
    header = ' '.join(f'{label:>10}' for label in labels)
    print(f"{'Run':<{name_width}}  {'N':>3} {header}  selected / reason")
    for name in order:
        row = runs[name]
        cells = [f'{row[key]:10.3f}' if key in row else '-'.rjust(10) for key in columns]
        print(f"{name:<{name_width}}  {row.get('num_validations', 0):>3} " + ' '.join(cells)
              + f"  {row['selected']} / {row['reason']}", flush=True)


def save_summary(path, summary):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def train_candidate(args, directory, seed, target, resume):
    latest = directory / 'latest.pt'
    command = [sys.executable, str(Path(__file__).resolve().with_name('train.py')), *args.train_args,
               '--name', directory.name, '--seed', str(seed), '--val_seed', str(args.val_seed),
               '--max_steps', str(target)]
    if resume:
        command.extend(['--resume', str(latest)])
    print(f"Training {directory.name}, max_steps={target}, resume={resume}", flush=True)
    subprocess.run(command, check=True)
    # train.py atomically saves latest.pt after validating at the absolute cap
    # or completing the epochs. Keep the scheduler free of model/optimizer tensors.
    if not latest.is_file():
        raise FileNotFoundError(f'Training exited without {latest}')


def run_stage(args, summary, path, candidates, start, target, keep):
    runs = {name: dict(seed=seed, status='pending') for name, seed in candidates.items()}
    stage = dict(start_step=start, target_step=target, keep=keep, runs=runs)
    summary['stages'].append(stage)
    print(f"Stage {len(summary['stages'])}, global target {target or 'full schedule'}", flush=True)
    for name, row in runs.items():
        row['status'] = 'running'
        save_summary(path, summary)
        directory = Path(args.checkpoints_dir) / name
        try:
            train_candidate(args, directory, row['seed'], target, resume=start > 0)
            window = read_validation(directory / 'validation.jsonl', target, args.validation_window)
            if any(row.get('val_seed') != args.val_seed for row in window):
                raise ValueError('Validation window does not use the shared val_seed=%d' % args.val_seed)
            row['end_step'] = window[-1]['step']
            if target:
                row.update(compute_warmup_statistics(window, args.std_weight), status='scored')
            else:
                row['status'] = 'completed'
        except Exception as error:
            # A failed child, missing checkpoint or malformed log affects this candidate.
            reason = str(error)
            if isinstance(error, subprocess.CalledProcessError):
                row['returncode'] = error.returncode
                reason = f'train.py exited with status {error.returncode}'
            row.update(status='failed', selected=False, reason=reason)
            print(f'FAILED {name}: {reason}', file=sys.stderr, flush=True)
        except KeyboardInterrupt:
            row['status'] = 'interrupted'
            save_summary(path, summary)
            raise
        save_summary(path, summary)
    winners = select_runs(runs, keep, args) if target else []
    save_summary(path, summary)
    return {name: candidates[name] for name in winners}


def run(args):
    root = Path(args.checkpoints_dir)
    candidates = {f'{args.base_name}_seed{seed}': seed for seed in args.seeds}
    directory = root / (args.base_name + '_warmup')
    paths = [directory] + [root / name for name in candidates]
    for path in paths:
        if path.exists() or path.is_symlink():
            raise FileExistsError(f'{path} already exists. Choose a new --base_name or --checkpoints_dir.')
    for path in paths:
        path.mkdir(parents=True, exist_ok=False)

    path = directory / 'warmup_results.json'
    summary = dict(config=vars(args), status='running', stages=[])
    print('Warmup results:', path, flush=True)
    save_summary(path, summary)
    start = 0
    try:
        for target, keep in zip(args.stage_steps, args.stage_keep):
            candidates = run_stage(args, summary, path, candidates, start, target, keep)
            if not candidates:
                summary['status'] = 'no_survivors'
                print(f'No eligible candidates at step {target}; see {path}', file=sys.stderr)
                return 1
            start = target
        run_stage(args, summary, path, candidates, start, target=0, keep=None)
        failed = any(row['status'] == 'failed' for stage in summary['stages'] for row in stage['runs'].values())
        summary['status'] = 'completed_with_failures' if failed else 'completed'
        return int(failed)
    except KeyboardInterrupt:
        summary['status'] = 'interrupted'
        raise
    finally:
        save_summary(path, summary)


if __name__ == '__main__':
    try:
        sys.exit(run(parse_args(sys.argv[1:])))
    except OSError as error:
        sys.exit(str(error))
