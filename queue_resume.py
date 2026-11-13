"""Wait for a training process to finish, archive its final state, then resume once."""
import argparse
from argparse import Namespace
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from options.flow_options import parse_options
from util.training_schedule import final_epoch, resume_options


def process_token(pid):
    """Linux process start time guards against PID reuse; zombies have finished."""
    try:
        fields = (Path('/proc') / str(pid) / 'stat').read_text().rsplit(')', 1)[1].split()
    except FileNotFoundError:
        return None
    return None if fields[0] == 'Z' else fields[19]


def last_record(path):
    with Path(path).open('rb') as stream:
        stream.seek(max(0, stream.seek(0, 2) - 65536))
        lines = stream.read().splitlines()
    return json.loads(lines[-1])


def validate_completion(checkpoint, directory, expected_epoch):
    saved = Namespace(**checkpoint['options'])
    if (final_epoch(saved) != expected_epoch or checkpoint['epoch'] != expected_epoch + 1
            or checkpoint['batch'] != 0):
        raise ValueError('Training stopped before the expected final checkpoint; refusing to resume.')
    for name in ('train.jsonl', 'validation.jsonl'):
        if last_record(directory / name)['step'] != checkpoint['step']:
            raise ValueError('Final checkpoint and %s disagree; refusing to append duplicate steps.' % name)


def run(args):
    directory = args.experiment.resolve()
    status_path = directory / 'queued_resume.json'
    with (directory / 'queued_resume.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if status_path.exists():
            raise RuntimeError('A continuation is already recorded; inspect queued_resume.json before requeueing.')
        run_locked(args, directory, status_path)


def run_locked(args, directory, status_path):
    state = dict(status='waiting', watcher_pid=os.getpid(), wait_pid=args.wait_pid,
                 expected_epoch=args.after_epoch, constant_epochs=args.constant_epochs,
                 decay_epochs=args.decay_epochs)

    def record(**updates):
        state.update(updates, updated_at=datetime.now(timezone.utc).isoformat())
        temporary = status_path.with_suffix('.tmp')
        temporary.write_text(json.dumps(state, indent=2) + '\n')
        temporary.replace(status_path)

    try:
        token = process_token(args.wait_pid)
        # Refuse to wait for an unrelated process.
        if token is not None:
            argv = (Path('/proc') / str(args.wait_pid) / 'cmdline').read_bytes().split(b'\0')
            if b'train.py' not in argv or directory.name.encode() not in argv:
                raise ValueError('The supplied PID does not belong to this experiment.')
        record(process_start_token=token)
        while token is not None and process_token(args.wait_pid) == token:
            time.sleep(args.poll_seconds)
        # Import torch only after the running trainer exits; load on CPU.
        from util.runtime import load_checkpoint
        checkpoint = load_checkpoint(directory / 'latest.pt')
        validate_completion(checkpoint, directory, args.after_epoch)
        saved = checkpoint['options']
        command_args = ['--resume', str(directory / 'latest.pt'),
                        '--resume_constant_epochs', str(args.constant_epochs),
                        '--resume_decay_epochs', str(args.decay_epochs)]
        for key in ('device', 'max_steps', 'print_freq', 'save_freq', 'val_freq', 'val_limit'):
            command_args += ['--' + key, str(saved[key])]
        if saved['max_steps']:
            raise ValueError('A cumulative max_steps limit would stop the continuation; review the configuration.')
        resolved = resume_options(parse_options(args=command_args), checkpoint)
        if (Path(saved['checkpoints_dir']) / saved['name']).resolve() != directory:
            raise ValueError('Checkpoint experiment path differs from the requested output directory.')
        archive = directory / 'phases' / ('epoch_%d' % args.after_epoch)
        archive.mkdir(parents=True, exist_ok=False)
        for name in ('latest.pt', 'best.pt', 'options.json', 'launch.json', 'train_command.txt', 'train.pid'):
            path = directory / name
            if path.exists():
                shutil.copy2(path, archive / name)
        manifest = dict(step=checkpoint['step'], epoch=checkpoint['epoch'],
                        log_prefix_bytes={name: (directory / name).stat().st_size
                                          for name in ('train.jsonl', 'validation.jsonl', 'console.log')},
                        previous_optimizer_lrs=[o['param_groups'][0]['lr'] for o in checkpoint['optimizers']],
                        next_phase=resolved.lr_restart)
        (archive / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
        # Use the immutable final checkpoint even after latest.pt advances.
        command_args[1] = str(archive / 'latest.pt')
        command = [sys.executable, 'train.py'] + command_args
        del checkpoint
        record(status='launching', command=command, archive=str(archive), start_step=manifest['step'],
               next_phase=resolved.lr_restart)
        with (directory / 'console.log').open('ab', buffering=0) as console:
            process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=console,
                                       stderr=subprocess.STDOUT, start_new_session=True)
        (directory / 'train.pid').write_text(str(process.pid) + '\n')
        record(status='running', resume_pid=process.pid)
        code = process.wait()
        if code:
            raise RuntimeError('Continuation exited with status %d; see console.log.' % code)
        completed = load_checkpoint(directory / 'latest.pt')
        validate_completion(completed, directory, final_epoch(resolved))
        record(status='completed', final_step=completed['step'], final_epoch=final_epoch(resolved))
    except Exception as error:
        record(status='failed', error=str(error))
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', type=Path, required=True)
    parser.add_argument('--wait_pid', type=int, required=True)
    parser.add_argument('--after_epoch', type=int, required=True)
    parser.add_argument('--constant_epochs', type=int, required=True)
    parser.add_argument('--decay_epochs', type=int, required=True)
    parser.add_argument('--poll_seconds', type=float, default=30.)
    args = parser.parse_args()
    if min(args.after_epoch, args.constant_epochs, args.decay_epochs, args.poll_seconds) <= 0:
        parser.error('Epoch counts and poll interval must be positive.')
    run(args)
