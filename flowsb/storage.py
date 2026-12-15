"""Local trusted experiment artifacts; one writer per job."""
import inspect
import json
import subprocess
from pathlib import Path

import torch


def commit():
    result = subprocess.run(['git', 'rev-parse', 'HEAD'], text=True, capture_output=True)
    return result.stdout.strip() or 'unversioned'


def save(path, payload):
    tmp = path.with_suffix('.tmp')
    torch.save(dict(payload, format_version=3, commit=commit()), tmp)
    tmp.replace(path)


def load(path, kind):
    # Full checkpoints contain Python/NumPy RNG state. Only open trusted files.
    kw = {'weights_only': False} if 'weights_only' in inspect.signature(torch.load).parameters else {}
    payload = torch.load(path, map_location='cpu', **kw)
    if payload.get('format_version') != 3 or payload.get('kind') != kind:
        raise ValueError(f'Expected FlowSB V3 {kind} checkpoint')
    return payload


def strip_module(state):
    return {k[7:] if k.startswith('module.') else k: v for k, v in state.items()}


def write_json(path, record):
    Path(path).write_text(json.dumps(record, indent=2, allow_nan=False), encoding='utf-8')


def directory(path, world, resume):
    if world.rank == 0:
        path.mkdir(parents=True, exist_ok=True)
        if not resume and (path / 'train.jsonl').exists():
            raise FileExistsError(f'Choose a fresh experiment name or resume {path}')
    world.barrier()
    return path
