"""Reproducibility, full training checkpoints and JSON logging."""
import json
import random
from pathlib import Path
import numpy as np
import torch


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def rng_state():
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])


def restore_rng(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'].cpu())
    if state['cuda']:
        torch.cuda.set_rng_state_all([s.cpu() for s in state['cuda']])


def save_checkpoint(model, path, epoch, batch, step, best_score):
    payload = dict(format_version=2, model=model.state_dict(), optimizers=[o.state_dict() for o in model.optimizers],
                   options=vars(model.opt), epoch=epoch, batch=batch, step=step,
                   best_score=best_score, metric_prediction_range=[-1, 1], rng=rng_state())
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    torch.save(payload, temporary)
    temporary.replace(path)


def load_checkpoint(path):
    payload = torch.load(path, map_location='cpu')
    if payload.get('format_version') != 2:
        raise ValueError('FlowSB V2 requires a format_version=2 checkpoint; V1 resume and migration are unsupported.')
    return payload


def append_json(path, record):
    with Path(path).open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')
