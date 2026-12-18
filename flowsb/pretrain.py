"""Independent real-only DT/DC runs with patient-held-out calibration."""
import time
from argparse import Namespace
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from util.runtime import append_json
from .config import parse
from .data import NEGATIVE_KINDS, Catalog, Streams, loader, seed_for
from .distributed import Update, amp, environment, launch, restore_rng, rng_state, seed_all
from .scorers import Modality, SameSource, pair_logits, rich_log, source_bce
from .storage import directory, load, progress, save, strip_module, write_json


def scorer(cfg):
    return (Modality if cfg.scorer == 'dt' else SameSource)(cfg.width, cfg.depth)


def pretrained(path, name, catalog_digest):
    if not path:
        raise ValueError(f'Active {name} losses require --{name}_pretrain_checkpoint')
    ck = load(path, name)
    if catalog_digest is not None and ck['manifest'] != catalog_digest:
        raise ValueError('Scorer diagnostics require the original pretraining partition')
    net = scorer(Namespace(**ck['options']))
    net.load_state_dict(strip_module(ck['model']))
    return net.eval().requires_grad_(False), dict(holdout=ck['holdout'], epoch=ck['epoch'],
                                                 options=ck['options'], commit=ck['commit'])


def describe(scores):
    return {k: dict(mean=float(np.mean(v)), std=float(np.std(v)), n=len(v),
                    accuracy=float(np.mean((np.array(v) >= 0) == (k in ('B', 'positive')))))
            for k, v in scores.items()}


@torch.no_grad()
def evaluate(net, pools, cfg, world, phase='holdout'):
    state = rng_state(world.device)
    net.eval()
    data = Streams(pools, cfg, 0, pairs=cfg.scorer == 'dc', evaluation=True)
    scores = defaultdict(list)
    stream = loader(data, world, training=False)
    for batch in progress(stream, world, f'{cfg.scorer.upper()} {phase}'):
        for d in 'AB':
            if d not in batch:
                continue
            x = batch[d].to(world.device)
            if cfg.scorer == 'dt':
                scores[d].append(net(x).item())
            else:
                seed_all(seed_for(cfg.seed, d, batch[d+'_id'][0]))
                p, n = pair_logits(net, x, batch[d+'_neg'].to(world.device))
                scores['positive'].append(p.item())
                scores[batch[d+'_kind'][0]].append(n.item())
    total = defaultdict(list)
    for shard in world.gather(dict(scores)):
        for key, values in shard.items():
            total[key].extend(values)
    positive = 'B' if cfg.scorer == 'dt' else 'positive'
    pos = torch.tensor(total[positive])
    neg = torch.tensor([v for k in total if k != positive for v in total[k]])
    coefficient = .5 if cfg.scorer == 'dt' else 1.
    metrics = dict(loss=float(coefficient*(F.softplus(-pos).mean()+F.softplus(neg).mean())),
                   accuracy=float(.5*((pos >= 0).float().mean()+(neg < 0).float().mean())),
                   scores=describe(total))
    if cfg.scorer == 'dt':
        metrics['gap'] = float(pos.mean()-neg.mean())
    net.train()
    restore_rng(state, world.device)
    return metrics, total


def run(cfg, world, ck):
    catalog = Catalog(cfg.dataroot, train_only=True)
    world.agree(catalog.digest)
    pools, held = [catalog.pools(k, cfg.holdout, cfg.split_seed) for k in ('fit', 'holdout')]
    # Share only the train split. Each scorer gets the RNG, optimizer and checkpoint
    # it would have had when invoked separately.
    for name in (('dt', 'dc') if cfg.scorer == 'both' else (cfg.scorer,)):
        seed_all(cfg.seed + world.rank)
        task = Namespace(**dict(vars(cfg), scorer=name, pretrain_policy='rich_log' if name == 'dt' else 'R2'))
        fit(task, world, ck, catalog.digest, pools, held)
        world.barrier()


def fit(cfg, world, ck, manifest, pools, held):
    out = directory(Path(cfg.checkpoints_dir) / cfg.name / cfg.scorer, world, ck is not None)
    machines = world.gather(environment(world, cfg.amp_mode))
    if not world.rank:
        counts = {k: {d: [len(rows), len({s.subject for s in rows})] for d, rows in group.items()}
                  for k, group in [('fit', pools), ('holdout', held)]}
        write_json(out/'config.json', dict(options=vars(cfg), machines=machines,
                                          manifest=manifest, slices_patients=counts))
    net = scorer(cfg).to(world.device)
    update = Update(net.parameters(), cfg, world)
    if ck:
        if ck['manifest'] != manifest:
            raise ValueError('Pretraining partition changed')
        net.load_state_dict(strip_module(ck['model']))
        update.load_state_dict(ck['update'])
        world.agree(update.state_dict())
        if len(ck['rng']) == world.size:
            restore_rng(ck['rng'][world.rank], world.device)
    world.sync(net)
    for epoch in range(ck['epoch']+1 if ck else 1, cfg.epochs+1):
        start = time.perf_counter()
        dataset = Streams(pools, cfg, epoch, pairs=cfg.scorer == 'dc',
                          adjacent=not cfg.no_adjacent, adjacent_rate=.75)
        totals = torch.zeros(3, device=world.device)
        by_kind = torch.zeros(len(NEGATIVE_KINDS), 2, device=world.device)
        for batch in progress(loader(dataset, world), world, f'{cfg.scorer.upper()} {epoch}/{cfg.epochs}'):
            a, b = [batch[d].to(world.device, non_blocking=True) for d in 'AB']
            update.clear()
            with amp(cfg.amp_mode):
                if cfg.scorer == 'dt':
                    neg, pos = net(rich_log(torch.cat([a, b]))).chunk(2)
                else:
                    negatives = torch.cat([batch[d+'_neg'] for d in 'AB']).to(world.device, non_blocking=True)
                    pos, neg = pair_logits(net, torch.cat([a, b]), negatives, r2=True)
            loss = source_bce(pos, neg) * (.5 if cfg.scorer == 'dt' else 1.)
            update.backward(loss.mean())
            if update.step():
                totals[0] += loss.detach().sum()
                totals[1] += .5*((pos >= 0).sum()+(neg < 0).sum())
                totals[2] += len(pos)
                if cfg.scorer == 'dc':
                    kinds = batch['A_kind'] + batch['B_kind']
                    mask = torch.tensor([[v == k for v in kinds] for k in NEGATIVE_KINDS],
                                        device=world.device)
                    by_kind[:, 0] += mask.sum(1)
                    by_kind[:, 1] += (mask & (neg < 0)).sum(1)
        loss, correct, count = world.sum(totals).tolist()
        if not count:
            raise FloatingPointError('All pretraining updates failed')
        metrics, scores = evaluate(net, held, cfg, world)
        states = world.gather(rng_state(world.device))
        record = dict(epoch=epoch, pretrain_policy=cfg.pretrain_policy,
                      train_loss=loss/count, train_accuracy=correct/count,
                      holdout=metrics, seconds=time.perf_counter()-start, updates=update.steps,
                      skips=update.skips, global_batch=cfg.batch_size*world.size)
        if cfg.scorer == 'dc':
            record['train_negatives'] = {
                k: dict(n=int(n), accuracy=correct/n) for k, (n, correct)
                in zip(NEGATIVE_KINDS, world.sum(by_kind).tolist()) if n}
        if not world.rank:
            append_json(out/'train.jsonl', record)
            write_json(out/'holdout_scores.json', scores)
            save(out/'latest.pt', dict(kind=cfg.scorer, model=net.state_dict(), options=vars(cfg),
                                        manifest=manifest, epoch=epoch, update=update.state_dict(),
                                        holdout=metrics, rng=states))
        world.barrier()
    metrics, scores = evaluate(net, pools, cfg, world, 'fit scores')
    if not world.rank:
        write_json(out/'fit_scores.json', dict(metrics=metrics, scores=scores))


if __name__ == '__main__':
    cfg = parse('pretrain')
    ck = load(cfg.resume, cfg.scorer) if cfg.resume else None
    if ck:
        cfg = Namespace(**dict(ck['options'], resume=cfg.resume, epochs=cfg.epochs, device=cfg.device,
                               dataroot=cfg.dataroot, num_workers=cfg.num_workers))
    with launch(cfg) as world:
        run(cfg, world, ck)
