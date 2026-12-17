"""Train FlowSB V3 with a resumable, successful-update based LR schedule."""
import math
import sys
import time
from argparse import Namespace
from itertools import islice
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from util.runtime import append_json
from .config import parse
from .data import Streams, loader, png_pools
from .distributed import World, environment, launch, restore_rng, rng_state, seed_all
from .evaluation import evaluate, serial
from .model import FlowSB
from .objectives import source_loss
from .storage import commit, directory, load, progress, save, strip_module, write_json


def snapshot(model, manifest, epoch, cursor, step, best, schedule):
    world = model.world
    states = world.gather(rng_state(world.device))
    if world.rank:
        return
    return dict(kind='flowsb', model=model.nets.state_dict(), options=vars(model.cfg),
                updates={k: u.state_dict() for k,u in model.updates.items()}, schedule=schedule,
                epoch=epoch, cursor=cursor, step=step, best=best, rng=states, manifest=manifest,
                queue=model.queue.state_dict() if model.queue else None, margin=model.margin,
                pretraining=model.pretraining, metric_prediction_range=[-1, 1])


def restore(model, ck, manifest):
    w = model.world
    if manifest != ck['manifest']:
        if not manifest.startswith('png:') or ck['manifest'].startswith('png:'):
            raise ValueError('Cannot resume with a different training file list')
        if not w.rank:
            print('Legacy checkpoint: CSV digest cannot verify PNG file order. Check the training split.',
                  file=sys.stderr, flush=True)
    model.nets.load_state_dict(strip_module(ck['model']))
    for key, update in model.updates.items():
        update.load_state_dict(ck['updates'][key])
    if model.queue and not model.cfg.reset_queue:
        model.queue.load_state_dict(ck['queue'])
    model.margin = ck['margin']
    w.sync(model.nets)
    w.agree((model.nets.state_dict(), {k: v.state_dict() for k,v in model.updates.items()},
             model.queue.state_dict() if model.queue else None, model.margin,
             [p.requires_grad for p in model.nets.parameters()], ck['schedule'], ck['step']))
    if len(ck['rng']) == w.size:
        restore_rng(ck['rng'][w.rank], w.device)
    return ck['epoch'], ck['cursor'], ck['step'], ck['best'], ck['schedule']


def step_lr(model, schedule):
    for name, update in model.updates.items():
        constant, decay = schedule[name]
        factor = 1 - max(0, update.steps - constant + 1) / (decay + 1)
        for group in update.optimizer.param_groups:
            group['lr'] = model.cfg.lr * max(0., factor)


def summary(shards, batch):
    row = {}
    for key in set().union(*shards):
        values = [s[key] for s in shards if key in s]
        if not all(math.isfinite(v) for v in values):
            row[key] = None
            row.setdefault('nonfinite', []).append(key)
        else:
            row[key] = sum(values) / len(values)
    row['peak_mib_per_rank'] = [s['peak_mib'] for s in shards]
    row['global_batch'] = batch * len(shards)
    row['per_gpu_batch'] = batch
    row['images_s'] = 2*row['global_batch']/max(s['elapsed'] for s in shards)
    return row


@torch.no_grad()
def probe_dc(model, pools):
    """Rank-zero fixed training probe. No paired references, queues or update calls."""
    cfg = model.cfg
    if 'dc' not in model.nets or not cfg.dc_probe_samples:
        return {}
    local = World(model.world.device)
    state = rng_state(local.device)
    try:
        seed_all(cfg.seed)
        dataset = Streams(pools,cfg,0,auxiliary=True,pairs=True)
        count = min(len(dataset), cfg.dc_probe_samples)
        batch = next(iter(DataLoader(dataset,batch_size=count)))
        k = (cfg.num_timesteps-2)//2
        groups = model.prepare(batch,k,1.)
        stats = {'k': k, 'samples_per_domain': count}
        source_loss(model.nets['dc'],groups,batch,cfg,1.,local,stats)
        return {key: float(v) for key,v in stats.items()}
    finally:
        restore_rng(state,local.device)


def train(cfg, world, ck=None):
    out = directory(Path(cfg.checkpoints_dir)/cfg.name, world, ck is not None)
    machines = world.gather(environment(world, cfg.amp_mode))
    pools, manifest = png_pools(cfg.dataroot, 'train')
    world.agree(manifest)
    # Scorer checkpoints may have been calibrated on another indexed train subset.
    model = FlowSB(cfg, world, None, ck['pretraining'] if ck else None)
    length = min(map(len, pools.values())) // (world.size*cfg.batch_size)
    epoch0, cursor, step, best = 1, 0, 0, -math.inf
    schedule = {k: (max(0, cfg.epochs-(cfg.dc_freeze_epochs if k=='dc' else 0))*length,
                    cfg.decay_epochs*length) for k in model.updates}
    if ck:
        epoch0, cursor, step, best, schedule = restore(model, ck, manifest)
        if len(ck['rng']) != world.size:
            # Restart the current epoch under new shards, keeping the old LR budget.
            cursor = 0
        ck.clear()
    if not world.rank:
        write_json(out/f'config_{step}.json', dict(options=vars(cfg), machines=machines,
                   manifest=manifest, schedule=schedule, commit=commit(), margin=model.margin,
                   pretraining=model.pretraining, batches_per_epoch=length))
    if cfg.max_steps and step >= cfg.max_steps:
        return
    if world.device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(world.device)
    for epoch in range(epoch0, cfg.epochs+cfg.decay_epochs+1):
        dataset = Streams(pools, cfg, epoch, auxiliary=bool(cfg.lambda_SB or
                          (model.adapt(epoch) and cfg.dc_generated_ratio)), pairs=model.adapt(epoch),
                          flip=not cfg.no_flip)
        stream = loader(dataset, world, cursor)
        total = min(length, cursor + cfg.max_steps-step) if cfg.max_steps else length
        batches = progress(islice(stream, total-cursor), world, f'Train {epoch}/{cfg.epochs+cfg.decay_epochs}',
                           initial=cursor, total=total)
        tic = time.perf_counter()
        for i, batch in enumerate(batches, start=cursor+1):
            step += 1
            data_s = time.perf_counter()-tic
            step_lr(model, schedule)
            log = model.optimize(batch, epoch, step)
            peak = torch.cuda.max_memory_allocated(world.device)/2**20 if world.device.type=='cuda' else 0
            log.update(data_s=data_s, elapsed=time.perf_counter()-tic, peak_mib=peak,
                       lr=model.updates['G'].optimizer.param_groups[0]['lr'])
            stats = summary(world.gather(log), cfg.batch_size)
            if not world.rank:
                append_json(out/'train.jsonl', dict(step=step, epoch=epoch, cursor=i, **stats))
            end = i == length
            stop = cfg.max_steps and step >= cfg.max_steps
            validate = cfg.val_freq and (end or stop or step % cfg.val_freq == 0)
            improved = False
            if validate:
                world.barrier()
                score = None
                if not world.rank:
                    started = time.perf_counter()
                    results = evaluate({'AtoB':model.nets['G_AB'], 'BtoA':model.nets['G_BA']},
                                       cfg, cfg.dataroot, 'val', World(world.device),
                                       out/'validation'/f'step_{step}', f'{cfg.name}@step_{step}',
                                       cfg.eval_seeds, cfg.batch_size, cfg.num_workers, cfg.val_limit,
                                       0 if cfg.no_save_states else cfg.val_samples)
                    values = [r[str(cfg.eval_seeds[0])]['slice_mean'] for r in results.values()]
                    score = sum(v['PSNR']+20*v['SSIM'] for v in values)/2
                    append_json(out/'validation.jsonl', serial(dict(step=step, epoch=epoch, score=score,
                                metrics=results, dc_train_probe=probe_dc(model,pools),
                                seconds=time.perf_counter()-started, metric_prediction_range=[-1,1])))
                score = world.gather(score)[0]
                improved = score > best
                best = max(score, best)
            latest = end or stop or (cfg.save_freq and step % cfg.save_freq == 0)
            if latest or improved:
                payload = snapshot(model, manifest, epoch+int(end), 0 if end else i, step, best, schedule)
                if not world.rank:
                    if improved:
                        save(out/'best.pt', payload)
                    if latest:
                        save(out/'latest.pt', payload)
                del payload
                world.barrier()
            tic = time.perf_counter()
        if cfg.max_steps and step >= cfg.max_steps:
            return
        cursor = 0


if __name__ == '__main__':
    cfg = parse('train')
    ck = load(cfg.resume, 'flowsb') if cfg.resume else None
    if ck:
        runtime = {'device','max_steps','dataroot','checkpoints_dir','num_workers','val_freq',
                   'print_freq','save_freq','timeout_minutes','diagnostics_freq','name'}
        explicit = {arg[2:].split('=')[0] for arg in sys.argv if arg.startswith('--')}
        cfg = Namespace(**dict(ck['options'], resume=cfg.resume, reset_queue=cfg.reset_queue,
                               **{k: getattr(cfg, k) for k in runtime & explicit}))
    with launch(cfg) as world:
        train(cfg, world, ck)
