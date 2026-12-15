"""Reference-free sampling followed by final-only paired metrics, including unequal shards."""
import csv
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from util.evaluation import image_metrics, save_image
from .data import Evaluation, seed_for
from .distributed import amp, restore_rng, rng_state
from .paths import sample_path, time_grid
from .storage import write_json


def aggregate(rows):
    return dict(PSNR=float(np.mean([r['PSNR'] for r in rows])),
                SSIM=float(np.mean([r['SSIM'] for r in rows])),
                out_of_range_mean=float(np.mean([r['out_of_range_mean'] for r in rows])),
                out_of_range_max=max(r['out_of_range_max'] for r in rows))


def summarize(rows):
    per_seed = defaultdict(list)
    patients = defaultdict(list)
    for row in rows:
        key = row['direction'], row['seed']
        per_seed[key].append(row)
        patients[key + (row['subject'],)].append(row)
    by_patient = [dict(direction=d, seed=s, subject=p, slices=len(group), **aggregate(group))
                  for (d, s, p), group in patients.items()]
    report = {}
    for (d, s), group in per_seed.items():
        subjects = [r for r in by_patient if r['direction']==d and r['seed']==s]
        report.setdefault(d, {})[str(s)] = dict(slices=len(group), patients=len(subjects),
                                                slice_mean=aggregate(group), patient_mean=aggregate(subjects),
                                                perfect=sum(math.isinf(r['PSNR']) for r in group))
    for seeds in report.values():
        stats = {}
        for level in ('slice_mean', 'patient_mean'):
            for metric in ('PSNR', 'SSIM'):
                v = [s[level][metric] for s in seeds.values()]
                stats[level+'/'+metric] = dict(mean=float(np.mean(v)),
                                               std=float(np.std(v)) if np.isfinite(v).all() else None)
        seeds['across_seeds'] = stats
    return report, by_patient


def serial(obj):
    if isinstance(obj, dict):
        return {k: serial(v) for k, v in obj.items()}
    if isinstance(obj, float) and math.isinf(obj):
        return 'Infinity' if obj > 0 else '-Infinity'
    return obj


def save_path(directory, states, target, info):
    directory.mkdir(parents=True, exist_ok=True)
    values = torch.cat(states).float().numpy()
    np.savez(directory/'states.npz', states=values, times=np.asarray(info['times'], dtype=np.float32))
    for i, state in enumerate(states):
        save_image(state, directory/f'state_{i:03d}.png')
    save_image(target, directory/'target.png')
    write_json(directory/'metadata.json', serial(info))


@torch.no_grad()
def evaluate(generators, cfg, catalog, phase, world, output, checkpoint,
             seeds, batch_size, workers, limit=0, save_count=None, mode='off'):
    previous = {k: g.training for k, g in generators.items()}
    state = rng_state(world.device)
    data = Evaluation(catalog, phase, cfg.size, limit)
    indices = range(world.rank, len(data), world.size)
    stream = DataLoader(data, batch_size=batch_size, sampler=indices, num_workers=workers,
                        pin_memory=world.device.type == 'cuda', generator=torch.Generator().manual_seed(0))
    info = dict(N=cfg.num_timesteps, times=time_grid(cfg.num_timesteps).tolist(), tau=cfg.tau,
                share_epsilon=cfg.share_epsilon, checkpoint=str(checkpoint), phase=phase,
                metric_prediction_range=[-1, 1], raw='float32, unclipped', amp=mode,
                manifest=catalog.digest, eval_seeds=seeds)
    rows = []
    try:
        for net in generators.values():
            net.eval()
        for batch in stream:
            for j, sample in enumerate(batch['sample']):
                keep = save_count is None or int(batch['ordinal'][j]) < save_count
                for direction, g in generators.items():
                    source = batch[direction[0]][j:j+1].to(world.device, non_blocking=True)
                    target = batch[direction[-1]][j:j+1]
                    for seed in seeds:
                        value = seed_for(sample, direction, seed)
                        rng = torch.Generator(device=world.device).manual_seed(value)
                        with amp(mode):
                            final, states = sample_path(g, source, cfg, generator=rng, save=keep)
                        if not torch.isfinite(final).all():
                            raise FloatingPointError('Nonfinite final prediction for ' + sample)
                        row = dict(sample=sample, subject=batch['subject'][j], axis=batch['axis'][j],
                                   position=int(batch['position'][j]), direction=direction, seed=seed,
                                   rng_seed=value, saved=keep, **image_metrics(final, target))
                        if keep:
                            save_path(output/direction/sample/str(seed), states, target, dict(info, **row))
                        rows.append(row)
    finally:
        for k, net in generators.items():
            net.train(previous[k])
        restore_rng(state, world.device)
    rows = [r for shard in world.gather(rows) for r in shard]
    rows.sort(key=lambda r: (r['direction'], r['seed'], r['sample']))
    expected = len(data)*len(seeds)*len(generators)
    if len(rows) != expected or len({(r['direction'], r['seed'], r['sample']) for r in rows}) != expected:
        raise ValueError('Missing or duplicate evaluation sample/seed')
    report, patients = summarize(rows)
    if world.rank == 0:
        output.mkdir(exist_ok=True, parents=True)
        for name, records in [('slices', rows), ('patients', patients)]:
            with (output/(name+'.csv')).open('w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=list(records[0]))
                writer.writeheader()
                writer.writerows(records)
        write_json(output/'metrics.json', serial(dict(info, metrics=report)))
    return report
