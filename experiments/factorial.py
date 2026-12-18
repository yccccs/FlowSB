"""Independent follow-up on IXI train. Keep the original study and production defaults intact."""
import argparse
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import torch

from flowsb.data import Catalog, seed_for
from flowsb.distributed import environment, launch
from flowsb.storage import write_json
from .scorer_study import GAMMA_RANGES, Policy, cohort_digest, cohorts, config, fit, select


ROOT = Path('results/v3_factorial')
DC = {f'r{radius}p{freq}a{adj}': Policy(radius, rate, shift_probability=prob)
      for adj, rate in [(75,.75), (33,1/3)]
      for radius in (1,2) for freq, prob in [(25,.25),(67,2/3)]}
DT = {style: Policy(style=style) for style in ('rich', *GAMMA_RANGES)}
ARMS = {'dc':DC, 'dt':DT}


def split_people(people):
    used = {p for group in cohorts(people).values() for patients in group.values() for p in patients}
    for seed in (17,18):
        pool = sorted(people)
        random.Random(seed).shuffle(pool)
        used.update(pool[:40])
    available = defaultdict(list)
    for p in sorted(set(people)-used):
        available[p.split('-')[1]].append(p)
    groups = {k:{'A':[], 'B':[]} for k in ('fit','screen','confirm')}
    for site, counts in [('Guys',(14,5,9)), ('HH',(7,2,5)), ('IOP',(3,1,2))]:
        pool = available[site]
        random.Random(seed_for('factorial', site)).shuffle(pool)
        for group, count in zip(groups.values(), counts):
            for d in 'AB':
                group[d].extend(pool.pop() for _ in range(count))
    return groups, used


def population(args, phase):
    catalog = Catalog(args.dataroot, train_only=True)
    people = {s.subject for s in catalog.groups['train','A']}
    groups, used = split_people(people)
    rows = select(catalog, phase, groups)
    stats = dict(catalog=catalog.digest, excluded=len(used), cohort=cohort_digest(rows),
                 sites={d:dict(Counter(p.split('-')[1] for p in group))
                        for d,group in groups[phase].items()})
    return rows, stats


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataroot', default='dataset/IXI_APPEND')
    p.add_argument('--out', type=Path, default=ROOT)
    p.add_argument('--seeds', type=int, nargs='+', default=[0,1,2])
    p.add_argument('--task', choices=list(ARMS), required=True)
    p.add_argument('--arms', nargs='+')
    return p


def train(args):
    task = args.task
    with launch(config(args,task,0)) as world:
        if world.size != 1:
            raise ValueError('Use one GPU for the matched experiments')
        rows, stats = population(args, 'fit')
        images = torch.stack([s.read(256) for d in 'AB' for s in rows[d]]).to(world.device)
        args.out.mkdir(parents=True,exist_ok=True)
        write_json(args.out/f'{task}_fit.json',dict(environment=environment(world,'off'),**stats))
        for seed in args.seeds:
            cfg = config(args,task,seed)
            cfg.epochs = 8
            for name in args.arms or ARMS[task]:
                fit(rows,images,cfg,world,name,args.out/task/name/str(seed),ARMS[task][name])
                if args.pause:
                    time.sleep(args.pause)


if __name__ == '__main__':
    p = parser()
    p.add_argument('--pause',type=float,default=0.,help='Idle seconds after each run on a laptop')
    train(p.parse_args())
