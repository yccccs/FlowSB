"""Single-GPU pretraining ablations on registered train PNGs only."""
import argparse
import hashlib
import random
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import NamedTuple

import torch
from torch.nn import functional as F

from flowsb.data import Catalog, Negatives, Streams, seed_for
from flowsb.config import parse
from flowsb.distributed import Update, environment, launch, seed_all
from flowsb.pretrain import scorer
from flowsb.scorers import augment, source_bce
from flowsb.storage import commit, write_json


class Policy(NamedTuple):
    radius: int = 0
    adjacent_rate: float = 1/3
    style: str = 'base'
    shift_probability: float = 2/3


POLICIES = {
    'dc': {'base': Policy(), 'no_adj': Policy(adjacent_rate=0),
           'noise08': Policy(style='noise08'), 'j1': Policy(1), 'j2': Policy(2),
           'j2_low': Policy(2, 1/12), 'j2_noise': Policy(2, style='variable'),
           'j2_rich': Policy(2, style='rich'),
           'j1_hard': Policy(1, .75), 'j2_hard': Policy(2, .75),
           'noise10': Policy(style='noise10'), 'j1_sparse_hard': Policy(1,.75,shift_probability=.25),
           'j1_rare': Policy(1, shift_probability=.25),
           'j2_rare': Policy(2, shift_probability=.25)},
    'dt': {'plain': Policy(style='plain'), 'base': Policy(),
           'variable': Policy(style='variable'), 'matched': Policy(style='matched'),
           'rich': Policy(style='rich')}
}


def cohorts(subjects):
    # Reconstruct the two previous pilot draws without reading their images.
    previous = set()
    for seed in (17, 18):
        pool = sorted(subjects)
        random.Random(seed).shuffle(pool)
        previous.update(pool[:40])
    available = defaultdict(list)
    for subject in sorted(set(subjects)-previous):
        available[subject.split('-')[1]].append(subject)
    result = {k: {'A': [], 'B': []} for k in ('fit', 'screen', 'confirm')}
    for site, counts in [('Guys', (14,4,7)), ('HH', (7,3,4)), ('IOP', (3,1,1))]:
        people = available[site]
        random.Random(seed_for('study', site)).shuffle(people)
        for group, count in zip(result.values(), counts):
            for d in 'AB':
                group[d].extend(people.pop() for _ in range(count))
    return result


def select(catalog, split, groups=None):
    if groups is None:
        groups = cohorts({s.subject for s in catalog.groups['train','A']})
    out = {}
    for d, people in groups[split].items():
        stacks = defaultdict(dict)
        patients = set(people)
        for s in catalog.groups['train',d]:
            if s.subject in patients:
                stacks[s.subject, s.axis][s.position] = s
        rows = []
        for patient in people:
            for axis in 'xyz':
                stack = stacks[patient, axis]
                starts = sorted(i for i in stack if i+1 in stack)
                third = len(starts)//3
                rng = random.Random(seed_for('pair', d, patient, axis))
                a, b = rng.choice(starts[:third]), rng.choice(starts[-third:])
                if b-a < 4:
                    raise ValueError('Need two separated pairs')
                rows.extend(stack[i] for i in (a,a+1,b,b+1))
        out[d] = rows
    return out


def cohort_digest(rows):
    keys = [(d,s.path.name,*s.identity) for d in 'AB' for s in rows[d]]
    return hashlib.sha256(repr(keys).encode()).hexdigest()


def translate(x, offsets):
    """Integer (dx,dy) translation with reflected edges. No interpolated pixels."""
    h, w = x.shape[-2:]
    def indices(n, shift):
        idx = (torch.arange(n,device=x.device)[None] - shift[:,None]).abs()
        return torch.minimum(idx, 2*(n-1)-idx)
    cols, rows = indices(w, offsets[:,0]), indices(h, offsets[:,1])
    idx = rows[:,:,None]*w + cols[:,None,:]
    return x.flatten(2).gather(2, idx.flatten(1)[:,None]).view_as(x)


def jitter_offsets(n, radius, device, rng, probability):
    # Retain a fraction exactly aligned. Otherwise draw on the nonzero integer square.
    side = 2*radius+1
    ids = torch.randint(side**2-1, (n,), device=device, generator=rng)
    ids += (ids >= side**2//2).long()
    xy = torch.stack([ids % side, torch.div(ids, side, rounding_mode='trunc')], 1) - radius
    return xy * (torch.rand((n,1), device=device, generator=rng) >= 1-probability)


# Follow-up DT arms. Both modalities use exactly the same transform law.
GAMMA_RANGES = {'rich_low': (.625,1.25), 'rich_high': (.75,1.6),
                'rich_wide': (.625,1.6), 'rich_log': (.625,1.6)}


def gamma_view(x, sigma, bounds, log_uniform=False):
    """Match augment's random draws for Gamma, gain, offset and noise, changing only Gamma."""
    def draw():
        return torch.rand(len(x),1,1,1,device=x.device)
    lo, hi = bounds
    u = draw()
    gamma = lo*(hi/lo)**u if log_uniform else lo + (hi-lo)*u
    v = ((x+1)*.5).clamp(0,1).pow(gamma)
    v = (2*v-1) * (1+(2*draw()-1)*.18) + (2*draw()-1)*.12
    return (v + torch.randn_like(x)*sigma).clamp(-1,1)


def view(x, style, rng):
    if style == 'plain':
        return x
    fixed = {'base': .04, 'noise08': .08, 'noise10': .10}
    if style in fixed:
        return augment(x, noise=fixed[style])
    shape = (len(x),1,1,1)
    if style == 'rich' or style in GAMMA_RANGES:
        # Smooth multiplicative bias on [0,1] and occasional low-pass filtering.
        field = torch.rand((len(x),1,3,3), device=x.device, generator=rng)*.4-.2
        bias = F.interpolate(field, x.shape[-2:], mode='bicubic', align_corners=False)
        x = ((x+1)*bias.exp()-1).clamp(-1,1)
        blur = F.avg_pool2d(x,3,1,1,count_include_pad=False)
        x = torch.where(torch.rand(shape, device=x.device, generator=rng)<.3, blur, x)
    upper = .045 if style == 'matched' else .08
    sigma = torch.rand(shape, device=x.device, generator=rng)*upper
    if style in GAMMA_RANGES:
        return gamma_view(x, sigma, GAMMA_RANGES[style], style == 'rich_log')
    # Keep the existing intensity jitter and its independent Gaussian draws.
    return augment(x, noise=sigma)


def dc_logits(net, x, negative, policy, rng, spatial_rng):
    a, p, n = [view(v, policy.style, rng) for v in (x,x,negative)]
    if policy.radius:
        offsets = jitter_offsets(len(x), policy.radius, x.device, spatial_rng, policy.shift_probability)
        p, n = translate(p, offsets), translate(n, offsets)
    return net(torch.cat([a,a]), torch.cat([p,n])).chunk(2)


def epoch_indices(rows, cfg, epoch, policy):
    streams = Streams(rows, cfg, epoch)
    main, other, kinds = [], [], Counter()
    for j,d in enumerate('AB'):
        pool = rows[d]
        offset = j*len(pool)
        ix = {s:i+offset for i,s in enumerate(pool)}
        main.append([i+offset for i in streams.order[d,0]])
        if cfg.scorer == 'dt':
            continue
        sampler = Negatives(pool)
        nonadj = Negatives(pool, adjacent=False)
        indices = []
        for i, index in enumerate(streams.order[d,0]):
            rng = random.Random(seed_for(cfg.seed, epoch, d, i, 'view'))
            s = pool[index]
            y, kind = sampler.choose(s, rng)
            # All stacks here have all three classes. Preserve the original draw
            # unless a change in the target probability requires replacement.
            rate = policy.adjacent_rate
            if kind == 'adjacent' and rng.random() >= 3*rate:
                y, kind = nonadj.choose(s, rng)
            elif kind != 'adjacent' and rate > 1/3 and rng.random() < (3*rate-1)/2:
                y, kind = pool[index^1], 'adjacent'
            kinds[kind] += 1
            indices.append(ix[y])
        other.append(indices)
    return main, other, kinds


def fit(rows, images, cfg, world, name, out, policy=None, *, init_seed=None, view_seed=None):
    if policy is None:
        policy = POLICIES[cfg.scorer][name]
    init_seed = cfg.seed if init_seed is None else init_seed
    view_seed = cfg.seed if view_seed is None else view_seed
    seed_all(view_seed)
    rng, spatial = [torch.Generator(device=world.device).manual_seed(seed_for(view_seed,k))
                    for k in ('style','spatial')]
    # Scorer weights are initialized on CPU. Preserve all CUDA augmentation draws.
    torch.default_generator.manual_seed(init_seed)
    net = scorer(cfg).to(world.device)
    update = Update(net.parameters(), cfg, world)
    log = []
    out.mkdir(parents=True, exist_ok=False)
    for epoch in range(1,cfg.epochs+1):
        start = time.perf_counter()
        main, other, kinds = epoch_indices(rows, cfg, epoch, policy)
        totals = torch.zeros(3, device=world.device)
        for i in range(0,len(main[0]),cfg.batch_size):
            def batch(index):
                return images[[j for order in index for j in order[i:i+cfg.batch_size]]]
            x = batch(main)
            update.clear()
            if cfg.scorer == 'dc':
                p,n = dc_logits(net,x,batch(other),policy,rng,spatial)
                loss = source_bce(p,n)
            else:
                n,p = net(view(x,policy.style,rng)).chunk(2)
                loss = .5*source_bce(p,n)
            update.backward(loss.mean())
            if not update.step():
                raise FloatingPointError('Nonfinite update')
            totals[0] += loss.detach().sum()
            totals[1] += .5*((p>=0).sum()+(n<0).sum())
            totals[2] += len(p)
        loss,correct,count = totals.tolist()
        record = dict(epoch=epoch,loss=loss/count,accuracy=correct/count,
                      negatives=dict(kinds),updates=update.steps,seconds=time.perf_counter()-start)
        log.append(record)
        print(cfg.scorer,name,cfg.seed,epoch,round(loss/count,4),round(correct/count,4),flush=True)
        torch.save(net.state_dict(),out/f'epoch{epoch}.pt')
        write_json(out/'fit.json',dict(options=vars(cfg),policy=policy._asdict(),log=log,
                                       init_seed=init_seed,view_seed=view_seed,
                                       commit=commit(),cohort=cohort_digest(rows)))


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataroot', default='dataset/IXI_APPEND')
    parser.add_argument('--out', type=Path, default=Path('results/v3_scorer_study'))
    parser.add_argument('--seeds', nargs='+', type=int, default=[0])
    parser.add_argument('--dt', nargs='*', choices=list(POLICIES['dt']), default=[])
    parser.add_argument('--dc', nargs='*', choices=list(POLICIES['dc']), default=[])
    return parser


def config(args, task, seed):
    return parse('pretrain',[task,'--dataroot',args.dataroot,'--seed',str(seed),
                              '--size','256','--batch_size','8','--epochs','4'])


def main(args):
    with launch(config(args,'dc',0)) as world:
        if world.size != 1:
            raise ValueError('Use a single GPU for this controlled pilot')
        rows = select(Catalog(args.dataroot),'fit')
        images = torch.stack([s.read(256) for d in 'AB' for s in rows[d]]).to(world.device)
        args.out.mkdir(exist_ok=True, parents=True)
        write_json(args.out/'environment.json',environment(world,'off'))
        for seed in args.seeds:
            for task in ('dt','dc'):
                for name in getattr(args,task):
                    fit(rows,images,config(args,task,seed),world,name,
                        args.out/task/name/str(seed))


if __name__ == '__main__':
    main(arguments().parse_args())
