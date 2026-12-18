"""Score fixed, modality-disjoint panels. No cross-domain comparisons of individual slices."""
import json
import time

import numpy as np
import torch
from torch.nn import functional as F

from flowsb.distributed import launch, seed_all
from flowsb.pretrain import scorer
from flowsb.scorers import augment
from flowsb.storage import write_json
from .factorial import ARMS, config, parser, population
from .scorer_eval import comparisons, measure, shift


GAMMAS = (.65,1/1.4,.75,.8,.9,1.,1/.9,1.25,1/.75,1.4,1/.65)
DIRECTIONS = ('shift','left','down','up')


def match_mean(x, target):
    """One additive offset per image; match the whole-image mean after clipping."""
    goal = target.mean((1,2,3),keepdim=True)
    low, high = torch.full_like(goal,-2.), torch.full_like(goal,2.)
    for _ in range(18):
        mid = (low+high)*.5
        below = (x+mid).clamp(-1,1).mean((1,2,3),keepdim=True) < goal
        low, high = torch.where(below,mid,low), torch.where(below,high,mid)
    return (x+(low+high)*.5).clamp(-1,1)


def dt_panel(x):
    seed_all(991)
    noise = torch.randn_like(x)
    field = torch.rand((len(x),1,3,3),device=x.device)*.4-.2
    bias = F.interpolate(field,x.shape[-2:],mode='bicubic',align_corners=False)
    variants = dict(clean=x,noise03=x+.03*noise,dim=(x-.16).clamp(-1,1),
                    bright=(x+.16).clamp(-1,1),bias=((x+1)*bias.exp()-1).clamp(-1,1),
                    blur=F.avg_pool2d(x,3,1,1,count_include_pad=False))
    for gamma in GAMMAS:
        variants[f'g{gamma:.3f}'] = 2*((x+1)*.5).pow(gamma)-1 if gamma != 1 else x
    for side, key in [('low','g0.650'), ('high','g1.400')]:
        variants[side+'_add'] = match_mean(x, variants[key])
        variants[side+'_restored'] = match_mean(variants[key], x)
    return {k:(v,) for k,v in variants.items()}


def dc_panel(x, rows):
    seed_all(991)
    noise = torch.randn_like(x)
    adjacent, layer, patient = [x[ix] for ix in comparisons(rows)]
    anchor = 2*((x+1)*.5).pow(.8)-1
    views = dict(clean=x,noise03=x+.03*noise,adjacent=adjacent,layer=layer,patient=patient,
                 diagonal=shift(x,1,1))
    for k in (1,2):
        for key,(dx,dy) in zip(DIRECTIONS, [(k,0),(-k,0),(0,k),(0,-k)]):
            views[key+str(k)] = shift(x,dx,dy)
    panel = {key:(anchor,v) for key,v in views.items()}
    a = augment(x)
    panel.update(aug=(a,augment(x)), adj_aug=(a,augment(adjacent)),
                 shifted_adj=(anchor,shift(adjacent,1)), joint=(shift(anchor,1),views['shift1']))
    return panel


def evaluate(args):
    task = args.task
    if args.phase == 'confirm' and not (args.out/'selection.json').exists():
        raise ValueError('Finish screening and record the choices before confirmation')
    with launch(config(args,task,0)) as world:
        if world.size != 1:
            raise ValueError('Use one GPU for the matched experiments')
        rows, meta = population(args,args.phase)
        fit = json.loads((args.out/f'{task}_fit.json').read_text())
        if meta['catalog'] != fit['catalog']:
            raise ValueError('Different source data')
        write_json(args.out/f'{task}_{args.phase}.json',meta)
        x = torch.stack([s.read(256) for d in 'AB' for s in rows[d]]).to(world.device)
        panel = dt_panel(x) if task=='dt' else dc_panel(x,rows)
        for name in args.arms or ARMS[task]:
            for seed in args.seeds:
                path = args.out/task/name/str(seed)
                info = json.loads((path/'fit.json').read_text())
                if info['cohort'] != fit['cohort'] or info['policy'] != ARMS[task][name]._asdict():
                    raise ValueError(f'Wrong training cohort or policy in {path}')
                net = scorer(config(args,task,seed)).to(world.device)
                for epoch in args.epochs:
                    net.load_state_dict(torch.load(path/f'epoch{epoch}.pt',map_location='cpu'))
                    values,grads = measure(net,panel,task)
                    np.savez_compressed(path/f'{args.phase}{epoch}.npz',**values,
                                        **{'grad_'+k:v for k,v in grads.items()})
                print(args.phase,task,name,seed,args.epochs,flush=True)
                if args.pause:
                    time.sleep(args.pause)


if __name__ == '__main__':
    p = parser()
    p.add_argument('--phase',choices=['screen','confirm'],default='screen')
    p.add_argument('--epochs',type=int,nargs='+',default=[4,8])
    p.add_argument('--pause',type=float,default=0.)
    evaluate(p.parse_args())
