"""Reference-free robustness panel. Select on screen, report on untouched confirm."""
import json

import numpy as np
import torch
from scipy.special import expit
from scipy.stats import rankdata
from torch.nn import functional as F

from flowsb.data import Catalog
from flowsb.distributed import launch, seed_all
from flowsb.pretrain import scorer
from flowsb.scorers import augment
from flowsb.storage import write_json
from .scorer_study import arguments, cohort_digest, config, select, translate

DT_CORE = ('clean','noise03','gamma','brightness','contrast','bias','blur','zoom')
DC_CORE = ('clean','aug','adjacent','adj_aug','patient','layer','shift1','down1',
           'adj_shift1','noise03')
NEG = ('adjacent','adj_aug','adj_shift1','adj_shift2','layer','patient')


def auc(pos, neg):
    m = len(pos)
    return float((rankdata(np.r_[pos,neg])[:m].sum()-m*(m+1)/2)/(m*len(neg)))


def binary(pos, neg):
    return dict(auc=auc(pos,neg), ba=float(((pos>=0).mean()+(neg<0).mean())/2),
                nll=float((np.logaddexp(0,-pos).mean()+np.logaddexp(0,neg).mean())/2),
                brier=float(((expit(-pos)**2).mean()+(expit(neg)**2).mean())/2))


def comparisons(rows):
    # Each row block is one patient, three axes, two separated pairs per axis.
    # Different-patient comparison is within the same modality and plane.
    all_rows = rows['A']+rows['B']
    adjacent, layer, patient = [], [], []
    for i, x in enumerate(all_rows):
        local = i % len(rows['A'])
        start = i-local
        block = start + (local//12+1)*12 % len(rows['A'])
        candidates = [j for j in range(block,block+12) if all_rows[j].axis==x.axis]
        patient.append(min(candidates, key=lambda j:abs(all_rows[j].position-x.position)))
        adjacent.append(i^1)
        layer.append(i^2)
    return adjacent, layer, patient


def shift(x, dx, dy=0):
    offsets = x.new_tensor([dx,dy],dtype=torch.long).expand(len(x),2)
    return translate(x,offsets)


def panel(images, indices, task):
    seed_all(991)
    x = images
    noise = torch.randn_like(x)
    field = torch.rand((len(x),1,3,3),device=x.device)*.4-.2
    bias = F.interpolate(field,x.shape[-2:],mode='bicubic',align_corners=False)
    variants = dict(clean=x, noise03=x+.03*noise, noise12=(x+.12*noise).clamp(-1,1),
                    gamma=2*((x+1)*.5).pow(1.4)-1, brightness=(x+.16).clamp(-1,1),
                    contrast=x*.75, bias=((x+1)*bias.exp()-1).clamp(-1,1),
                    blur=F.avg_pool2d(x,3,1,1,count_include_pad=False),
                    zoom=F.interpolate(x,268,mode='bilinear',align_corners=False)[:,:,6:-6,6:-6],
                    shift1=shift(x,1), down1=shift(x,0,1))
    if task == 'dt':
        variants.update(background=x.masked_fill(x>=-.9,-1),
                        foreground=x.masked_fill(x<-.9,-1), gamma_low=2*((x+1)*.5).pow(.65)-1)
        return {k:(v,) for k,v in variants.items()}
    adjacent,layer,patient = [x[ix] for ix in indices]
    variants.update(adjacent=adjacent,layer=layer,patient=patient,
                    shift2=shift(x,2),shift3=shift(x,3),shift6=shift(x,6),
                    diagonal=shift(x,-1,-1),half=(shift(x,-1)+x)*.5,
                    adj_shift1=shift(adjacent,1),adj_shift2=shift(adjacent,2))
    anchor = 2*((x+1)*.5).pow(.8)-1
    pairs = {k:(anchor,v) for k,v in variants.items()}
    a = augment(x)
    pairs.update(aug=(a,augment(x)),adj_aug=(a,augment(adjacent)),
                 joint=(shift(anchor,1),shift(x,1)))
    return pairs


def measure(net, data, task):
    net.eval().requires_grad_(False)
    values = {}
    for key, args in data.items():
        with torch.no_grad():
            values[key] = torch.cat([net(*batch) for batch in
                                     zip(*(v.split(16) for v in args))]).cpu().numpy()
    grads = {}
    for key in ('clean','noise03') if task=='dt' else ('clean','shift1','noise03'):
        parts = []
        for batch in zip(*(v.split(8) for v in data[key])):
            x = batch[-1].detach().requires_grad_()
            logit = net(*batch[:-1], x)
            g, = torch.autograd.grad(logit.sum(), x)
            parts.append(g)
        g = torch.cat(parts)
        norm = g.flatten(1).norm(dim=1)
        grads[key+'_l2'] = norm.cpu().numpy()
        base = data['clean'][-1]
        if key == 'clean':
            g0 = g
            grads['background_mass'] = ((g.abs()*(base<-.9)).flatten(1).sum(1) /
                                        g.abs().flatten(1).sum(1).clamp_min(1e-12)).cpu().numpy()
        else:
            grads[key+'_cos'] = F.cosine_similarity(g0.flatten(1),g.flatten(1)).cpu().numpy()
        if task == 'dc':
            grads[key+'_loss_l2'] = grads[key+'_l2']*expit(-values[key])
    if not all(np.isfinite(v).all() for v in [*values.values(), *grads.values()]):
        raise FloatingPointError('Nonfinite logit or gradient')
    return values, grads


def summarize(values, grads, task, margin=None):
    n = len(values['clean'])//2
    metrics, rates = {}, {}
    if task == 'dt':
        gap = float(values['clean'][n:].mean()-values['clean'][:n].mean())
        margin = .1*gap/5 if margin is None else margin
        for key, raw in values.items():
            metrics[key] = binary(raw[n:],raw[:n])
            rates[key] = np.r_[raw[:n]<0,raw[n:]>=0]
        drift = abs(values['noise03']-values['clean'])
        metrics.update(gap=gap,margin=margin,drift=float(drift.mean()),
                       drift_gt_margin=float((drift>margin).mean()))
        core = DT_CORE
    else:
        rates = {k:(v<0 if k in NEG else v>=0) for k,v in values.items()}
        for a,b in [('clean','adjacent'),('aug','adj_aug'),('shift1','adj_shift1'),
                    ('shift2','adj_shift2')]:
            metrics[a] = binary(values[a],values[b])
        metrics['clean_vs_all'] = binary(values['clean'], np.concatenate(
            [values[k] for k in ('adjacent','layer','patient')]))
        core = DC_CORE
    metrics['grad'] = {k:float(v.mean()) for k,v in grads.items()}
    metrics['rate'] = {k:float(v.mean()) for k,v in rates.items()}
    metrics['logit'] = {k:[float(v.mean()),float(v.std())] for k,v in values.items()}
    metrics['domain'] = {d:{k:float(np.split(v,2)[j].mean()) for k,v in rates.items()}
                         for j,d in enumerate('AB')}
    metrics['axis'] = {axis:{k:float(v.reshape(-1,3,4)[:,i].mean()) for k,v in rates.items()}
                       for i,axis in enumerate('xyz')}
    metrics['floor'] = min(metrics['rate'][k] for k in core)
    return metrics


def evaluate(args):
    with launch(config(args,'dc',0)) as world:
        rows = select(Catalog(args.dataroot),args.phase)
        digest = cohort_digest(rows)
        x = torch.stack([s.read(256) for d in 'AB' for s in rows[d]]).to(world.device)
        for task in ('dt','dc'):
            if not getattr(args,task):
                continue
            views = panel(x, comparisons(rows) if task=='dc' else None, task)
            for name in getattr(args,task):
                for seed in args.seeds:
                    folder = args.out/task/name/str(seed)
                    net = scorer(config(args,task,seed)).to(world.device)
                    for epoch in args.epochs:
                        net.load_state_dict(torch.load(folder/f'epoch{epoch}.pt',map_location='cpu'))
                        values,grads = measure(net,views,task)
                        margin = None
                        if args.phase=='confirm' and task=='dt':
                            prior = json.loads((folder/f'screen{epoch}.json').read_text())
                            margin = prior['margin']
                        summary = summarize(values,grads,task,margin)
                        summary.update(epoch=epoch,cohort=digest,n=len(x))
                        target = folder/f'{args.phase}{epoch}'
                        write_json(target.with_suffix('.json'),summary)
                        np.savez_compressed(target.with_suffix('.npz'),**values)
                        print(args.phase,task,name,seed,epoch,round(summary['floor'],3),
                              {k:round(summary['rate'][k],3) for k in
                               (DT_CORE if task=='dt' else DC_CORE)},flush=True)
            del views


if __name__ == '__main__':
    parser = arguments()
    parser.add_argument('--phase',choices=['screen','confirm'],default='screen')
    parser.add_argument('--epochs',type=int,nargs='+',default=[4])
    evaluate(parser.parse_args())
